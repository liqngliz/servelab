using System.Diagnostics;
using System.Globalization;
using System.Runtime.CompilerServices;
using System.Security.Cryptography;
using System.Text.Json;
using ServeLab.Pipeline;

namespace ServeLab.Validation;

public enum ProductionPreset
{
    H2641080p30,
    H2644k30,
    Hevc1080pMov,
    Rotated,
    Vfr,
    LowBitrate,
    Audio48kMono
}

public sealed record TimestampCheckResult(
    int FrameCount,
    bool StrictlyIncreasing,
    double? FirstTimestampSeconds,
    double? LastTimestampSeconds,
    bool HasVariableFrameIntervals);

/// <summary>
/// Test-only FFmpeg/ffprobe IVideoSource for validation runs (never shipped in the web app).
/// </summary>
/// <param name="useRealTimestamps">false (validated default): range and target-fps reads label frames start + i/fps.
/// true: every frame carries its presentation time, as the browser source does (fps reads: the frame FFmpeg's fps
/// filter picks, the last one with round(t * fps) == k).</param>
public sealed class FfprobeVideoSource(string mediaId, string filePath, bool useRealTimestamps = false) : IVideoSource
{
    private IReadOnlyList<double>? _allTimestamps;

    public async Task<VideoMetadata> ProbeAsync(CancellationToken cancellationToken = default)
    {
        var json = await ProcessRunner.RunStdoutAsync(
            "ffprobe",
            ["-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", filePath],
            cancellationToken);

        using var doc = JsonDocument.Parse(json);
        var root = doc.RootElement;
        var streams = root.GetProperty("streams");

        JsonElement? videoStream = null;
        JsonElement? audioStream = null;
        foreach (var s in streams.EnumerateArray())
        {
            var type = s.TryGetProperty("codec_type", out var ct) ? ct.GetString() : null;
            if (type == "video" && videoStream is null) videoStream = s;
            else if (type == "audio" && audioStream is null) audioStream = s;
        }

        if (videoStream is null)
            throw new InvalidDataException($"No video stream found in {filePath}");

        var vs = videoStream.Value;
        var width = vs.GetProperty("width").GetInt32();
        var height = vs.GetProperty("height").GetInt32();
        var codec = vs.TryGetProperty("codec_name", out var cn) ? cn.GetString() ?? "unknown" : "unknown";
        var fps = ParseFraction(vs.TryGetProperty("avg_frame_rate", out var afr) ? afr.GetString() : null)
            ?? ParseFraction(vs.TryGetProperty("r_frame_rate", out var rfr) ? rfr.GetString() : null)
            ?? 0;

        var duration = TryParseJsonDouble(vs, "duration")
            ?? (root.TryGetProperty("format", out var fmt) ? TryParseJsonDouble(fmt, "duration") : null)
            ?? 0;

        var rotation = ParseRotationDegrees(vs);

        var sampleRate = 0;
        var channels = 0;
        if (audioStream is { } a)
        {
            if (a.TryGetProperty("sample_rate", out var sr) && int.TryParse(sr.GetString(), CultureInfo.InvariantCulture, out var parsedSr))
                sampleRate = parsedSr;
            if (a.TryGetProperty("channels", out var ch))
                channels = ch.GetInt32();
        }

        return new VideoMetadata(
            MediaId: mediaId,
            Width: width,
            Height: height,
            NominalFps: fps,
            DurationSeconds: duration,
            VideoCodec: codec,
            RotationDegrees: rotation,
            AudioSampleRateHz: sampleRate,
            AudioChannels: channels,
            IsCodecSupported: true);
    }

    public async Task<IReadOnlyList<double>> ReadFrameTimestampsAsync(CancellationToken cancellationToken = default)
    {
        var output = await ProcessRunner.RunStdoutAsync(
            "ffprobe",
            [
                "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "frame=best_effort_timestamp_time",
                "-of", "csv=p=0",
                filePath
            ],
            cancellationToken);

        var timestamps = new List<double>();
        using var reader = new StringReader(output);
        while (reader.ReadLine() is { } line)
        {
            var trimmed = line.Trim().TrimEnd(',');
            if (double.TryParse(trimmed, CultureInfo.InvariantCulture, out var ts))
                timestamps.Add(ts);
        }

        return timestamps;
    }

    public async Task<TimestampCheckResult> VerifyFrameTimestampsAsync(CancellationToken cancellationToken = default)
    {
        var timestamps = await ReadFrameTimestampsAsync(cancellationToken);
        if (timestamps.Count == 0)
            return new TimestampCheckResult(0, false, null, null, false);

        var strictlyIncreasing = true;
        var minDelta = double.PositiveInfinity;
        var maxDelta = 0.0;
        for (var i = 1; i < timestamps.Count; i++)
        {
            var dt = timestamps[i] - timestamps[i - 1];
            if (dt <= 0)
                strictlyIncreasing = false;
            if (dt < minDelta) minDelta = dt;
            if (dt > maxDelta) maxDelta = dt;
        }

        var vfr = timestamps.Count >= 3 && (maxDelta - minDelta) > 0.005;
        return new TimestampCheckResult(timestamps.Count, strictlyIncreasing, timestamps[0], timestamps[^1], vfr);
    }

    public async IAsyncEnumerable<VideoFrame> ReadFramesAsync(
        double? startSeconds = null,
        double? endSeconds = null,
        int? targetFps = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        var meta = await ProbeAsync(cancellationToken);
        // FFmpeg auto-applies Display Matrix rotation on decode, swapping width/height for +-90 deg clips.
        var rotated90 = Math.Abs(meta.RotationDegrees) % 180 == 90;
        var displayWidth = rotated90 ? meta.Height : meta.Width;
        var displayHeight = rotated90 ? meta.Width : meta.Height;
        var frameByteSize = displayWidth * displayHeight * 4;
        var fps = targetFps is > 0 ? targetFps.Value : (meta.NominalFps > 0 ? meta.NominalFps : 30.0);

        IReadOnlyList<double>? realTimestamps = null;
        if (!startSeconds.HasValue && !endSeconds.HasValue && targetFps is null)
            realTimestamps = await ReadFrameTimestampsAsync(cancellationToken);
        else if (useRealTimestamps)
            realTimestamps = SelectTimestamps(_allTimestamps ??= await ReadFrameTimestampsAsync(cancellationToken), startSeconds, endSeconds, targetFps);

        var args = new List<string> { "-v", "error" };
        if (startSeconds.HasValue)
        {
            args.Add("-ss");
            args.Add(startSeconds.Value.ToString("F6", CultureInfo.InvariantCulture));
        }

        args.Add("-i");
        args.Add(filePath);

        if (endSeconds.HasValue)
        {
            var length = endSeconds.Value - (startSeconds ?? 0);
            if (length > 0)
            {
                args.Add("-t");
                args.Add(length.ToString("F6", CultureInfo.InvariantCulture));
            }
        }

        if (targetFps is > 0)
        {
            args.Add("-vf");
            args.Add($"fps={targetFps.Value}");
        }
        else
        {
            // Emit real stored frames 1:1 without CFR duplication so VFR frames stay aligned with real timestamps.
            args.AddRange(["-fps_mode", "passthrough"]);
        }

        args.AddRange(["-f", "rawvideo", "-pix_fmt", "rgba", "pipe:1"]);

        using var process = ProcessRunner.Start("ffmpeg", args, redirectStdout: true);
        var stdout = process.StandardOutput.BaseStream;
        var frameIndex = 0;
        var baseTime = startSeconds ?? 0.0;

        while (true)
        {
            var buffer = new byte[frameByteSize];
            var read = 0;
            while (read < frameByteSize)
            {
                var n = await stdout.ReadAsync(buffer.AsMemory(read, frameByteSize - read), cancellationToken);
                if (n == 0)
                    break;
                read += n;
            }

            if (read < frameByteSize)
                break;

            var timestamp = realTimestamps is not null && frameIndex < realTimestamps.Count
                ? realTimestamps[frameIndex]
                : baseTime + frameIndex / fps;
            yield return new VideoFrame(frameIndex, timestamp, displayWidth, displayHeight, buffer);
            frameIndex++;
        }

        await process.WaitForExitAsync(cancellationToken);
    }

    public ValueTask DisposeAsync() => ValueTask.CompletedTask;

    private static List<double> SelectTimestamps(IReadOnlyList<double> all, double? start, double? end, int? targetFps)
    {
        static long Us(double t) => (long)Math.Round(t * 1e6);
        var lo = start.HasValue ? Us(start.Value) : long.MinValue;
        var hi = end.HasValue ? Us(end.Value) : long.MaxValue;
        var inRange = all.Where(t => Us(t) >= lo && Us(t) < hi).Order().ToList();
        if (targetFps is not > 0)
            return inRange;
        var origin = start.HasValue ? Us(start.Value) : 0;
        var last = new SortedDictionary<long, double>();
        foreach (var t in inRange)
        {
            var k = (long)Math.Round((Us(t) - origin) * (double)targetFps.Value / 1e6, MidpointRounding.AwayFromZero);
            if (k >= 0) last[k] = t;
        }
        return last.Values.ToList();
    }

    private static int ParseRotationDegrees(JsonElement videoStream)
    {
        if (videoStream.TryGetProperty("side_data_list", out var sideData))
        {
            foreach (var item in sideData.EnumerateArray())
            {
                if (item.TryGetProperty("rotation", out var rot) && rot.TryGetInt32(out var deg))
                    return deg;
            }
        }

        if (videoStream.TryGetProperty("tags", out var tags) &&
            tags.TryGetProperty("rotate", out var tagRot) &&
            int.TryParse(tagRot.GetString(), CultureInfo.InvariantCulture, out var tagDeg))
        {
            return tagDeg;
        }

        return 0;
    }

    private static double? ParseFraction(string? fraction)
    {
        if (string.IsNullOrWhiteSpace(fraction))
            return null;
        var parts = fraction.Split('/');
        if (parts.Length == 2 &&
            double.TryParse(parts[0], CultureInfo.InvariantCulture, out var num) &&
            double.TryParse(parts[1], CultureInfo.InvariantCulture, out var den) &&
            den > 0)
        {
            return num / den;
        }

        return double.TryParse(fraction, CultureInfo.InvariantCulture, out var single) ? single : null;
    }

    private static double? TryParseJsonDouble(JsonElement element, string propertyName) =>
        element.TryGetProperty(propertyName, out var prop) &&
        double.TryParse(prop.GetString(), CultureInfo.InvariantCulture, out var value)
            ? value
            : null;
}

/// <summary>
/// Test-only FFmpeg IAudioSource that decodes audio to mono 32-bit float PCM (never shipped in the web app).
/// </summary>
public sealed class FfmpegAudioSource(string filePath, int targetSampleRateHz = 48000) : IAudioSource
{
    public async Task<AudioTrack?> ReadAudioAsync(CancellationToken cancellationToken = default)
    {
        using var process = ProcessRunner.Start(
            "ffmpeg",
            [
                "-v", "error",
                "-i", filePath,
                "-vn",
                "-ac", "1",
                "-ar", targetSampleRateHz.ToString(CultureInfo.InvariantCulture),
                "-f", "f32le",
                "pipe:1"
            ],
            redirectStdout: true);

        using var ms = new MemoryStream();
        var stderrTask = process.StandardError.ReadToEndAsync(cancellationToken);
        await process.StandardOutput.BaseStream.CopyToAsync(ms, cancellationToken);
        await process.WaitForExitAsync(cancellationToken);
        _ = await stderrTask;

        if (process.ExitCode != 0 || ms.Length < 4)
            return null;

        var rawBytes = ms.GetBuffer().AsSpan(0, (int)ms.Length);
        var sampleCount = rawBytes.Length / sizeof(float);
        var samples = new float[sampleCount];
        System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(rawBytes[..(sampleCount * sizeof(float))]).CopyTo(samples);
        return new AudioTrack(targetSampleRateHz, 1, samples);
    }

    public ValueTask DisposeAsync() => ValueTask.CompletedTask;
}

/// <summary>
/// Converts validation media into the 7 production-format presets (HANDOFF.md section 5),
/// cached outside Git by source SHA-256 hash and preset name.
/// </summary>
public sealed class ProductionFormatConverter(string convertedRoot)
{
    public static string GetPresetFolderName(ProductionPreset preset) => preset switch
    {
        ProductionPreset.H2641080p30 => "h264-1080p30",
        ProductionPreset.H2644k30 => "h264-4k30",
        ProductionPreset.Hevc1080pMov => "hevc-1080p-mov",
        ProductionPreset.Rotated => "rotated",
        ProductionPreset.Vfr => "vfr",
        ProductionPreset.LowBitrate => "low-bitrate",
        ProductionPreset.Audio48kMono => "audio-48k-mono",
        _ => throw new ArgumentOutOfRangeException(nameof(preset))
    };

    public static string GetExtension(ProductionPreset preset) =>
        preset == ProductionPreset.Hevc1080pMov ? ".mov" : ".mp4";

    public async Task<(string OutputPath, bool CacheHit)> ConvertAsync(
        BlindMediaItem source,
        ProductionPreset preset,
        CancellationToken cancellationToken = default)
    {
        var presetName = GetPresetFolderName(preset);
        var presetDir = Path.Combine(convertedRoot, presetName);
        Directory.CreateDirectory(presetDir);

        var outputPath = Path.Combine(presetDir, source.NeutralId + GetExtension(preset));
        var stampPath = outputPath + ".sha256";
        var sourceHash = await ComputeSha256Async(source.SourcePath, cancellationToken);
        var expectedStamp = $"{presetName}:{sourceHash}";

        if (File.Exists(outputPath) && File.Exists(stampPath))
        {
            var existingStamp = (await File.ReadAllTextAsync(stampPath, cancellationToken)).Trim();
            if (string.Equals(existingStamp, expectedStamp, StringComparison.Ordinal))
                return (outputPath, true);
        }

        var tempOut = Path.Combine(presetDir, $".tmp_{source.NeutralId}_{Guid.NewGuid():N}{GetExtension(preset)}");
        try
        {
            if (preset == ProductionPreset.Rotated)
            {
                var intermediate = Path.Combine(presetDir, $".tmp_rot_{Guid.NewGuid():N}.mp4");
                try
                {
                    await ProcessRunner.RunCheckedAsync(
                        "ffmpeg",
                        ["-v", "error", "-y", "-i", source.NeutralPath, "-vf", "transpose=1", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "copy", intermediate],
                        cancellationToken);
                    await ProcessRunner.RunCheckedAsync(
                        "ffmpeg",
                        ["-v", "error", "-y", "-display_rotation:v:0", "90", "-i", intermediate, "-c", "copy", tempOut],
                        cancellationToken);
                }
                finally
                {
                    if (File.Exists(intermediate)) File.Delete(intermediate);
                }
            }
            else
            {
                var args = BuildFfmpegArgs(source.NeutralPath, tempOut, preset);
                await ProcessRunner.RunCheckedAsync("ffmpeg", args, cancellationToken);
            }

            File.Move(tempOut, outputPath, overwrite: true);
            await File.WriteAllTextAsync(stampPath, expectedStamp, cancellationToken);
            return (outputPath, false);
        }
        finally
        {
            if (File.Exists(tempOut)) File.Delete(tempOut);
        }
    }

    private static List<string> BuildFfmpegArgs(string inputPath, string outputPath, ProductionPreset preset)
    {
        var args = new List<string> { "-v", "error", "-y", "-i", inputPath };
        switch (preset)
        {
            case ProductionPreset.H2641080p30:
                args.AddRange(["-vf", "scale=1920:1080", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar", "48000"]);
                break;
            case ProductionPreset.H2644k30:
                args.AddRange(["-vf", "scale=3840:2160", "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar", "48000"]);
                break;
            case ProductionPreset.Hevc1080pMov:
                args.AddRange(["-vf", "scale=1920:1080", "-c:v", "libx265", "-preset", "veryfast", "-tag:v", "hvc1", "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar", "48000"]);
                break;
            case ProductionPreset.Vfr:
                // Drop every 7th frame while keeping real presentation timestamps (non-uniform intervals).
                args.AddRange(["-vf", "select='mod(n,7)'", "-fps_mode", "vfr", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "copy"]);
                break;
            case ProductionPreset.LowBitrate:
                args.AddRange(["-c:v", "libx264", "-b:v", "350k", "-maxrate", "350k", "-bufsize", "700k", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "64k"]);
                break;
            case ProductionPreset.Audio48kMono:
                args.AddRange(["-c:v", "copy", "-c:a", "aac", "-ar", "48000", "-ac", "1"]);
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(preset));
        }

        args.Add(outputPath);
        return args;
    }

    private static async Task<string> ComputeSha256Async(string filePath, CancellationToken cancellationToken)
    {
        await using var stream = File.OpenRead(filePath);
        var hash = await SHA256.HashDataAsync(stream, cancellationToken);
        return Convert.ToHexString(hash).ToLowerInvariant();
    }
}

internal static class ProcessRunner
{
    public static Process Start(string fileName, IReadOnlyList<string> args, bool redirectStdout)
    {
        var psi = new ProcessStartInfo
        {
            FileName = fileName,
            RedirectStandardOutput = redirectStdout,
            RedirectStandardError = true,
            UseShellExecute = false,
            CreateNoWindow = true
        };
        foreach (var arg in args)
            psi.ArgumentList.Add(arg);

        var process = new Process { StartInfo = psi };
        if (!process.Start())
            throw new InvalidOperationException($"Failed to start {fileName}");
        return process;
    }

    public static async Task<string> RunStdoutAsync(string fileName, IReadOnlyList<string> args, CancellationToken cancellationToken)
    {
        using var process = Start(fileName, args, redirectStdout: true);
        var stdoutTask = process.StandardOutput.ReadToEndAsync(cancellationToken);
        var stderrTask = process.StandardError.ReadToEndAsync(cancellationToken);
        await process.WaitForExitAsync(cancellationToken);

        var stdout = await stdoutTask;
        var stderr = await stderrTask;
        if (process.ExitCode != 0)
            throw new InvalidOperationException($"{fileName} exited with code {process.ExitCode}: {stderr}");

        return stdout;
    }

    public static async Task RunCheckedAsync(string fileName, IReadOnlyList<string> args, CancellationToken cancellationToken)
    {
        using var process = Start(fileName, args, redirectStdout: false);
        var stderr = await process.StandardError.ReadToEndAsync(cancellationToken);
        await process.WaitForExitAsync(cancellationToken);

        if (process.ExitCode != 0)
            throw new InvalidOperationException($"{fileName} exited with code {process.ExitCode}: {stderr}");
    }
}
