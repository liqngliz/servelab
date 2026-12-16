using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Microsoft.JSInterop;
using ServeLab.Core.Detection;
using ServeLab.Pipeline;

namespace ServeLab.Shared.Media;

/// <summary>
/// Browser media: demux and decode in a Web Worker (mp4box.js + WebCodecs), audio via WebCodecs AudioDecoder
/// resampled to mono float PCM. Frames reach .NET in batches, downscaled to MediaReadOptions.MaxPixelWidth.
/// </summary>
public sealed class BrowserMediaFileOpener(IJSRuntime js) : IMediaFileOpener
{
    private IJSObjectReference? _module;

    public async Task<IMediaFileSession> OpenAsync(
        string fileInputElementId, MediaReadOptions options, CancellationToken cancellationToken = default)
    {
        _module ??= await js.InvokeAsync<IJSObjectReference>("import", cancellationToken, "./js/mediaInterop.js");
        var opened = await _module.InvokeAsync<OpenResult>("openFile", cancellationToken, fileInputElementId);
        var i = opened.Info;
        var info = new MediaFileInfo(
            FileName: i.FileName ?? string.Empty,
            FileSizeBytes: i.FileSizeBytes,
            Supported: i.Supported,
            Error: i.Error,
            Codec: i.Codec ?? string.Empty,
            Width: i.Width,
            Height: i.Height,
            DisplayWidth: i.DisplayWidth,
            DisplayHeight: i.DisplayHeight,
            RotationDegrees: i.RotationDegrees,
            FrameCount: i.FrameCount,
            NominalFps: i.NominalFps,
            DurationSeconds: i.DurationSeconds,
            AudioSampleRateHz: i.AudioSampleRateHz,
            AudioChannels: i.AudioChannels,
            AudioCodec: i.AudioCodec,
            SourceFps: i.SourceFps > i.NominalFps + 1 ? i.SourceFps : 0);
        return new BrowserMediaFileSession(_module, opened.SessionId, info, options);
    }

    private sealed record OpenResult(int SessionId, JsInfo Info);

    private sealed record JsInfo(
        bool Supported, string? Error, string? Codec, int Width, int Height, int DisplayWidth, int DisplayHeight,
        int RotationDegrees, int FrameCount, double NominalFps, double DurationSeconds, int AudioSampleRateHz,
        int AudioChannels, string? AudioCodec, string? FileName, long FileSizeBytes, double SourceFps);
}

/// <summary>Model run time spent in the worker for a browser media session.</summary>
public interface IInferenceTiming
{
    double InferenceMs { get; }

    /// <summary>Ball model: emitted frame slots requested, triples run, slots served from earlier passes.</summary>
    (int Slots, int Passes, int CachedSlots) WasbStats { get; }
}

/// <summary>Result of the device check run before an analysis.</summary>
public sealed record DeviceCheck(
    bool GpuLost, bool DecodeInSoftware, double? GpuDiff, string? GpuError, double? DecodeDiff, string? Formats, int Frames, int Ms);

/// <summary>A browser media session can check the device (GPU and video decoder) before an analysis.</summary>
public interface IDeviceCheck
{
    Task<DeviceCheck> CheckDeviceAsync(CancellationToken cancellationToken = default);
}

internal sealed class BrowserMediaFileSession(
    IJSObjectReference module, int sessionId, MediaFileInfo info, MediaReadOptions options) : IMediaFileSession, IInferenceTiming, IDeviceCheck
{
    public MediaFileInfo Info { get; } = info;

    public async Task<DeviceCheck> CheckDeviceAsync(CancellationToken cancellationToken = default) =>
        await module.InvokeAsync<DeviceCheck>("selfTest", cancellationToken, sessionId, options.InferenceBackend);

    public double InferenceMs { get; private set; }

    public IBallDetector CreateBallDetector(float scoreThreshold = 0.5f, IReadOnlyList<NormalizedRect>? overlayMasks = null) =>
        new BrowserBallDetector(this, scoreThreshold, overlayMasks ?? WasbBallCodec.DefaultOverlayMasks);

    public IPoseDetector CreatePoseDetector(IReadOnlyList<NormalizedRect>? overlayMasks = null) =>
        new BrowserPoseDetector(this, overlayMasks ?? WasbBallCodec.DefaultOverlayMasks);

    public ICourtSequenceDetector CreateCourtDetector(IReadOnlyList<NormalizedRect>? overlayMasks = null) =>
        new BrowserCourtDetector(this, new CourtDetector(overlayMasks));

    internal sealed record WasbTriple(double[] Timestamps, int EmitFrom, int EmitTo);

    // Runs the ball model on each triple; returns, per emitted slot in order, the heatmap pixels above threshold.
    internal async Task<List<(int[] Index, float[] Value)>> RunWasbAsync(
        IReadOnlyList<WasbTriple> triples, NormalizedRect? crop, IReadOnlyList<NormalizedRect> masks, float threshold, CancellationToken ct)
    {
        var meta = await module.InvokeAsync<InferenceResult>("runWasb", ct, sessionId, new
        {
            triples,
            crop = crop is { } c ? new { x = c.X, y = c.Y, width = c.Width, height = c.Height } : null,
            masks = masks.Select(m => new { x = m.X, y = m.Y, width = m.Width, height = m.Height }),
            threshold,
            backend = options.InferenceBackend,
            reuse = options.WasbReuse
        });
        InferenceMs += meta.InferenceMs;
        if (meta.WasbStats is { } w)
            WasbStats = (w.Slots, w.Passes, w.CachedSlots);
        var bytes = await module.InvokeAsync<byte[]>("takePixels", ct, sessionId);
        var slots = new List<(int[], float[])>();
        var off = 0;
        foreach (var t in triples)
        {
            for (var slot = t.EmitFrom; slot < t.EmitTo; slot++)
            {
                var n = BitConverter.ToInt32(bytes, off);
                off += 4;
                var idx = MemoryMarshal.Cast<byte, int>(bytes.AsSpan(off, n * 4)).ToArray();
                off += n * 4;
                var val = MemoryMarshal.Cast<byte, float>(bytes.AsSpan(off, n * 4)).ToArray();
                off += n * 4;
                slots.Add((idx, val));
            }
        }

        return slots;
    }

    internal async Task<float[]> RunPoseAsync(IReadOnlyList<double> timestamps, IReadOnlyList<NormalizedRect> masks, int maxSide, CancellationToken ct)
    {
        var meta = await module.InvokeAsync<InferenceResult>("runPose", ct, sessionId, new
        {
            timestamps,
            masks = masks.Select(m => new { x = m.X, y = m.Y, width = m.Width, height = m.Height }),
            maxSide,
            backend = options.InferenceBackend
        });
        InferenceMs += meta.InferenceMs;
        var bytes = await module.InvokeAsync<byte[]>("takePixels", ct, sessionId);
        return MemoryMarshal.Cast<byte, float>(bytes).ToArray();
    }

    public (int Slots, int Passes, int CachedSlots) WasbStats { get; private set; }

    private sealed record WasbCounters(int Slots, int Passes, int CachedSlots);
    private sealed record InferenceResult(double InferenceMs, WasbCounters? WasbStats = null);

    public Task<VideoMetadata> ProbeAsync(CancellationToken cancellationToken = default) =>
        Task.FromResult(new VideoMetadata(
            MediaId: Info.FileName,
            Width: Info.Width,
            Height: Info.Height,
            NominalFps: Info.NominalFps,
            DurationSeconds: Info.DurationSeconds,
            VideoCodec: CodecName(Info.Codec),
            RotationDegrees: Info.RotationDegrees,
            AudioSampleRateHz: Info.AudioSampleRateHz,
            AudioChannels: Info.AudioChannels,
            IsCodecSupported: Info.Supported));

    public async IAsyncEnumerable<VideoFrame> ReadFramesAsync(
        double? startSeconds = null,
        double? endSeconds = null,
        int? targetFps = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        if (!Info.Supported)
            throw new NotSupportedException(Info.Error ?? $"Video codec {Info.Codec} cannot be decoded by this browser.");

        var pixels = options.FullRatePixels || targetFps is > 0;
        var read = await module.InvokeAsync<BeginReadResult>(
            "beginRead", cancellationToken, sessionId, startSeconds, endSeconds, targetFps, options.MaxPixelWidth, pixels);
        await foreach (var f in ReadBatchesAsync(read, cancellationToken))
            yield return f;
    }

    public async IAsyncEnumerable<VideoFrame> ReadFramesAtAsync(
        IReadOnlyList<double> timestampsSeconds,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        if (!Info.Supported)
            throw new NotSupportedException(Info.Error ?? $"Video codec {Info.Codec} cannot be decoded by this browser.");

        var read = await module.InvokeAsync<BeginReadResult>("beginReadAt", cancellationToken, sessionId, timestampsSeconds, 0);
        await foreach (var f in ReadBatchesAsync(read, cancellationToken))
            yield return f;
    }

    private async IAsyncEnumerable<VideoFrame> ReadBatchesAsync(
        BeginReadResult read,
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        var done = read.FrameCount == 0;
        try
        {
            while (!done)
            {
                var batch = await module.InvokeAsync<BatchResult>(
                    "nextBatch", cancellationToken, sessionId, read.ReadId, Math.Max(1, options.FramesPerBatch));
                var pixels = await module.InvokeAsync<byte[]>("takePixels", cancellationToken, sessionId);
                var offset = 0;
                foreach (var f in batch.Frames)
                {
                    var size = f.PixelWidth * f.PixelHeight * 4;
                    yield return new VideoFrame(
                        f.Index, f.TimestampSeconds, f.Width, f.Height, pixels.AsMemory(offset, size), f.PixelWidth, f.PixelHeight);
                    offset += size;
                }

                done = batch.Done;
            }
        }
        finally
        {
            if (!done)
                await module.InvokeVoidAsync("endRead", sessionId, read.ReadId);
        }
    }

    /// <summary>Why audio was not decoded or which fallback decoded it; null when WebCodecs decoded it or before a read.</summary>
    public string? AudioNote { get; private set; }

    /// <summary>Audio is optional: any decode failure gives null and the analysis times serves from the video.</summary>
    public async Task<AudioTrack?> ReadAudioAsync(CancellationToken cancellationToken = default)
    {
        byte[] bytes;
        try
        {
            bytes = await module.InvokeAsync<byte[]>("readAudio", cancellationToken, sessionId, options.AudioSampleRateHz);
            AudioNote = await module.InvokeAsync<string?>("audioNote", cancellationToken, sessionId);
        }
        catch (JSException ex)
        {
            AudioNote = $"audio not decoded ({ex.Message})";
            return null;
        }

        if (bytes.Length < sizeof(float))
            return null;

        var samples = new float[bytes.Length / sizeof(float)];
        MemoryMarshal.Cast<byte, float>(bytes.AsSpan(0, samples.Length * sizeof(float))).CopyTo(samples);
        return new AudioTrack(options.AudioSampleRateHz, 1, samples);
    }

    public async ValueTask DisposeAsync()
    {
        try
        {
            await module.InvokeVoidAsync("closeSession", sessionId);
        }
        catch (JSDisconnectedException)
        {
        }
    }

    // ffprobe codec names, so browser and validation metadata read the same.
    private static string CodecName(string codec) => codec switch
    {
        _ when codec.StartsWith("avc1", StringComparison.Ordinal) || codec.StartsWith("avc3", StringComparison.Ordinal) => "h264",
        _ when codec.StartsWith("hvc1", StringComparison.Ordinal) || codec.StartsWith("hev1", StringComparison.Ordinal) => "hevc",
        _ when codec.StartsWith("vp09", StringComparison.Ordinal) => "vp9",
        _ when codec.StartsWith("av01", StringComparison.Ordinal) => "av1",
        _ => codec
    };

    private sealed record BeginReadResult(int ReadId, int FrameCount);

    private sealed record BatchFrame(int Index, double TimestampSeconds, int Width, int Height, int PixelWidth, int PixelHeight);

    private sealed record BatchResult(BatchFrame[] Frames, bool Done);
}
