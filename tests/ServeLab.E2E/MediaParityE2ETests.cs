using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text.Json;
using Microsoft.Playwright;
using ServeLab.Core.Audio;
using Xunit.Abstractions;

namespace ServeLab.E2E;

/// <summary>
/// Milestone 4.1: browser decode (mp4box + WebCodecs) and audio (AudioDecoder + OfflineAudioContext) against
/// the FFmpeg test runner on the 7 production presets of serve-001/002 plus one original d1-match and practice clip.
/// </summary>
[Collection(WebAppCollection.Name)]
public sealed class MediaParityE2ETests(ServeLabWebFixture fixture, ITestOutputHelper output)
{
    private const double MaxTimestampErrorSeconds = 0.002;
    private const double MaxOnsetErrorSeconds = 0.005;
    // 32 px thumbnails: measured 3.8-4.8 with high-quality canvas smoothing; a turned frame gives 44-69.
    private const double MaxFirstFrameMad = 8.0;
    private const double MaxColourBias = 4.0;

    [Fact]
    [Trait("Category", "FullDataset")]
    public async Task BrowserMedia_AllPresets_MatchFfmpegTimestampsDimensionsAndAudioOnsets()
    {
        var dataRoot = Path.Combine(Directory.GetParent(fixture.RepoRoot)!.FullName, "serve-app-handoff", "servelab-data");
        // every-second-frame/ holds the 30 fps validation copy (PracticeFrameRateValidationTests), not a filming preset.
        var files = Directory.GetDirectories(Path.Combine(dataRoot, "converted"))
            .Where(dir => Path.GetFileName(dir) != "every-second-frame")
            .SelectMany(dir => Directory.GetFiles(dir).Where(f => !f.EndsWith(".sha256", StringComparison.Ordinal)))
            .OrderBy(f => f, StringComparer.Ordinal)
            .ToList();
        var clips = Path.Combine(dataRoot, "serve-benchmark", "clips_blurred");
        files.Add(Directory.GetFiles(clips, "d1-match_01_*.mp4").Single());
        files.Add(Directory.GetFiles(clips, "practice_*.mp4").OrderBy(f => f, StringComparer.Ordinal).First());
        Assert.True(files.Count >= 16, $"Expected 14 converted files plus 2 originals, found {files.Count}");

        var failures = new List<string>();
        var page = await fixture.Browser.NewPageAsync();
        try
        {
            foreach (var path in files)
            {
                var label = $"{Path.GetFileName(Path.GetDirectoryName(path))}/{Path.GetFileName(path)}";
                await page.GotoAsync($"{fixture.BaseUrl}/diagnostics/media", new PageGotoOptions { WaitUntil = WaitUntilState.NetworkIdle });
                await page.Locator("#media-file").SetInputFilesAsync(path);
                await page.Locator("[data-testid='btn-media-run']").ClickAsync();
                await page.Locator("[data-testid='media-status']").Filter(new LocatorFilterOptions { HasTextRegex = new("^Done") })
                    .WaitForAsync(new LocatorWaitForOptions { Timeout = 120_000 });
                using var report = JsonDocument.Parse(await page.Locator("[data-testid='media-report']").InnerTextAsync());
                var r = report.RootElement;
                if (r.TryGetProperty("error", out var err))
                {
                    failures.Add($"{label}: browser error {err.GetString()}");
                    continue;
                }

                var info = r.GetProperty("info");
                if (!info.GetProperty("Supported").GetBoolean())
                {
                    failures.Add($"{label}: unsupported in browser ({info.GetProperty("Codec").GetString()}: {info.GetProperty("Error").GetString()})");
                    continue;
                }

                var reference = await ReadReferenceAsync(path);
                failures.AddRange(Compare(label, r, reference));
            }
        }
        finally
        {
            await page.CloseAsync();
        }

        Assert.True(failures.Count == 0, string.Join("\n", failures));
    }

    private IEnumerable<string> Compare(string label, JsonElement r, Reference reference)
    {
        var info = r.GetProperty("info");
        var native = Doubles(r.GetProperty("nativeTimestamps"));
        var fps5 = Doubles(r.GetProperty("fps5Timestamps"));
        var range = Doubles(r.GetProperty("range1To2Timestamps"));
        var onsets = Doubles(r.GetProperty("audioOnsets"));

        var maxTsErr = native.Count == reference.Timestamps.Count
            ? native.Zip(reference.Timestamps, (a, b) => Math.Abs(a - b)).DefaultIfEmpty(0).Max()
            : double.NaN;
        var refRange = reference.Timestamps.Where(t => t >= 1.0 && t < 2.0).ToList();
        // FFmpeg fps filter selection (pixel-matched against 'ffmpeg -vf fps=5' on all presets): slot k = frames with
        // round(t * 5) == k, half away from zero, last one kept; slots below round((last t + last duration) * 5).
        var expected5 = Fps5Selection(reference.Timestamps, reference.LastDuration);
        var fps5MaxGridErr = fps5.Count == expected5.Count
            ? fps5.Zip(expected5, (a, b) => Math.Abs(a - b)).DefaultIfEmpty(0).Max()
            : double.PositiveInfinity;
        var onsetPairs = reference.Onsets.Select(o => onsets.Count == 0 ? double.PositiveInfinity : onsets.Min(b => Math.Abs(b - o))).ToList();
        var onsetsMatched = onsetPairs.Count(d => d <= MaxOnsetErrorSeconds);

        output.WriteLine(
            $"{label,-52} {info.GetProperty("Codec").GetString(),-14} rot={info.GetProperty("RotationDegrees").GetInt32(),4} " +
            $"disp={info.GetProperty("DisplayWidth").GetInt32()}x{info.GetProperty("DisplayHeight").GetInt32()} (ref {reference.DisplayWidth}x{reference.DisplayHeight}) | " +
            $"frames {native.Count}/{reference.Timestamps.Count} maxErr={maxTsErr * 1000:F2} ms | range {range.Count}/{refRange.Count} | " +
            $"5fps n={fps5.Count} gridErr={fps5MaxGridErr * 1000:F1} ms | onsets {onsetsMatched}/{reference.Onsets.Count} (browser {onsets.Count}) " +
            $"max={onsetPairs.DefaultIfEmpty(0).Max() * 1000:F1} ms | audio {r.GetProperty("audioSamples").GetInt32()}/{reference.AudioSamples} | read {r.GetProperty("nativeReadMs").GetInt64()} ms");

        // The browser analyses at most 1920 px on the long side (mediaWorker MAX_ANALYSIS_LONG_SIDE, 14 Dec 2026).
        var capScale = Math.Min(1.0, 1920.0 / Math.Max(reference.DisplayWidth, reference.DisplayHeight));
        var expectW = (int)Math.Round(reference.DisplayWidth * capScale);
        var expectH = (int)Math.Round(reference.DisplayHeight * capScale);
        if (info.GetProperty("DisplayWidth").GetInt32() != expectW || info.GetProperty("DisplayHeight").GetInt32() != expectH)
            yield return $"{label}: display size {info.GetProperty("DisplayWidth").GetInt32()}x{info.GetProperty("DisplayHeight").GetInt32()} != {expectW}x{expectH} (source {reference.DisplayWidth}x{reference.DisplayHeight})";
        if (native.Count != reference.Timestamps.Count)
            yield return $"{label}: native frames {native.Count} != ffprobe {reference.Timestamps.Count}";
        else if (maxTsErr > MaxTimestampErrorSeconds)
            yield return $"{label}: native timestamp error {maxTsErr * 1000:F2} ms > {MaxTimestampErrorSeconds * 1000:F0} ms";
        if (range.Count != refRange.Count || range.Zip(refRange, (a, b) => Math.Abs(a - b)).Any(d => d > MaxTimestampErrorSeconds))
            yield return $"{label}: range [1,2) frames {range.Count} vs {refRange.Count} or timestamps differ";
        if (fps5MaxGridErr > MaxTimestampErrorSeconds)
            yield return $"{label}: 5 fps frames differ from FFmpeg's fps filter selection ({fps5.Count} vs {expected5.Count} frames, max {fps5MaxGridErr * 1000:F1} ms)";
        var thumb = r.GetProperty("downscaledFrame");
        var tw = thumb.GetProperty("width").GetInt32();
        var th = thumb.GetProperty("height").GetInt32();
        var browserPx = Convert.FromBase64String(thumb.GetProperty("firstFrameRgbaBase64").GetString()!);
        var refPx = FirstFrameRgba(reference.Path, tw, th);
        var mad = browserPx.Length == refPx.Length
            ? Enumerable.Range(0, browserPx.Length).Where(i => i % 4 != 3).Average(i => Math.Abs(browserPx[i] - refPx[i]))
            : double.NaN;
        var flipped = FirstFrameRgba(reference.Path, tw, th, "hflip,vflip,");
        var madFlipped = browserPx.Length == flipped.Length
            ? Enumerable.Range(0, browserPx.Length).Where(i => i % 4 != 3).Average(i => Math.Abs(browserPx[i] - flipped[i]))
            : double.NaN;
        var signed = Enumerable.Range(0, 3).Select(c => browserPx.Length == refPx.Length
            ? Enumerable.Range(0, browserPx.Length / 4).Average(i => browserPx[i * 4 + c] - refPx[i * 4 + c]) : double.NaN).ToArray();
        output.WriteLine($"{"",-52} first frame {tw}x{th} mean abs RGB diff = {mad:F1} (180 deg turned: {madFlipped:F1}), signed R/G/B = {signed[0]:+0.0;-0.0}/{signed[1]:+0.0;-0.0}/{signed[2]:+0.0;-0.0}");
        if (!(mad <= MaxFirstFrameMad) || !(mad < madFlipped / 2))
            yield return $"{label}: first frame differs from FFmpeg (mean abs RGB {mad:F1}, 180 deg control {madFlipped:F1}): orientation wrong";
        if (signed.Any(v => !(Math.Abs(v) <= MaxColourBias)))
            yield return $"{label}: colour bias R/G/B {signed[0]:F1}/{signed[1]:F1}/{signed[2]:F1} > {MaxColourBias}";
        if (reference.Onsets.Count != onsets.Count || onsetsMatched != reference.Onsets.Count)
            yield return $"{label}: audio onsets {onsetsMatched}/{reference.Onsets.Count} within {MaxOnsetErrorSeconds * 1000:F0} ms, browser found {onsets.Count}";
    }

    private static List<double> Doubles(JsonElement array) => array.EnumerateArray().Select(e => e.GetDouble()).ToList();

    private sealed record Reference(string Path, List<double> Timestamps, double LastDuration, int DisplayWidth, int DisplayHeight, List<double> Onsets, int AudioSamples);

    private static List<double> Fps5Selection(List<double> ts, double lastDuration)
    {
        // Integer microseconds, as the worker computes (2.066667 + 0.033333 must give slot 10.5 exactly).
        static long Us(double t) => (long)Math.Round(t * 1e6);
        static long RoundAway(long us) => (long)Math.Round(us * 5 / 1e6, MidpointRounding.AwayFromZero);
        if (ts.Count == 0) return [];
        var slotEnd = RoundAway(Us(ts[^1]) + Us(lastDuration));
        var last = new SortedDictionary<long, double>();
        foreach (var t in ts.Order())
        {
            var k = RoundAway(Us(t));
            if (k >= 0 && k < slotEnd) last[k] = t;
        }
        return last.Values.ToList();
    }

    private static byte[] FirstFrameRgba(string path, int w, int h, string preFilter = "") =>
        RunBytesAsync("ffmpeg", ["-v", "error", "-i", path, "-frames:v", "1", "-vf", $"{preFilter}scale={w}:{h}:flags=area", "-f", "rawvideo", "-pix_fmt", "rgba", "pipe:1"]).GetAwaiter().GetResult();

    private static async Task<Reference> ReadReferenceAsync(string path)
    {
        var rows = (await RunAsync("ffprobe", ["-v", "error", "-select_streams", "v:0", "-show_entries", "frame=best_effort_timestamp_time,duration_time", "-of", "csv=p=0", path]))
            .Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
            .Select(l => l.Split(',', StringSplitOptions.TrimEntries))
            .ToList();
        var ts = rows.Select(r => double.Parse(r[0], CultureInfo.InvariantCulture)).ToList();
        var lastDuration = rows.Count > 0 && rows[^1].Length > 1 && double.TryParse(rows[^1][1], CultureInfo.InvariantCulture, out var ld) ? ld : 0.0;

        using var probe = JsonDocument.Parse(await RunAsync("ffprobe", ["-v", "quiet", "-print_format", "json", "-show_streams", "-select_streams", "v:0", path]));
        var vs = probe.RootElement.GetProperty("streams")[0];
        var w = vs.GetProperty("width").GetInt32();
        var h = vs.GetProperty("height").GetInt32();
        var rotation = 0;
        if (vs.TryGetProperty("side_data_list", out var sd))
            foreach (var item in sd.EnumerateArray())
                if (item.TryGetProperty("rotation", out var rot)) rotation = rot.GetInt32();
        var rot90 = Math.Abs(rotation) % 180 == 90;

        var pcm = await RunBytesAsync("ffmpeg", ["-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", "48000", "-f", "f32le", "pipe:1"]);
        var samples = MemoryMarshal.Cast<byte, float>(pcm.AsSpan(0, pcm.Length / 4 * 4)).ToArray();
        var onsets = AudioOnsetDetector.DetectOnsets(samples, 48000, 1).Select(o => o.TimestampSeconds).ToList();

        return new Reference(path, ts, lastDuration, rot90 ? h : w, rot90 ? w : h, onsets, samples.Length);
    }

    private static async Task<string> RunAsync(string exe, string[] args) =>
        System.Text.Encoding.UTF8.GetString(await RunBytesAsync(exe, args));

    private static async Task<byte[]> RunBytesAsync(string exe, string[] args)
    {
        var psi = new ProcessStartInfo(exe) { RedirectStandardOutput = true, RedirectStandardError = true, UseShellExecute = false };
        foreach (var a in args) psi.ArgumentList.Add(a);
        using var p = Process.Start(psi)!;
        using var ms = new MemoryStream();
        var err = p.StandardError.ReadToEndAsync();
        await p.StandardOutput.BaseStream.CopyToAsync(ms);
        await p.WaitForExitAsync();
        await err;
        return ms.ToArray();
    }
}
