using System.Diagnostics;
using System.Text.Json;
using Microsoft.Playwright;
using ServeLab.Pipeline;
using ServeLab.Validation;
using Xunit.Abstractions;

namespace ServeLab.E2E;

/// <summary>
/// Milestone 4.3: ServeAnalysisPipeline in the browser (worker decode, onnxruntime-web, court detection on
/// re-decoded full-size frames) against the native validation runner (FFmpeg, ONNX Runtime). Full-video and
/// diagnostic tests report the per-serve 2% / 0.10 m comparison against one native run without asserting it.
/// </summary>
[Collection(WebAppCollection.Name)]
public sealed class PipelineParityE2ETests(ServeLabWebFixture fixture, ITestOutputHelper output)
{
    private const double MaxSpeedRelative = 0.02;
    private const double MaxBounceMeters = 0.10;

    // Target (owner decision 12 Dec 2026, replaces "within 2% / 0.10 m of one native run"): the native runner moves
    // 2-10% in speed and up to 0.5 m in bounce when ball detections shift by half a pixel, so the browser result
    // must fall inside the native runner's own spread: the base run plus 10 runs with ball detections jittered
    // by sigma 0.5 px and 0.01 confidence (inside the stage 4.2 tolerance).
    private const int JitterRuns = 10;

    [Fact]
    [Trait("Category", "FullDataset")]
    public async Task BrowserPipeline_SampleClips_WithinNativeRunnerSpread()
    {
        var paths = ValidationPaths.Discover();
        var clips = new[] { "d1-match_01_*.mp4", "practice_01_*.mp4", "rec-match_01_*.mp4" }
            .Select(p => Directory.GetFiles(paths.ClipsBlurredDir, p).Single())
            .ToList();

        using var ball = new OnnxWasbBallDetector(paths.WasbOnnxModelPath);
        using var pose = new OnnxMoveNetPoseDetector(paths.MoveNetOnnxModelPath);
        var failures = new List<string>();
        foreach (var clip in clips)
        {
            var name = Path.GetFileName(clip)[..14];
            var browser = await RunBrowserAsync(clip, "clip", failures, name);
            if (browser is null)
                continue;

            var native = new List<ServeMeasurement>();
            for (var seed = 0; seed <= JitterRuns; seed++)
            {
                var jitter = new JitterBallDetector(ball, seed == 0 ? null : new Random(seed));
                await using var video = new FfprobeVideoSource(name, clip);
                await using var audio = new FfmpegAudioSource(clip);
                native.Add(await new ServeAnalysisPipeline(new ServeDetector(pose, jitter), new CourtDetector(), jitter, pose, includeOtherServerEnds: true)
                    .AnalyzeServeClipAsync(video, audio));
            }

            _ = Compare(name, browser.Value.GetProperty("result"), native[0]).ToList();
            failures.AddRange(CompareWithSpread(name, browser.Value.GetProperty("result"), native));
        }

        Assert.True(failures.Count == 0, string.Join("\n", failures));
    }

    private IEnumerable<string> CompareWithSpread(string name, JsonElement b, IReadOnlyList<ServeMeasurement> native)
    {
        double? D(string p) => b.TryGetProperty(p, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetDouble() : null;
        var speed = D("SpeedKmh");
        var speeds = native.Where(n => n.SpeedKmh.HasValue).Select(n => n.SpeedKmh!.Value).ToList();
        var calls = native.Select(n => n.Result.ToString()).Distinct().ToList();
        var landed = native.Where(n => n.BounceFromNetM.HasValue && n.BounceFromCentreM.HasValue)
            .Select(n => (N: n.BounceFromNetM!.Value, C: n.BounceFromCentreM!.Value)).ToList();
        var result = b.GetProperty("Result").GetString()!;
        var (bn, bc) = (D("BounceFromNetM"), D("BounceFromCentreM"));

        var (mn, mc) = landed.Count > 0 ? (landed.Average(x => x.N), landed.Average(x => x.C)) : (double.NaN, double.NaN);
        var radius = landed.Count > 0 ? landed.Max(x => double.Hypot(x.N - mn, x.C - mc)) : double.NaN;
        var bDist = bn.HasValue && bc.HasValue ? double.Hypot(bn.Value - mn, bc.Value - mc) : double.NaN;
        output.WriteLine(
            $"  {name}: browser {speed:F1} km/h, native spread {speeds.Min():F1}..{speeds.Max():F1} ({speeds.Count} runs) | " +
            $"call {result}, native {string.Join("/", calls)} | bounce {bDist:F3} m from native mean, native radius {radius:F3} m");

        if (speed is null || speeds.Count == 0 || speed < speeds.Min() || speed > speeds.Max())
            yield return $"{name}: speed {speed:F1} km/h outside native spread {speeds.Min():F1}..{speeds.Max():F1}";
        if (!calls.Contains(result))
            yield return $"{name}: call {result} not among native calls {string.Join("/", calls)}";
        if (double.IsNaN(bDist) != double.IsNaN(radius) || bDist > radius)
            yield return $"{name}: bounce {bDist:F3} m from native mean, outside native radius {radius:F3} m";
    }

    [Fact]
    [Trait("Category", "FullDataset")]
    public async Task BrowserPipeline_FullVideo_RunsEndToEnd()
    {
        var paths = ValidationPaths.Discover();
        var path = Path.Combine(paths.FullVideosDir, "d1-match_full_blurred.mp4");
        var failures = new List<string>();
        var browser = await RunBrowserAsync(path, "video", failures, "d1-match full");
        Assert.True(browser is not null, string.Join("\n", failures));
        var result = browser.Value.GetProperty("result");

        using var ball = new OnnxWasbBallDetector(paths.WasbOnnxModelPath);
        using var pose = new OnnxMoveNetPoseDetector(paths.MoveNetOnnxModelPath);
        await using var video = new FfprobeVideoSource("d1-match_full", path);
        await using var audio = new FfmpegAudioSource(path);
        var sw = Stopwatch.StartNew();
        var native = await new ServeAnalysisPipeline(new ServeDetector(pose, ball), new CourtDetector(), ball, pose).AnalyzeVideoAsync(video, audio);
        output.WriteLine($"native {sw.Elapsed.TotalSeconds:F1} s");

        // Report only: serve detection and per-serve values against the native run of the same video.
        var bServes = result.GetProperty("DetectedServes").EnumerateArray().Select(s => s.GetProperty("ContactSeconds").GetDouble()).ToList();
        output.WriteLine($"detected serves: browser {bServes.Count}, native {native.DetectedServes.Count}");
        var bMeas = result.GetProperty("Measurements").EnumerateArray().ToList();
        var matched = 0;
        foreach (var n in native.Measurements)
        {
            var b = bMeas.FirstOrDefault(m => Math.Abs(m.GetProperty("Serve").GetProperty("ContactSeconds").GetDouble() - n.Serve.ContactSeconds) < 0.3);
            if (b.ValueKind == JsonValueKind.Undefined)
            {
                output.WriteLine($"  serve @{n.Serve.ContactSeconds:F2}s: native only");
                continue;
            }
            matched++;
            Compare($"serve @{n.Serve.ContactSeconds:F2}s", b, n).ToList();
        }
        output.WriteLine($"measured serves: browser {bMeas.Count}, native {native.Measurements.Count}, matched {matched}");
    }

    // Diagnostic: native runs with one browser input swapped in at a time (ball, pose, audio), to find which input
    // moves the result.
    [Fact]
    [Trait("Category", "FullDataset")]
    public async Task BrowserInputs_SampleClips_ReplayedInNativeRunner()
    {
        var paths = ValidationPaths.Discover();
        using var ball = new OnnxWasbBallDetector(paths.WasbOnnxModelPath);
        using var pose = new OnnxMoveNetPoseDetector(paths.MoveNetOnnxModelPath);
        foreach (var pattern in new[] { "d1-match_01_*.mp4", "practice_01_*.mp4", "rec-match_01_*.mp4" })
        {
            var clip = Directory.GetFiles(paths.ClipsBlurredDir, pattern).Single();
            var name = Path.GetFileName(clip)[..14];
            var failures = new List<string>();
            var browser = await RunBrowserAsync(clip, "clip&trace=1", failures, name);
            Assert.True(browser is not null, string.Join("\n", failures));
            var trace = browser.Value.GetProperty("trace");
            var b = browser.Value.GetProperty("result");
            output.WriteLine($"  {name} browser: impact {b.GetProperty("SpeedKmh").GetDouble():F1} km/h, bounce ({b.GetProperty("BounceFromNetM").GetDouble():F2},{b.GetProperty("BounceFromCentreM").GetDouble():F2}), contact {b.GetProperty("Serve").GetProperty("ContactSeconds").GetDouble():F3}");

            foreach (var (label, rb, rp, ra) in new[]
                     {
                         ("native", false, false, false), ("ball", true, false, false), ("pose", false, true, false),
                         ("audio", false, false, true), ("all", true, true, true)
                     })
            {
                var replay = new ReplayDetectors(trace.GetProperty("calls"), ball, pose) { ReplayBall = rb, ReplayPose = rp };
                await using var video = new FfprobeVideoSource(name, clip);
                await using IAudioSource audio = ra ? new ReplayAudioSource(trace.GetProperty("audio").GetString()!) : new FfmpegAudioSource(clip);
                var m = await new ServeAnalysisPipeline(new ServeDetector(replay, replay), new CourtDetector(), replay, replay, includeOtherServerEnds: true)
                    .AnalyzeServeClipAsync(video, audio);
                output.WriteLine($"    {label,-7} impact {m.SpeedKmh:F1} km/h, bounce ({m.BounceFromNetM:F2},{m.BounceFromCentreM:F2}), contact {m.Serve.ContactSeconds:F3} | replayed {replay.Replayed}, missed {replay.Missed}");
            }
        }
    }

    private sealed class JitterBallDetector(IBallDetector inner, Random? rng) : IBallDetector
    {
        public async Task<IReadOnlyList<BallDetection>> DetectBallAsync(IReadOnlyList<VideoFrame> frames, CancellationToken ct = default) =>
            Jitter(await inner.DetectBallAsync(frames, ct));

        public async Task<IReadOnlyList<BallDetection>> DetectBallCandidatesAsync(IReadOnlyList<VideoFrame> frames, int max = 3, float? threshold = null, CancellationToken ct = default) =>
            Jitter(await inner.DetectBallCandidatesAsync(frames, max, threshold, ct));

        public async Task<IReadOnlyList<BallDetection>> DetectBallInCropAsync(IReadOnlyList<VideoFrame> frames, ServeLab.Core.Detection.NormalizedRect crop, int max = 2, float? threshold = null, CancellationToken ct = default) =>
            Jitter(await inner.DetectBallInCropAsync(frames, crop, max, threshold, ct));

        private IReadOnlyList<BallDetection> Jitter(IReadOnlyList<BallDetection> d) => rng is null
            ? d
            : d.Select(b => b with { X = b.X + Gauss(0.5), Y = b.Y + Gauss(0.5), Confidence = Math.Clamp(b.Confidence + Gauss(0.01), 0, 1) }).ToList();

        private double Gauss(double sigma) =>
            sigma * Math.Sqrt(-2 * Math.Log(1 - rng!.NextDouble())) * Math.Cos(2 * Math.PI * rng.NextDouble());
    }

    // Diagnostic: serve detection traces, browser against native (full-size pass-1 frames and 640 px box-downscaled ones).
    [Fact]
    [Trait("Category", "FullDataset")]
    public async Task ServeDetection_FullVideo_TracesAgainstNative()
    {
        var paths = ValidationPaths.Discover();
        var path = Path.Combine(paths.FullVideosDir, "d1-match_full_blurred.mp4");
        var failures = new List<string>();
        var browser = await RunBrowserAsync(path, "detect", failures, "d1-match full");
        Assert.True(browser is not null, string.Join("\n", failures));
        var r = browser.Value.GetProperty("result");
        output.WriteLine("browser: " + r.GetProperty("Diagnostics").ToString());

        using var ball = new OnnxWasbBallDetector(paths.WasbOnnxModelPath);
        using var pose = new OnnxMoveNetPoseDetector(paths.MoveNetOnnxModelPath);
        foreach (var (downscale, real) in new[] { (false, false), (true, false), (false, true) })
        {
            await using var video = new FfprobeVideoSource("d1-match_full", path, useRealTimestamps: real);
            var scaled = new DownscaledSampledReads(video, 640);
            IVideoSource source = downscale ? scaled : video;
            IPoseDetector poseIn = downscale ? new FullPixelPose(pose, scaled) : pose;
            await using var audio = new FfmpegAudioSource(path);
            var native = await new ServeDetector(poseIn, ball).DetectServesWithDiagnosticsAsync(source, audio);
            output.WriteLine($"native{(downscale ? " 640px" : "")}{(real ? " real-times" : "")}: serves {string.Join(", ", native.Serves.Select(s => $"{s.ContactSeconds:F2}"))}");
            output.WriteLine(JsonSerializer.Serialize(native.Diagnostics));
        }
    }

    // Pose on the full-size frames behind DownscaledSampledReads (the browser pose model decodes full size too).
    private sealed class FullPixelPose(IPoseDetector inner, DownscaledSampledReads reads) : IPoseDetector
    {
        public Task<IReadOnlyList<PoseDetection>> DetectPoseAsync(IReadOnlyList<VideoFrame> frames, CancellationToken ct = default) =>
            inner.DetectPoseAsync(frames.Select(f => reads.Full.Remove(f.TimestampSeconds, out var full) ? full : f).ToList(), ct);
    }

    // Pass-1 (target fps) frames box-downscaled to maxWidth, like the browser's 640 px signature frames.
    private sealed class DownscaledSampledReads(IVideoSource inner, int maxWidth) : IVideoSource
    {
        public Dictionary<double, VideoFrame> Full { get; } = [];

        public Task<VideoMetadata> ProbeAsync(CancellationToken ct = default) => inner.ProbeAsync(ct);

        public async IAsyncEnumerable<VideoFrame> ReadFramesAsync(double? start = null, double? end = null, int? targetFps = null,
            [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken ct = default)
        {
            await foreach (var f in inner.ReadFramesAsync(start, end, targetFps, ct))
            {
                if (targetFps is not > 0 || f.Width <= maxWidth) { yield return f; continue; }
                Full[f.TimestampSeconds] = f;
                var w = maxWidth;
                var h = (int)Math.Round(f.Height * (double)maxWidth / f.Width);
                var src = f.RgbaPixels.Span;
                var dst = new byte[w * h * 4];
                for (var y = 0; y < h; y++)
                for (var x = 0; x < w; x++)
                {
                    int x0 = x * f.Width / w, x1 = Math.Max(x0 + 1, (x + 1) * f.Width / w);
                    int y0 = y * f.Height / h, y1 = Math.Max(y0 + 1, (y + 1) * f.Height / h);
                    for (var c = 0; c < 4; c++)
                    {
                        var sum = 0;
                        for (var yy = y0; yy < y1; yy++)
                        for (var xx = x0; xx < x1; xx++)
                            sum += src[(yy * f.Width + xx) * 4 + c];
                        dst[(y * w + x) * 4 + c] = (byte)(sum / ((x1 - x0) * (y1 - y0)));
                    }
                }
                yield return f with { RgbaPixels = dst, PixelWidth = w, PixelHeight = h };
            }
        }

        public ValueTask DisposeAsync() => ValueTask.CompletedTask;
    }

    // Diagnostic: court calibration on browser-decoded against FFmpeg-decoded frames (every 8th frame).
    [Fact]
    [Trait("Category", "FullDataset")]
    public async Task BrowserCourt_SampleClips_ReportAgainstNative()
    {
        var paths = ValidationPaths.Discover();
        foreach (var pattern in new[] { "d1-match_01_*.mp4", "practice_01_*.mp4", "rec-match_01_*.mp4" })
        {
            var clip = Directory.GetFiles(paths.ClipsBlurredDir, pattern).Single();
            var name = Path.GetFileName(clip)[..14];
            var failures = new List<string>();
            var browser = await RunBrowserAsync(clip, "court", failures, name);
            Assert.True(browser is not null, string.Join("\n", failures));
            var b = browser.Value.GetProperty("result").EnumerateArray().ToList();

            await using var video = new FfprobeVideoSource(name, clip);
            var frames = new List<VideoFrame>();
            await foreach (var f in video.ReadFramesAsync())
                if (f.Index % 8 == 0)
                    frames.Add(f);
            var native = await new CourtDetector().CalibrateSequenceAsync(frames);
            for (var i = 0; i < Math.Min(b.Count, native.FrameCalibrations.Count); i++)
            {
                var n = native.FrameCalibrations[i];
                var bf = b[i].GetProperty("Focal");
                var bp = b[i].GetProperty("Position");
                var pos = bp.ValueKind == JsonValueKind.Array ? $"({bp[0].GetDouble():F3},{bp[1].GetDouble():F3},{bp[2].GetDouble():F3})" : "-";
                output.WriteLine(
                    $"  {name} f{frames[i].Index,3}: valid {b[i].GetProperty("IsValid").GetBoolean()}/{n.IsValid} | " +
                    $"res {b[i].GetProperty("GroundResidualPx").GetDouble():F2}/{n.GroundResidualPx:F2} px | " +
                    $"focal {(bf.ValueKind == JsonValueKind.Number ? bf.GetDouble() : double.NaN):F1}/{n.Camera?.FocalLengthPx:F1} | " +
                    $"pos {pos}/({n.Camera?.Position.X:F3},{n.Camera?.Position.Y:F3},{n.Camera?.Position.Z:F3})");
            }
        }
    }

    private async Task<JsonElement?> RunBrowserAsync(string file, string mode, List<string> failures, string name)
    {
        var page = await fixture.Browser.NewPageAsync();
        try
        {
            await page.GotoAsync($"{fixture.BaseUrl}/diagnostics/pipeline?backend=webgpu&mode={mode}", new PageGotoOptions { WaitUntil = WaitUntilState.NetworkIdle });
            await page.Locator("#pipeline-file").SetInputFilesAsync(file);
            await page.Locator("[data-testid='btn-pipeline-run']").ClickAsync();
            await page.Locator("[data-testid='pipeline-status']").Filter(new LocatorFilterOptions { HasTextRegex = new("^(Done|Cancelled)") })
                .WaitForAsync(new LocatorWaitForOptions { Timeout = 3_600_000 });
            var doc = JsonDocument.Parse(await page.Locator("[data-testid='pipeline-report']").InnerTextAsync());
            var r = doc.RootElement.Clone();
            if (r.TryGetProperty("error", out var err))
            {
                failures.Add($"{name}: {err.GetString()}");
                return null;
            }

            output.WriteLine($"{name} browser {r.GetProperty("totalMs").GetInt64()} ms (models {r.GetProperty("inferenceMs").GetDouble():F0} ms)");
            return r;
        }
        finally
        {
            await page.CloseAsync();
        }
    }

    private IEnumerable<string> Compare(string name, JsonElement b, ServeMeasurement n)
    {
        double? D(string p) => b.TryGetProperty(p, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetDouble() : null;
        var speed = D("SpeedKmh");
        var travel = D("FlightAverageSpeedKmh");
        var result = b.GetProperty("Result").GetString();
        var bn = D("BounceFromNetM");
        var bc = D("BounceFromCentreM");
        var contact = b.GetProperty("Serve").GetProperty("ContactSeconds").GetDouble();
        var bounce = bn.HasValue && bc.HasValue && n.BounceFromNetM.HasValue && n.BounceFromCentreM.HasValue
            ? double.Hypot(bn.Value - n.BounceFromNetM.Value, bc.Value - n.BounceFromCentreM.Value)
            : (double?)null;
        output.WriteLine(
            $"  {name}: impact {speed:F1} vs {n.SpeedKmh:F1} km/h | travel {travel:F1} vs {n.FlightAverageSpeedKmh:F1} | " +
            $"{result} vs {n.Result} | bounce ({bn:F2},{bc:F2}) vs ({n.BounceFromNetM:F2},{n.BounceFromCentreM:F2}) d={bounce:F3} m | " +
            $"contact {contact:F3} vs {n.Serve.ContactSeconds:F3} s");

        if (speed is null || n.SpeedKmh is null || Math.Abs(speed.Value - n.SpeedKmh.Value) > MaxSpeedRelative * n.SpeedKmh.Value)
            yield return $"{name}: speed {speed:F1} vs native {n.SpeedKmh:F1} km/h (> {MaxSpeedRelative:P0})";
        if (result != n.Result.ToString())
            yield return $"{name}: call {result} vs native {n.Result}";
        if ((bn.HasValue != n.BounceFromNetM.HasValue) || bounce > MaxBounceMeters)
            yield return $"{name}: bounce {bounce:F3} m apart (> {MaxBounceMeters} m) or missing on one side";
    }
}
