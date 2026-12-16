using System.Diagnostics;
using ServeLab.Pipeline;
using Xunit.Abstractions;

namespace ServeLab.Validation;

/// <summary>
/// HANDOFF.md section 3: native 59 fps against frame-skipped 30 fps (every second frame, original timestamps, as the
/// phone cap) on the same labelled serves of the practice full video. Speed: the validation comparison speed
/// (Stage4EndToEndValidationTests.ReferenceComparisonSpeed) against serve_shot_times.csv; coverage gaps reported.
/// </summary>
[Collection(FullDatasetCollection.Name)]
public sealed class PracticeFrameRateValidationTests(ITestOutputHelper output)
{
    [Fact]
    [Trait("Category", "FullDataset")]
    public async Task Practice_NativeAndEverySecondFrame_PairedAgainstLabels()
    {
        var paths = ValidationPaths.Discover();
        var native = Path.Combine(paths.FullVideosDir, "practice_full_blurred.mp4");
        var halfDir = Path.Combine(paths.ConvertedRoot, "every-second-frame");
        Directory.CreateDirectory(halfDir);
        var half = Path.Combine(halfDir, "practice_full_blurred.mp4");
        if (!File.Exists(half))
        {
            using var ffmpeg = Process.Start("ffmpeg", ["-v", "error", "-y", "-i", native, "-vf", "select=not(mod(n\\,2))",
                "-fps_mode", "passthrough", "-c:v", "libx264", "-crf", "12", "-preset", "slow", "-c:a", "copy", half])!;
            await ffmpeg.WaitForExitAsync();
            Assert.Equal(0, ffmpeg.ExitCode);
        }

        var labels = File.ReadAllLines(paths.ShotTimesCsvPath).Skip(1).Select(l => l.Split(','))
            .Where(c => c[0] == "practice_full_blurred.mp4" && c[1] == "Serve")
            .Select(c => (Contact: double.Parse(c[3], System.Globalization.CultureInfo.InvariantCulture),
                Kmh: double.Parse(c[8], System.Globalization.CultureInfo.InvariantCulture) * 1.609344))
            .ToArray();

        using var ballDetector = new OnnxWasbBallDetector(paths.WasbOnnxModelPath, intraOpThreads: 4);
        using var poseDetector = new OnnxMoveNetPoseDetector(paths.MoveNetOnnxModelPath, intraOpThreads: 4);
        var ballHash = await DetectorOutputCache.HashFileAsync(paths.WasbOnnxModelPath);
        var poseHash = await DetectorOutputCache.HashFileAsync(paths.MoveNetOnnxModelPath);

        var speeds = new Dictionary<double, double?>[2];
        var files = new[] { native, half };
        for (var i = 0; i < 2; i++)
        {
            await using var video = new FfprobeVideoSource($"practice-{i}", files[i], useRealTimestamps: true);
            await using var audio = new FfmpegAudioSource(files[i]);
            var cache = new DetectorOutputCache(paths.DetectorCacheRoot, await DetectorOutputCache.HashFileAsync(files[i]));
            var ball = new CachedValidationBallDetector(cache, ballDetector, ballHash);
            var pose = new CachedValidationPoseDetector(cache, poseDetector, poseHash);
            var result = await new ServeAnalysisPipeline(new ServeDetector(pose, ball), new CachedValidationCourtDetector(cache), ball, pose)
                .AnalyzeVideoAsync(video, audio);
            speeds[i] = labels.ToDictionary(l => l.Contact, l => result.Measurements
                .Where(m => Math.Abs(m.Serve.ContactSeconds - l.Contact) <= ValidationTargets.ContactMatchToleranceSeconds)
                .OrderBy(m => Math.Abs(m.Serve.ContactSeconds - l.Contact))
                .Select(Stage4EndToEndValidationTests.ReferenceComparisonSpeed).FirstOrDefault());
            var errs = labels.Where(l => speeds[i][l.Contact].HasValue).Select(l => (speeds[i][l.Contact]!.Value - l.Kmh) / l.Kmh).ToList();
            output.WriteLine($"{(i == 0 ? "native" : "30 fps")} ({result.Metadata.NominalFps:F1} fps): measurements {result.Measurements.Count}, " +
                $"speeds {errs.Count}/{labels.Length}, within ±15% {errs.Count(e => Math.Abs(e) <= 0.15)}, >30% {errs.Count(e => Math.Abs(e) > 0.30)}, " +
                $"median abs {Median(errs.Select(Math.Abs)) * 100:F1}%, mean signed {errs.DefaultIfEmpty().Average() * 100:+0.0;-0.0}%");
        }

        var paired = labels.Where(l => speeds[0][l.Contact].HasValue && speeds[1][l.Contact].HasValue)
            .Select(l => speeds[1][l.Contact]!.Value - speeds[0][l.Contact]!.Value).ToList();
        output.WriteLine($"paired {paired.Count}: 30 fps - native median {Median(paired):+0.0;-0.0} km/h, median abs {Median(paired.Select(Math.Abs)):F1} km/h, " +
            $"max abs {paired.Select(Math.Abs).DefaultIfEmpty().Max():F1}");
        output.WriteLine($"coverage gaps: native only {labels.Count(l => speeds[0][l.Contact].HasValue && !speeds[1][l.Contact].HasValue)}, " +
            $"30 fps only {labels.Count(l => !speeds[0][l.Contact].HasValue && speeds[1][l.Contact].HasValue)}, neither {labels.Count(l => !speeds[0][l.Contact].HasValue && !speeds[1][l.Contact].HasValue)}");
    }

    private static double Median(IEnumerable<double> values)
    {
        var s = values.Order().ToArray();
        return s.Length == 0 ? double.NaN : (s[(s.Length - 1) / 2] + s[s.Length / 2]) / 2;
    }
}
