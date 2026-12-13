using System.Globalization;
using ServeLab.Pipeline;
using Xunit.Abstractions;

namespace ServeLab.Validation;

/// <summary>
/// Repeatability under reframing (review of 13 Dec 2026): runs every .mp4 in SERVELAB_FRAMING_DIR through serve
/// detection and the short-upload path (single-clip fit, then the upload's seed builder). Report only: the variants
/// have no reference speed or rpm. Skipped when the variable is not set.
/// </summary>
[Collection(FullDatasetCollection.Name)]
public sealed class FramingRobustnessTests(ITestOutputHelper output)
{
    [Fact]
    [Trait("Category", "FullDataset")]
    public async Task Framing_Variants_ReportDetectionFitAndSeed()
    {
        var dir = Environment.GetEnvironmentVariable("SERVELAB_FRAMING_DIR");
        if (string.IsNullOrWhiteSpace(dir) || !Directory.Exists(dir))
        {
            output.WriteLine("SERVELAB_FRAMING_DIR not set: skipped.");
            return;
        }

        var paths = ValidationPaths.Discover();
        using var ballDetector = new OnnxWasbBallDetector(paths.WasbOnnxModelPath, intraOpThreads: 2);
        using var poseDetector = new OnnxMoveNetPoseDetector(paths.MoveNetOnnxModelPath, intraOpThreads: 2);
        static string F(double? v, string fmt = "F1") => v is { } x ? x.ToString(fmt, CultureInfo.InvariantCulture) : "-";

        foreach (var file in Directory.GetFiles(dir, "*.mp4").Order())
        {
            var name = Path.GetFileNameWithoutExtension(file);
            var detector = new ServeDetector(poseDetector, ballDetector, practiceSet: true);
            await using (var video = new FfprobeVideoSource(name, file, useRealTimestamps: true))
            await using (var audio = new FfmpegAudioSource(file))
            {
                var det = await detector.DetectServesWithDiagnosticsAsync(video, audio);
                var near = det.Serves.Where(s => s.ServerEnd == CourtEnd.Near).Select(s => s.ContactSeconds.ToString("F2", CultureInfo.InvariantCulture));
                output.WriteLine($"{name} | detected near contacts: {(near.Any() ? string.Join(", ", near) : "none")}");
            }

            await using (var video = new FfprobeVideoSource(name, file, useRealTimestamps: true))
            await using (var audio = new FfmpegAudioSource(file))
            {
                var pipeline = new ServeAnalysisPipeline(detector, new CourtDetector(), ballDetector, poseDetector);
                var m = await pipeline.AnalyzeServeClipAsync(video, audio);
                var result = new VideoAnalysisResult(await video.ProbeAsync(), [m.Serve], [m]);
                var seed = ServeSetSeeds.FromResult(result).FirstOrDefault();
                output.WriteLine($"  impact={F(m.SpeedKmh)} travel={F(m.FlightAverageSpeedKmh)} end={F(m.FlightEndSpeedKmh)} km/h" +
                    $" | spin={F(m.SpinRpm, "F0")} (top {F(m.TopspinRpm, "F0")}, side {F(m.SidespinRpm, "F0")}, ±{F(m.SpinErrorBarRpm, "F0")})" +
                    $" | call={m.Result}/{m.CallDetail} | cov={m.TrackingCoverage:P0} | fit {F(m.ReprojectionRmsPx, "F2")} px");
                output.WriteLine($"  not measured: {m.NotMeasuredReason ?? "-"} | spin withheld: {m.SpinNotMeasuredReason ?? "-"}" +
                    $" | seed: {(seed is null ? "none" : $"{F(seed.SpeedKmh)} km/h, spin {F(seed.TotalSpinRpm, "F0")}")}");
                var cam = m.Overlay?.Camera;
                output.WriteLine($"  camera: {(cam is null ? "none" : $"x {F(cam.X, "F2")} y {F(cam.Y, "F2")} z {F(cam.Z, "F2")} m, f {F(cam.FocalLengthPx, "F0")} px")}" +
                    $" | stored {result.Metadata.Width}x{result.Metadata.Height} rot {result.Metadata.RotationDegrees} -> {(result.Metadata.IsPortrait ? "portrait" : "landscape")} {result.Metadata.DisplayWidth}x{result.Metadata.DisplayHeight}");
            }
        }
    }
}
