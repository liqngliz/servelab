using System.Globalization;
using System.Text.Json;
using ServeLab.Pipeline;
using Xunit.Abstractions;

namespace ServeLab.Validation;

[Collection(FullDatasetCollection.Name)]
public sealed class CalTennisFrameRateValidationTests(ITestOutputHelper output)
{
    [Fact]
    [Trait("Category", "FullDataset")]
    public async Task CalTennis_NativeAnd30Fps_ReportPairedServeMeasurements()
    {
        var paths = ValidationPaths.Discover();
        // CalTennis (CC BY-NC 4.0, internal validation only) lives beside serve-benchmark, never inside it.
        var cohort = Path.Combine(Directory.GetParent(paths.BenchmarkRoot)!.FullName, "caltennis");
        var manifest = Path.Combine(cohort, "sessions.json");
        if (!File.Exists(manifest))
        {
            output.WriteLine("The optional CalTennis validation cohort is not installed.");
            return;
        }


        var sessions = JsonSerializer.Deserialize<Session[]>(await File.ReadAllTextAsync(manifest),
            new JsonSerializerOptions(JsonSerializerDefaults.Web));
        Assert.NotNull(sessions);
        Assert.NotEmpty(sessions);

        using var ballDetector = new OnnxWasbBallDetector(paths.WasbOnnxModelPath, intraOpThreads: 4);
        using var poseDetector = new OnnxMoveNetPoseDetector(paths.MoveNetOnnxModelPath, intraOpThreads: 4);
        var ballHash = await DetectorOutputCache.HashFileAsync(paths.WasbOnnxModelPath);
        var poseHash = await DetectorOutputCache.HashFileAsync(paths.MoveNetOnnxModelPath);

        foreach (var session in sessions)
        {
            var truth = session.NearEndContactsSeconds.Select((contact, i) => new ShotTimeRow(
                session.Id, "Serve", contact, contact, null, null, $"{i + 1}", "",
                ServeResult.Unknown, "", "", CourtEnd.Near, ServeNumber.Unknown)).ToArray();
            var matched = new Dictionary<string, ServeMeasurement>[2];
            output.WriteLine($"{session.Id} | visually marked near-end serves={truth.Length}");
            var media = new[] { session.NativeVideo, session.DownsampledVideo };
            for (var i = 0; i < media.Length; i++)
            {
                var file = Path.Combine(cohort, media[i]);
                Assert.True(File.Exists(file), $"Missing CalTennis video {file}");
                await using var video = new FfprobeVideoSource($"{session.Id}-{i}", file);
                await using var audio = new FfmpegAudioSource(file);
                var cache = new DetectorOutputCache(paths.DetectorCacheRoot, await DetectorOutputCache.HashFileAsync(file));
                var ball = new CachedValidationBallDetector(cache, ballDetector, ballHash);
                var pose = new CachedValidationPoseDetector(cache, poseDetector, poseHash);
                var pipeline = new ServeAnalysisPipeline(new ServeDetector(pose, ball), new CachedValidationCourtDetector(cache), ball, pose);
                var result = await pipeline.AnalyzeVideoAsync(video, audio);
                var detections = new Dictionary<string, IReadOnlyList<DetectedServe>>
                {
                    [session.Id] = result.DetectedServes.Where(s => s.ServerEnd == CourtEnd.Near).ToArray()
                };
                var report = ValidationScorer.ScoreVideoDetections(detections, truth);
                // Measurements carry the tracker's refined contact, so pair them to truth by nearest contact time.
                matched[i] = truth
                    .Select(shot => (Shot: shot, Measurement: result.Measurements
                        .Where(m => Math.Abs(m.Serve.ContactSeconds - shot.ContactSeconds) <= ValidationTargets.ContactMatchToleranceSeconds)
                        .OrderBy(m => Math.Abs(m.Serve.ContactSeconds - shot.ContactSeconds))
                        .FirstOrDefault()))
                    .Where(x => x.Measurement is not null)
                    .ToDictionary(x => x.Shot.ClipId!, x => x.Measurement!);

                output.WriteLine($"  {result.Metadata.NominalFps:F2} fps | matched={report.TruePositives}/{truth.Length}" +
                    $" | extra near-end detections={report.FalsePositives} | skipped other end={result.SkippedNonNearServeCount}" +
                    $" | measurements={result.Measurements.Count} | matched to truth={matched[i].Count}" +
                    $" | impact fits={matched[i].Values.Count(m => m.SpeedKmh.HasValue)}");
                output.WriteLine($"    Detected near contacts: {string.Join(", ", detections[session.Id].Select(s => s.ContactSeconds.ToString("F3", CultureInfo.InvariantCulture)))}");
            }

            foreach (var shot in truth)
            {
                matched[0].TryGetValue(shot.ClipId!, out var native);
                matched[1].TryGetValue(shot.ClipId!, out var downsampled);
                output.WriteLine($"  {shot.ContactSeconds:F3}s | native impact/travel/end={Speeds(native)}" +
                    $" | 30 fps impact/travel/end={Speeds(downsampled)}");
            }

            PrintPairedMedians("Impact", matched, m => m.SpeedKmh);
            PrintPairedMedians("Travel", matched, m => m.FlightAverageSpeedKmh);
            PrintPairedMedians("Bounce", matched, m => m.IsNetFault ? null : m.FlightEndSpeedKmh);
        }
    }

    private void PrintPairedMedians(string name, Dictionary<string, ServeMeasurement>[] matched,
        Func<ServeMeasurement, double?> select)
    {
        var pairs = matched[0].Where(p => matched[1].ContainsKey(p.Key))
            .Select(p => (Native: select(p.Value), Lower: select(matched[1][p.Key])))
            .Where(p => p.Native.HasValue && p.Lower.HasValue).ToArray();
        if (pairs.Length == 0)
        {
            output.WriteLine($"  {name} median | paired fits=0");
            return;
        }

        static double Median(IEnumerable<double> values)
        {
            var sorted = values.Order().ToArray();
            return (sorted[(sorted.Length - 1) / 2] + sorted[sorted.Length / 2]) / 2;
        }

        var native = Median(pairs.Select(p => p.Native!.Value));
        var lower = Median(pairs.Select(p => p.Lower!.Value));
        output.WriteLine($"  {name} median | paired fits={pairs.Length}" +
            $" | native={native:F1} | 30 fps={lower:F1} | delta={lower - native:+0.0;-0.0;0.0} km/h" +
            $" | per-serve |30-60|/60 median={Median(pairs.Select(p => Math.Abs(p.Lower!.Value - p.Native!.Value) / p.Native!.Value * 100)):F1}%" +
            $" | >15%={pairs.Count(p => Math.Abs(p.Lower!.Value - p.Native!.Value) / p.Native!.Value > 0.15)}");
    }

    private static string Speeds(ServeMeasurement? measurement)
    {
        if (measurement is null)
            return "no matched measurement";

        static string Format(double? value) => value?.ToString("F1", CultureInfo.InvariantCulture) ?? "n/a";
        return $"{Format(measurement.SpeedKmh)}/{Format(measurement.FlightAverageSpeedKmh)}/{Format(measurement.FlightEndSpeedKmh)} km/h" +
            (measurement.IsNetFault ? " (net end)" : "");
    }

    private sealed record Session(string Id, string NativeVideo, string DownsampledVideo, double[] NearEndContactsSeconds);
}
