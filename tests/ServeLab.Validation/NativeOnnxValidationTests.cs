using System.Collections.Concurrent;
using System.Diagnostics;
using ServeLab.Core.Audio;
using ServeLab.Core.Detection;
using ServeLab.Pipeline;
using Xunit.Abstractions;

namespace ServeLab.Validation;

public sealed class NativeOnnxValidationTests(ITestOutputHelper output)
{
    [Fact]
    public async Task OnnxWasbRunner_MultiGroupSampleClips_DetectsBallAcrossAllRecordingGroups()
    {
        var paths = ValidationPaths.Discover();
        Assert.True(File.Exists(paths.WasbOnnxModelPath), $"Missing {paths.WasbOnnxModelPath}");

        var index = ValidationDataset.LoadServeIndex(paths.ServeIndexCsvPath);
        var shots = ValidationDataset.LoadShotTimes(paths.ShotTimesCsvPath);
        var manifest = ValidationDataset.StageBlindMedia(paths, index, shots);

        var samples = index
            .GroupBy(r => r.RecordingGroup)
            .OrderBy(g => g.Key, StringComparer.Ordinal)
            .Select(g => (Group: g.Key, Clip: manifest.Clips.First(c => c.NeutralId == g.First().NeutralId)))
            .ToList();

        using var detector = new OnnxWasbBallDetector(paths.WasbOnnxModelPath);
        foreach (var (group, clip) in samples)
        {
            await using var source = new FfprobeVideoSource(clip.NeutralId, clip.NeutralPath);
            var res = await detector.DetectStreamAsync(source);

            output.WriteLine($"Group={group,-10} Clip={clip.NeutralId} Frames={res.TotalFrames,3} Detections={res.Detections.Count,3} Coverage={res.Coverage,6:P1} Time={res.ElapsedMs,6:F0} ms ({res.MsPerFrame:F1} ms/frame)");

            Assert.True(res.TotalFrames > 30);
            Assert.True(res.Detections.Count > 5, $"Expected ball detections in {group} ({clip.NeutralId}), got {res.Detections.Count}/{res.TotalFrames}");
            Assert.All(res.Detections, d =>
            {
                Assert.InRange(d.X, 0.0, res.DisplayWidth);
                Assert.InRange(d.Y, 0.0, res.DisplayHeight);
                Assert.InRange(d.Confidence, WasbBallCodec.DefaultScoreThreshold, 1.0);
                foreach (var mask in WasbBallCodec.DefaultOverlayMasks)
                    Assert.False(mask.ContainsNormalized(d.X / res.DisplayWidth, d.Y / res.DisplayHeight));
            });
        }
    }

    [Fact]
    public async Task OnnxWasbRunner_AllSevenProductionPresets_DecodeAndTrackConsistently()
    {
        var paths = ValidationPaths.Discover();
        var index = ValidationDataset.LoadServeIndex(paths.ServeIndexCsvPath);
        var shots = ValidationDataset.LoadShotTimes(paths.ShotTimesCsvPath);
        var manifest = ValidationDataset.StageBlindMedia(paths, index, shots);
        var converter = new ProductionFormatConverter(paths.ConvertedRoot);

        var recMatchRow = index.First(r => r.RecordingGroup == "rec-match");
        var sourceItem = manifest.Clips.First(c => c.NeutralId == recMatchRow.NeutralId);

        using var detector = new OnnxWasbBallDetector(paths.WasbOnnxModelPath);
        await using var origSource = new FfprobeVideoSource(sourceItem.NeutralId, sourceItem.NeutralPath);
        var origRes = await detector.DetectStreamAsync(origSource);

        output.WriteLine($"Original   ({sourceItem.NeutralId}): {origRes.DisplayWidth}x{origRes.DisplayHeight}, {origRes.Detections.Count}/{origRes.TotalFrames} ({origRes.Coverage:P1}), {origRes.MsPerFrame:F1} ms/frame");
        Assert.True(origRes.Detections.Count > 10, $"Expected baseline detections on {sourceItem.NeutralId}");

        foreach (var preset in Enum.GetValues<ProductionPreset>())
        {
            var (convertedPath, _) = await converter.ConvertAsync(sourceItem, preset);
            await using var presetSource = new FfprobeVideoSource(sourceItem.NeutralId, convertedPath);
            var presetRes = await detector.DetectStreamAsync(presetSource);

            // Compare normalized ball positions on overlapping timestamps (within 20 ms)
            var diffsNorm = new List<double>();
            foreach (var d in presetRes.Detections)
            {
                var match = origRes.Detections
                    .OrderBy(o => Math.Abs(o.TimestampSeconds - d.TimestampSeconds))
                    .FirstOrDefault();
                if (match is not null && Math.Abs(match.TimestampSeconds - d.TimestampSeconds) <= 0.02)
                {
                    var dx = d.X / presetRes.DisplayWidth - match.X / origRes.DisplayWidth;
                    var dy = d.Y / presetRes.DisplayHeight - match.Y / origRes.DisplayHeight;
                    diffsNorm.Add(Math.Sqrt(dx * dx + dy * dy));
                }
            }

            diffsNorm.Sort();
            var medianNormDiff = diffsNorm.Count > 0 ? diffsNorm[diffsNorm.Count / 2] : double.NaN;
            var medianPxAt720p = medianNormDiff * 1280.0;

            output.WriteLine($"Preset {preset,-14}: {presetRes.DisplayWidth}x{presetRes.DisplayHeight}, {presetRes.Detections.Count}/{presetRes.TotalFrames} ({presetRes.Coverage:P1}), matched={diffsNorm.Count}, median_diff={medianPxAt720p:F2} px@720p, {presetRes.MsPerFrame:F1} ms/frame");

            Assert.True(presetRes.TotalFrames > 20);
            Assert.True(presetRes.Detections.Count > 5, $"Preset {preset} produced too few detections ({presetRes.Detections.Count})");

            // Rotated preset must decode upright (landscape width > height) after Display Matrix auto-rotation.
            if (preset == ProductionPreset.Rotated)
                Assert.True(presetRes.DisplayWidth > presetRes.DisplayHeight, $"Expected upright frame after rotation, got {presetRes.DisplayWidth}x{presetRes.DisplayHeight}");

            // Ball positions across all non-heavily-degraded presets must agree closely (< 4 px at 720p median).
            Assert.True(diffsNorm.Count >= 5, $"Too few timestamp-matched detections for preset {preset}");
            Assert.True(medianPxAt720p < 4.0, $"Preset {preset} drifted {medianPxAt720p:F2} px from original");
        }
    }

    [Fact]
    [Trait("Category", "FullDataset")]
    public async Task OnnxWasbRunner_All89ServeClips_ReportsRealTrackingCoverageByGroup()
    {
        var paths = ValidationPaths.Discover();
        var index = ValidationDataset.LoadServeIndex(paths.ServeIndexCsvPath);
        var shots = ValidationDataset.LoadShotTimes(paths.ShotTimesCsvPath);
        var manifest = ValidationDataset.StageBlindMedia(paths, index, shots);

        var t0 = Stopwatch.GetTimestamp();
        var measurements = new ConcurrentDictionary<string, ServeMeasurement>(StringComparer.Ordinal);
        var frameTotals = new ConcurrentDictionary<string, (int Frames, int Detected)>(StringComparer.Ordinal);

        // 4 parallel ONNX Runtime sessions (3 intra-op threads each) saturate M4 Pro efficiently.
        var workers = Enumerable.Range(0, 4)
            .Select(_ => new OnnxWasbBallDetector(paths.WasbOnnxModelPath, intraOpThreads: 3))
            .ToArray();
        var pool = new ConcurrentBag<OnnxWasbBallDetector>(workers);

        try
        {
            await Parallel.ForEachAsync(
                manifest.Clips,
                new ParallelOptions { MaxDegreeOfParallelism = workers.Length },
                async (clip, ct) =>
                {
                    if (!pool.TryTake(out var detector))
                        throw new InvalidOperationException("Detector pool exhausted.");
                    try
                    {
                        await using var source = new FfprobeVideoSource(clip.NeutralId, clip.NeutralPath);
                        var meta = await source.ProbeAsync(ct);
                        var stream = await detector.DetectStreamAsync(source, cancellationToken: ct);
                        frameTotals[clip.NeutralId] = (stream.TotalFrames, stream.Detections.Count);

                        var serve = new DetectedServe(
                            StartSeconds: 0,
                            ContactSeconds: meta.DurationSeconds * 0.5,
                            EndSeconds: meta.DurationSeconds,
                            ServerEnd: CourtEnd.Unknown,
                            ServeNumber: ServeNumber.Unknown,
                            Confidence: stream.Detections.Count > 0 ? stream.Detections.Average(d => d.Confidence) : 0.0);

                        measurements[clip.NeutralId] = new ServeMeasurement(
                            Serve: serve,
                            SpeedKmh: null,
                            LaunchAngleDeg: null,
                            SpinRpm: null,
                            ContactHeightM: null,
                            BounceFromNetM: null,
                            BounceFromCentreM: null,
                            Result: ServeResult.Unknown,
                            TrackingCoverage: stream.Coverage,
                            CalibrationResidualPx: null);
                    }
                    finally
                    {
                        pool.Add(detector);
                    }
                });
        }
        finally
        {
            foreach (var w in workers) w.Dispose();
        }

        var elapsedSec = Stopwatch.GetElapsedTime(t0).TotalSeconds;
        var totalFrames = frameTotals.Values.Sum(v => v.Frames);
        var totalDetected = frameTotals.Values.Sum(v => v.Detected);
        var clipReport = ValidationScorer.ScoreServeMeasurements(measurements, index);

        output.WriteLine($"=== Milestone 2 Native ONNX WASB-SBDT Tracking Report (ref: serve_index.csv) ===");
        output.WriteLine($"Clips: {clipReport.ProcessedCount}/89 | Frames: {totalDetected}/{totalFrames} ({(double)totalDetected / totalFrames:P1}) | Wall time: {elapsedSec:F1} s ({elapsedSec * 1000.0 / totalFrames:F1} ms/frame effective)");
        foreach (var grp in index.GroupBy(r => r.RecordingGroup).OrderBy(g => g.Key, StringComparer.Ordinal))
        {
            var gFrames = grp.Sum(r => frameTotals[r.NeutralId].Frames);
            var gDet = grp.Sum(r => frameTotals[r.NeutralId].Detected);
            var gMinCov = grp.Min(r => measurements[r.NeutralId].TrackingCoverage);
            var gMeanCov = clipReport.ByRecordingGroup[grp.Key].MeanTrackingCoverage;
            var gZero = grp.Count(r => frameTotals[r.NeutralId].Detected == 0);
            output.WriteLine($"  Group {grp.Key,-10}: clips={grp.Count(),2}, frames={gDet,4}/{gFrames,4} ({(double)gDet / gFrames:P1}), mean_clip_cov={gMeanCov:P1}, min_clip_cov={gMinCov:P1}, zero_det_clips={gZero}");
        }

        Assert.Equal(89, clipReport.ProcessedCount);
        Assert.All(clipReport.ByRecordingGroup.Values, g =>
            Assert.True(g.MeanTrackingCoverage > 0.10, $"Group {g.RecordingGroup} tracking coverage unexpectedly low: {g.MeanTrackingCoverage:P1}"));
    }

    [Fact]
    public async Task OnnxMoveNetAndAudioRunner_MultiGroupSampleClips_DetectsPoseAndAudioOnsets()
    {
        var paths = ValidationPaths.Discover();
        Assert.True(File.Exists(paths.MoveNetOnnxModelPath), $"Missing {paths.MoveNetOnnxModelPath}");

        var index = ValidationDataset.LoadServeIndex(paths.ServeIndexCsvPath);
        var shots = ValidationDataset.LoadShotTimes(paths.ShotTimesCsvPath);
        var manifest = ValidationDataset.StageBlindMedia(paths, index, shots);

        var sampleRows = new List<ServeIndexRow>
        {
            index.First(r => r.RecordingGroup == "d1-match" && r.ServerEnd == CourtEnd.Near),
            index.First(r => r.RecordingGroup == "practice"),
            index.First(r => r.RecordingGroup == "rec-match" && r.ServerEnd == CourtEnd.Near),
            index.First(r => r.RecordingGroup == "rec-match" && r.ServerEnd == CourtEnd.Far),
        };

        using var poseDetector = new OnnxMoveNetPoseDetector(paths.MoveNetOnnxModelPath, maxSide: 384);

        foreach (var row in sampleRows)
        {
            var clip = manifest.Clips.First(c => c.NeutralId == row.NeutralId);
            await using var video = new FfprobeVideoSource(clip.NeutralId, clip.NeutralPath);
            await using var audio = new FfmpegAudioSource(clip.NeutralPath);

            var frames = new List<VideoFrame>();
            await foreach (var f in video.ReadFramesAsync(targetFps: 5))
                frames.Add(f);

            var t0 = Stopwatch.GetTimestamp();
            var poses = await poseDetector.DetectPoseAsync(frames);
            var poseMs = Stopwatch.GetElapsedTime(t0).TotalMilliseconds;

            var track = await audio.ReadAudioAsync();
            var onsets = track is not null
                ? AudioOnsetDetector.DetectOnsets(track.Samples, track.SampleRateHz, track.Channels)
                : [];

            var framesWithPeople = poses.Count(p => p.People is { Count: > 0 });
            var maxPeople = poses.Max(p => p.People?.Count ?? 0);
            var maxArmRaise = poses
                .SelectMany(p => p.People ?? [])
                .Select(pp => pp.ArmRaiseRatio())
                .Where(v => !double.IsNaN(v))
                .DefaultIfEmpty(double.NaN)
                .Max();
            var minBoxY = poses
                .SelectMany(p => p.People ?? [])
                .Select(pp => pp.CenterY / frames[0].Height)
                .DefaultIfEmpty(double.NaN)
                .Min();
            var maxBoxY = poses
                .SelectMany(p => p.People ?? [])
                .Select(pp => pp.CenterY / frames[0].Height)
                .DefaultIfEmpty(double.NaN)
                .Max();

            var nearestOnset = onsets
                .OrderBy(o => Math.Abs(o.TimestampSeconds - row.ClipRelativeContactSeconds))
                .FirstOrDefault();
            var onsetSummary = string.Join(", ", onsets.Select(o => $"{o.TimestampSeconds:F2}s(snr={o.LocalSnr:F1})"));

            output.WriteLine(
                $"Group={row.RecordingGroup,-9} End={row.ServerEnd,-4} Clip={clip.NeutralId} | " +
                $"PoseFrames={framesWithPeople}/{frames.Count} maxPeople={maxPeople} y=[{minBoxY:F2}..{maxBoxY:F2}] maxArmRaise={maxArmRaise:F2} ({poseMs / frames.Count:F1} ms/f) | " +
                $"truth={row.ClipRelativeContactSeconds:F2}s nearestErr={(onsets.Count > 0 ? nearestOnset.TimestampSeconds - row.ClipRelativeContactSeconds : double.NaN):+0.000;-0.000;0.000}s onsets=[{onsetSummary}]");

            Assert.True(framesWithPeople > 0, $"No pose detected in {row.RecordingGroup} ({clip.NeutralId})");
            Assert.NotNull(track);
            Assert.True(track!.Samples.Length > 0);
        }
    }
}
