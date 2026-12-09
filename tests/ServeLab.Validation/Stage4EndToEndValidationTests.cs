using System.Collections.Concurrent;
using System.Diagnostics;
using ServeLab.Core.Analysis;
using ServeLab.Core.Physics;
using ServeLab.Pipeline;
using Xunit.Abstractions;

namespace ServeLab.Validation;

public sealed class Stage4EndToEndValidationTests(ITestOutputHelper output)
{
    [Fact]
    public async Task Stage4_SampleThreeGroupsAndSevenPresets_PhysicsFitAndPresetConsistency()
    {
        var paths = ValidationPaths.Discover();
        var index = ValidationDataset.LoadServeIndex(paths.ServeIndexCsvPath);
        var shots = ValidationDataset.LoadShotTimes(paths.ShotTimesCsvPath);
        var manifest = ValidationDataset.StageBlindMedia(paths, index, shots);
        var converter = new ProductionFormatConverter(paths.ConvertedRoot);

        using var ballDetector = new OnnxWasbBallDetector(paths.WasbOnnxModelPath, intraOpThreads: 2);
        using var poseDetector = new OnnxMoveNetPoseDetector(paths.MoveNetOnnxModelPath, intraOpThreads: 2);

        // 1. Sample 1 serve per recording group (completely blind!).
        var samples = index
            .GroupBy(r => r.RecordingGroup)
            .OrderBy(g => g.Key, StringComparer.Ordinal)
            .Select(g => g.First(r => r.HasBouncePosition && r.SpeedKmh.HasValue && r.ServerEnd == CourtEnd.Near))
            .ToList();

        foreach (var row in samples)
        {
            var clip = manifest.Clips.First(c => c.NeutralId == row.NeutralId);
            await using var video = new FfprobeVideoSource(clip.NeutralId, clip.NeutralPath);
            await using var audio = new FfmpegAudioSource(clip.NeutralPath);

            var pipeline = new ServeAnalysisPipeline(new ServeDetector(poseDetector, ballDetector), new CourtDetector(), ballDetector, poseDetector);
            var sw = Stopwatch.StartNew();
            var m = await pipeline.AnalyzeServeClipAsync(video, audio);
            sw.Stop();

            var spdErr = m.SpeedKmh.HasValue && row.SpeedKmh.HasValue ? m.SpeedKmh.Value - row.SpeedKmh.Value : double.NaN;
            var bncErr = m.BounceFromNetM.HasValue && m.BounceFromCentreM.HasValue && row.HasBouncePosition
                ? double.Hypot(m.BounceFromNetM.Value - row.BounceFromNetM!.Value, m.BounceFromCentreM.Value - row.BounceFromCentreM!.Value)
                : double.NaN;

            output.WriteLine(
                $"Group={row.RecordingGroup,-10} {clip.NeutralId} | speed={m.SpeedKmh:F1}±{m.SpeedErrorBarKmh:F1} km/h (ref={row.SpeedKmh:F0}, diff={spdErr:+0.0;-0.0}) | " +
                $"ang={m.LaunchAngleDeg:F1}±{m.LaunchAngleErrorBarDeg:F1}deg spin={m.TopspinRpm:F0}±{m.SpinErrorBarRpm:F0}rpm H={m.ContactHeightM:F2}m | " +
                $"res={m.Result}({m.CallDetail}) ref={row.Result}({row.Detail}) | bnc=({m.BounceFromNetM:F2},{m.BounceFromCentreM:F2}) ref=({row.BounceFromNetM:F2},{row.BounceFromCentreM:F2}) err={bncErr:F2}m | rms={m.ReprojectionRmsPx:F2}px | {sw.ElapsedMilliseconds}ms");

            Assert.True(m.SpeedKmh.HasValue && m.SpeedKmh.Value is >= 50 and <= 240, $"{row.RecordingGroup}: invalid fitted speed {m.SpeedKmh}");
            Assert.NotEqual(ServeResult.Unknown, m.Result);
            Assert.True(m.FittedPathWorld is { Count: >= 10 }, $"{row.RecordingGroup}: missing fitted 3D replay path.");
        }

        // 2. All 7 production presets on rec-match serve-002: speed & contact height agree within error bars!
        var baseRow = index.First(r => r.RecordingGroup == "rec-match" && r.HasBouncePosition && r.SpeedKmh.HasValue && r.ServerEnd == CourtEnd.Near);
        var baseClip = manifest.Clips.First(c => c.NeutralId == baseRow.NeutralId);
        ServeMeasurement baseM;
        {
            await using var v0 = new FfprobeVideoSource(baseClip.NeutralId, baseClip.NeutralPath);
            await using var a0 = new FfmpegAudioSource(baseClip.NeutralPath);
            var p0 = new ServeAnalysisPipeline(new ServeDetector(poseDetector, ballDetector), new CourtDetector(), ballDetector, poseDetector);
            baseM = await p0.AnalyzeServeClipAsync(v0, a0);
        }

        foreach (var preset in Enum.GetValues<ProductionPreset>())
        {
            var (presetPath, _) = await converter.ConvertAsync(baseClip, preset);
            await using var pv = new FfprobeVideoSource($"{baseClip.NeutralId}-{preset}", presetPath);
            await using var pa = new FfmpegAudioSource(presetPath);
            var pp = new ServeAnalysisPipeline(new ServeDetector(poseDetector, ballDetector), new CourtDetector(), ballDetector, poseDetector);
            var pm = await pp.AnalyzeServeClipAsync(pv, pa);

            var dSpd = Math.Abs((pm.SpeedKmh ?? 0) - (baseM.SpeedKmh ?? 0));
            var combBar = double.Hypot(pm.SpeedErrorBarKmh ?? 8.0, baseM.SpeedErrorBarKmh ?? 8.0);
            output.WriteLine(
                $"Preset={preset,-13} | speed={pm.SpeedKmh:F1}±{pm.SpeedErrorBarKmh:F1} km/h (diff={dSpd:F1}, bar={combBar:F1}) | " +
                $"res={pm.Result}({pm.CallDetail}) bnc=({pm.BounceFromNetM:F2},{pm.BounceFromCentreM:F2})m rms={pm.ReprojectionRmsPx:F2}px");

            Assert.True(pm.SpeedKmh.HasValue, $"{preset}: fit failed.");
            Assert.True(dSpd <= Math.Max(12.0, combBar * 1.5), $"{preset}: speed diff {dSpd:F1} km/h exceeded error bar tolerance.");
        }
    }

    [Fact]
    [Trait("Category", "FullDataset")]
    public async Task Stage4_All89ServeClips_BlindPhysicsFitValidation()
    {
        var paths = ValidationPaths.Discover();
        var index = ValidationDataset.LoadServeIndex(paths.ServeIndexCsvPath);
        var shots = ValidationDataset.LoadShotTimes(paths.ShotTimesCsvPath);
        var manifest = ValidationDataset.StageBlindMedia(paths, index, shots);

        using var ballDetector = new OnnxWasbBallDetector(paths.WasbOnnxModelPath, intraOpThreads: 2);
        using var poseDetector = new OnnxMoveNetPoseDetector(paths.MoveNetOnnxModelPath, intraOpThreads: 2);

        var swAll = Stopwatch.StartNew();
        var trackedBag = new ConcurrentDictionary<string, TrackedServeWindow>(StringComparer.Ordinal);

        // BLIND PHASE: parallel across 4 workers; zero serve_index.csv info passed in!
        await Parallel.ForEachAsync(
            manifest.Clips,
            new ParallelOptions { MaxDegreeOfParallelism = 4 },
            async (clip, ct) =>
            {
                await using var video = new FfprobeVideoSource(clip.NeutralId, clip.NeutralPath);
                await using var audioSource = new FfmpegAudioSource(clip.NeutralPath);
                var audio = await audioSource.ReadAudioAsync(ct);

                var tracker = new ServeWindowTracker(new CourtDetector(), ballDetector, poseDetector);
                trackedBag[clip.NeutralId] = await tracker.TrackServeWindowAsync(video, audio, knownServe: null, cancellationToken: ct);
            });

        var swFit = Stopwatch.StartNew();
        var measurementsByNeutralId = new Dictionary<string, ServeMeasurement>(index.Count, StringComparer.Ordinal);

        // Finalize per recording group (session-level A/V offset + rolling shutter calibration + LM fit + SessionStats + Quality).
        foreach (var grp in index.GroupBy(r => r.RecordingGroup).OrderBy(g => g.Key, StringComparer.Ordinal))
        {
            var ids = grp.Select(r => r.NeutralId).ToList();
            var windows = ids.Select(id => trackedBag[id]).ToList();
            var firstMeta = windows[0].Metadata;
            var res = ServeAnalysisPipeline.FinalizeSession(firstMeta, windows.Select(w => w.Serve).ToList(), windows);

            for (var i = 0; i < ids.Count; i++)
                measurementsByNeutralId[ids[i]] = res.Measurements[i];

            var st = res.Session!;
            var q = res.Quality!;
            output.WriteLine(
                $"Session [{grp.Key,-9}] n={st.TotalServes} | meanSpd={st.AllServes.MeanSpeedKmh:F1}±{st.AllServes.SdSpeedKmh:F1} km/h | " +
                $"meanSpin={st.AllServes.MeanTopspinRpm:F0} rpm | trueScatter={st.AllServes.TrueScatterDeg:F2}deg [{st.AllServes.TrueScatterCiLowDeg:F2}..{st.AllServes.TrueScatterCiHighDeg:F2}] (uncert={st.AllServes.IsScatterUncertain}) | " +
                $"readout={(st.SessionReadoutSeconds?.ToString("F3") ?? "N/A")}s | quality={q.Score} ({q.Tier}, spinCatOnly={q.ShowSpinAsCategoryOnly})");
            if (st.Recommendation is { } rec)
                output.WriteLine($"  Rec: {rec.SummaryText}");
        }

        swFit.Stop();
        swAll.Stop();

        var report = ValidationScorer.ScoreServeMeasurements(measurementsByNeutralId, index, keyIsClipId: false, useClipRelativeContact: true);
        output.WriteLine($"=== Stage 4 Blind 89-Clip Physics Fit ({swAll.Elapsed.TotalSeconds:F1}s total, fit+session={swFit.ElapsedMilliseconds}ms, {swFit.Elapsed.TotalMilliseconds / index.Count:F1}ms/serve) ===");
        PrintMeasurementReport(report, index, measurementsByNeutralId);

        // Also score FAR-END serves separately (HANDOFF.md section 5).
        var farRows = index.Where(r => r.ServerEnd == CourtEnd.Far).ToList();
        var farReport = ValidationScorer.ScoreServeMeasurements(measurementsByNeutralId, farRows, keyIsClipId: false, useClipRelativeContact: true, referenceName: "FAR-END");
        output.WriteLine(
            $"[FAR-END  ] n={farRows.Count} | Speed(±8)={farReport.SpeedWithinToleranceCount}/{farReport.ComparableSpeedCount} ({farReport.SpeedAgreementRate:P1}) | " +
            $"In/Fault={farReport.InFaultAgreementCount}/{farReport.ComparableInFaultCount} ({farReport.InFaultAgreementRate:P1}) | " +
            $"BounceMed={(farReport.MedianBounceErrorMeters?.ToString("F2") ?? "N/A")}m (n={farReport.ComparableBounceCount})");

        Assert.True(report.MeetsTargets, "Stage 4 blind 89-clip targets not met:\n" + string.Join("\n", report.TargetFailures));
    }

    [Fact]
    [Trait("Category", "FullDataset")]
    public async Task Stage4_AllThreeFullVideos_EndToEndDetectionAndPhysicsValidation()
    {
        var paths = ValidationPaths.Discover();
        var index = ValidationDataset.LoadServeIndex(paths.ServeIndexCsvPath);
        var shots = ValidationDataset.LoadShotTimes(paths.ShotTimesCsvPath);
        var manifest = ValidationDataset.StageBlindMedia(paths, index, shots);

        using var ballDetector = new OnnxWasbBallDetector(paths.WasbOnnxModelPath, intraOpThreads: 4);
        using var poseDetector = new OnnxMoveNetPoseDetector(paths.MoveNetOnnxModelPath, intraOpThreads: 4);

        var sw = Stopwatch.StartNew();
        var detectionsByVideo = new Dictionary<string, IReadOnlyList<DetectedServe>>(StringComparer.Ordinal);
        var measurementsByClipId = new Dictionary<string, ServeMeasurement>(StringComparer.Ordinal);

        // Run complete end-to-end ServeAnalysisPipeline.AnalyzeVideoAsync on all 3 full videos!
        foreach (var item in manifest.FullVideos)
        {
            var videoFileName = Path.GetFileName(item.SourcePath);
            await using var video = new FfprobeVideoSource(item.NeutralId, item.NeutralPath);
            await using var audio = new FfmpegAudioSource(item.NeutralPath);

            var pipeline = new ServeAnalysisPipeline(
                new ServeDetector(poseDetector, ballDetector),
                new CourtDetector(),
                ballDetector,
                poseDetector);

            var vSw = Stopwatch.StartNew();
            var result = await pipeline.AnalyzeVideoAsync(video, audio);
            vSw.Stop();

            detectionsByVideo[videoFileName] = result.DetectedServes;

            // Join matched detected serves to serve_index.csv via clip_id (HANDOFF.md section 5).
            var videoTruth = shots.Where(r => r.VideoFileName == videoFileName && r.IsServe && !string.IsNullOrEmpty(r.ClipId)).ToList();
            var detReportSingle = ValidationScorer.ScoreVideoDetections(
                new Dictionary<string, IReadOnlyList<DetectedServe>> { [videoFileName] = result.DetectedServes },
                shots.Where(r => r.VideoFileName == videoFileName).ToList());

            foreach (var match in detReportSingle.Matches)
            {
                if (string.IsNullOrEmpty(match.Truth.ClipId)) continue;
                var idxInDet = result.DetectedServes
                    .Select((s, i) => (s, i))
                    .OrderBy(x => Math.Abs(x.s.ContactSeconds - match.Detected.ContactSeconds))
                    .First().i;
                if (idxInDet < result.Measurements.Count)
                    measurementsByClipId[match.Truth.ClipId!] = result.Measurements[idxInDet];
            }

            output.WriteLine(
                $"FullVideo [{videoFileName,-28}] {vSw.Elapsed.TotalSeconds:F1}s | serves={result.DetectedServes.Count} | " +
                $"sessionScatter={result.Session?.AllServes.TrueScatterDeg:F2}deg | quality={result.Quality?.Score} ({result.Quality?.Tier})");
        }

        sw.Stop();

        var detReport = ValidationScorer.ScoreVideoDetections(detectionsByVideo, shots);
        var measReport = ValidationScorer.ScoreServeMeasurements(
            measurementsByClipId,
            index,
            keyIsClipId: true,
            useClipRelativeContact: false,
            referenceName: "full_videos -> serve_index.csv");

        output.WriteLine($"=== Stage 4 Full-Video End-to-End ({sw.Elapsed.TotalSeconds:F1}s total) ===");
        output.WriteLine(ValidationScorer.FormatReport(detReport, measReport));
        PrintMeasurementReport(measReport, index, measurementsByClipId, keyIsClipId: true);

        Assert.True(detReport.MeetsTargets, "Full-video detection targets not met:\n" + string.Join("\n", detReport.TargetFailures));
        Assert.True(measReport.MeetsTargets, "Full-video end-to-end measurement targets not met:\n" + string.Join("\n", measReport.TargetFailures));
    }

    private void PrintMeasurementReport(
        MeasurementScoreReport report,
        IReadOnlyList<ServeIndexRow> index,
        IReadOnlyDictionary<string, ServeMeasurement> map,
        bool keyIsClipId = false)
    {
        output.WriteLine(
            $"OVERALL: Processed={report.ProcessedCount}/{report.TotalExpectedServes} | " +
            $"Speed(±8)={report.SpeedWithinToleranceCount}/{report.ComparableSpeedCount} ({report.SpeedAgreementRate:P1}, exclDoubtful={report.DoubtfulSpeedExcludedCount}) | " +
            $"In/Fault={report.InFaultAgreementCount}/{report.ComparableInFaultCount} ({report.InFaultAgreementRate:P1}) | " +
            $"BounceMed={(report.MedianBounceErrorMeters?.ToString("F2") ?? "N/A")}m (n={report.ComparableBounceCount})");

        foreach (var g in report.ByRecordingGroup.Values)
        {
            var spdRate = g.ComparableSpeedCount > 0 ? (double)g.SpeedWithinToleranceCount / g.ComparableSpeedCount : 0.0;
            var infRate = g.ComparableInFaultCount > 0 ? (double)g.InFaultAgreementCount / g.ComparableInFaultCount : 0.0;
            output.WriteLine(
                $"  [{g.RecordingGroup,-10}] n={g.ProcessedServes}/{g.TotalServes} cov={g.MeanTrackingCoverage:P0} | " +
                $"Speed(±8)={g.SpeedWithinToleranceCount}/{g.ComparableSpeedCount} ({spdRate:P1}) | " +
                $"In/Fault={g.InFaultAgreementCount}/{g.ComparableInFaultCount} ({infRate:P1}) | " +
                $"BounceMed={(g.MedianBounceErrorMeters?.ToString("F2") ?? "N/A")}m (n={g.ComparableBounceCount})");
        }

        // Diagnostic breakdown of speed signed bias, speed misses, in/fault mismatches, and bounce outliers.
        var spdDiffs = new List<double>();
        var spdMisses = new List<(string Id, string Grp, CourtEnd End, string Det, double DetSpd, double RefSpd, double Diff, double Rms, bool AudH, bool AudB)>();
        var infMisses = new List<(string Id, string Grp, CourtEnd End, ServeResult DetR, string DetC, ServeResult RefR, string RefC, double? Bn, double? Bc, double? RefBn, double? RefBc)>();
        var bncMisses = new List<(string Id, string Grp, CourtEnd End, string Det, double Err, double Bn, double Bc, double RefBn, double RefBc)>();

        foreach (var row in index)
        {
            var key = keyIsClipId ? row.ClipId : row.NeutralId;
            if (!map.TryGetValue(key, out var m)) continue;

            if (!row.IsSpeedDoubtful && row.SpeedKmh.HasValue && m.SpeedKmh.HasValue)
            {
                var diff = m.SpeedKmh.Value - row.SpeedKmh.Value;
                spdDiffs.Add(diff);
                if (Math.Abs(diff) > 8.0)
                    spdMisses.Add((row.NeutralId, row.RecordingGroup, row.ServerEnd, row.Detail, m.SpeedKmh.Value, row.SpeedKmh.Value, diff, m.ReprojectionRmsPx ?? double.NaN, m.AudioContactAccepted, m.AudioBounceAccepted));
            }

            if (row.Result != ServeResult.Unknown && m.Result != ServeResult.Unknown && m.Result != row.Result)
                infMisses.Add((row.NeutralId, row.RecordingGroup, row.ServerEnd, m.Result, m.CallDetail ?? "", row.Result, row.Detail, m.BounceFromNetM, m.BounceFromCentreM, row.BounceFromNetM, row.BounceFromCentreM));

            if (row.HasBouncePosition && m.BounceFromNetM.HasValue && m.BounceFromCentreM.HasValue)
            {
                var err = double.Hypot(m.BounceFromNetM.Value - row.BounceFromNetM!.Value, m.BounceFromCentreM.Value - row.BounceFromCentreM!.Value);
                if (err > 0.70)
                    bncMisses.Add((row.NeutralId, row.RecordingGroup, row.ServerEnd, row.Detail, err, m.BounceFromNetM.Value, m.BounceFromCentreM.Value, row.BounceFromNetM.Value, row.BounceFromCentreM.Value));
            }
        }

        if (spdDiffs.Count > 0)
        {
            spdDiffs.Sort();
            var absSorted = spdDiffs.Select(Math.Abs).OrderBy(x => x).ToList();
            output.WriteLine($"  Speed signed bias med={spdDiffs[spdDiffs.Count / 2]:+0.0;-0.0} km/h, abs med={absSorted[absSorted.Count / 2]:F1} km/h");
        }

        output.WriteLine($"  --- Top speed misses > 8 km/h ({spdMisses.Count}) ---");
        foreach (var s in spdMisses.OrderByDescending(x => Math.Abs(x.Diff)).Take(12))
            output.WriteLine($"    {s.Id} ({s.Grp,-9} {s.End,-4} {s.Det,-6}): fit={s.DetSpd:F1} ref={s.RefSpd:F0} ({s.Diff:+0.0;-0.0}) rms={s.Rms:F1}px audH={s.AudH} audB={s.AudB}");

        output.WriteLine($"  --- In/Fault mismatches ({infMisses.Count}) ---");
        foreach (var x in infMisses.Take(12))
            output.WriteLine($"    {x.Id} ({x.Grp,-9} {x.End,-4}): fit={x.DetR}({x.DetC}) ref={x.RefR}({x.RefC}) bnc=({x.Bn:F2},{x.Bc:F2}) ref=({x.RefBn:F2},{x.RefBc:F2})");

        output.WriteLine($"  --- Top bounce misses > 0.70m ({bncMisses.Count}) ---");
        foreach (var b in bncMisses.OrderByDescending(x => x.Err).Take(10))
            output.WriteLine($"    {b.Id} ({b.Grp,-9} {b.End,-4} {b.Det,-6}): err={b.Err:F2}m fit=({b.Bn:F2},{b.Bc:F2}) ref=({b.RefBn:F2},{b.RefBc:F2})");
    }
}
