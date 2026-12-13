using System.Diagnostics;
using ServeLab.Core.Analysis;
using ServeLab.Core.Physics;
using ServeLab.Pipeline;
using Xunit.Abstractions;

namespace ServeLab.Validation;

[Collection(FullDatasetCollection.Name)]
public sealed class Stage4EndToEndValidationTests(ITestOutputHelper output, FullDatasetFixture fixture)
{
    [Fact]
    public async Task Stage4_SampleThreeGroupsAndSevenPresets_PhysicsFitAndPresetConsistency()
    {
        var paths = ValidationPaths.Discover();
        var index = ValidationDataset.LoadServeIndexWithCorrections(paths.ServeIndexCsvPath, paths.CorrectionsCsvPath);
        var shots = ValidationDataset.LoadShotTimesWithCorrections(paths.ShotTimesCsvPath, paths.CorrectionsCsvPath);
        var manifest = ValidationDataset.StageBlindMedia(paths, index, shots);
        var converter = new ProductionFormatConverter(paths.ConvertedRoot);

        using var ballDetector = new OnnxWasbBallDetector(paths.WasbOnnxModelPath, intraOpThreads: 2);
        using var poseDetector = new OnnxMoveNetPoseDetector(paths.MoveNetOnnxModelPath, intraOpThreads: 2);

        // 1. Sample 1 serve per recording group (completely blind!).
        var samples = index.Where(IsNearEndForStage4)
            .GroupBy(r => r.RecordingGroup)
            .OrderBy(g => g.Key, StringComparer.Ordinal)
            .Select(g => g.First(r => r.HasBouncePosition && r.SpeedKmh.HasValue))
            .ToList();

        foreach (var row in samples)
        {
            var clip = manifest.Clips.First(c => c.NeutralId == row.NeutralId);
            await using var video = new FfprobeVideoSource(clip.NeutralId, clip.NeutralPath);
            await using var audio = new FfmpegAudioSource(clip.NeutralPath);

            var pipeline = new ServeAnalysisPipeline(new ServeDetector(poseDetector, ballDetector), new CourtDetector(), ballDetector, poseDetector,
                includeOtherServerEnds: true);
            var sw = Stopwatch.StartNew();
            var m = await pipeline.AnalyzeServeClipAsync(video, audio);
            sw.Stop();

            var blend = ReferenceComparisonSpeed(m);
            var spdErr = blend - row.SpeedKmh;
            var bncErr = m.BounceFromNetM.HasValue && m.BounceFromCentreM.HasValue && row.HasBouncePosition
                ? double.Hypot(m.BounceFromNetM.Value - row.BounceFromNetM!.Value, m.BounceFromCentreM.Value - row.BounceFromCentreM!.Value)
                : double.NaN;

            output.WriteLine(
                $"Group={row.RecordingGroup,-10} {clip.NeutralId} | impact={m.SpeedKmh:F1}±{m.SpeedErrorBarKmh:F1} km/h | travel={m.FlightAverageSpeedKmh:F1} km/h | " +
                $"end={m.FlightEndSpeedKmh:F1} km/h ({(m.IsNetFault ? "net impact" : "first bounce")}) | " +
                $"blend={blend:F1} km/h (ref={row.SpeedKmh:F0}, diff={spdErr:+0.0;-0.0}) | " +
                $"ang={m.LaunchAngleDeg:F1}±{m.LaunchAngleErrorBarDeg:F1}deg spin={m.TopspinRpm:F0}±{m.SpinErrorBarRpm:F0}rpm H={m.ContactHeightM:F2}m | " +
                $"res={m.Result}({m.CallDetail}) ref={row.Result}({row.Detail}) | bnc=({m.BounceFromNetM:F2},{m.BounceFromCentreM:F2}) ref=({row.BounceFromNetM:F2},{row.BounceFromCentreM:F2}) err={bncErr:F2}m | rms={m.ReprojectionRmsPx:F2}px | {sw.ElapsedMilliseconds}ms");

            Assert.True(m.SpeedKmh.HasValue && m.SpeedKmh.Value is >= 50 and <= 240, $"{row.RecordingGroup}: invalid fitted speed {m.SpeedKmh}");
            Assert.NotEqual(ServeResult.Unknown, m.Result);
            Assert.True(m.FittedPathWorld is { Count: >= 10 }, $"{row.RecordingGroup}: missing fitted 3D replay path.");
        }

        // 2. All 7 production presets on rec-match serve-002: speed & contact height agree within error bars!
        var baseRow = index.First(r => r.RecordingGroup == "rec-match" && r.HasBouncePosition && r.SpeedKmh.HasValue && IsNearEndForStage4(r));
        var baseClip = manifest.Clips.First(c => c.NeutralId == baseRow.NeutralId);
        ServeMeasurement baseM;
        {
            await using var v0 = new FfprobeVideoSource(baseClip.NeutralId, baseClip.NeutralPath);
            await using var a0 = new FfmpegAudioSource(baseClip.NeutralPath);
            var p0 = new ServeAnalysisPipeline(new ServeDetector(poseDetector, ballDetector), new CourtDetector(), ballDetector, poseDetector,
                includeOtherServerEnds: true);
            baseM = await p0.AnalyzeServeClipAsync(v0, a0);
        }

        foreach (var preset in Enum.GetValues<ProductionPreset>())
        {
            var (presetPath, _) = await converter.ConvertAsync(baseClip, preset);
            await using var pv = new FfprobeVideoSource($"{baseClip.NeutralId}-{preset}", presetPath);
            await using var pa = new FfmpegAudioSource(presetPath);
            var pp = new ServeAnalysisPipeline(new ServeDetector(poseDetector, ballDetector), new CourtDetector(), ballDetector, poseDetector,
                includeOtherServerEnds: true);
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
    public async Task Stage4_NearEndServeClips_BlindPhysicsFitValidation()
    {
        // Reference court end defines the evaluation cohort and never enters tracking or fitting.
        var index = fixture.Inputs.Index.Where(IsNearEndForStage4).ToArray();
        var sweep = await fixture.GetClipsAsync();

        var swFit = Stopwatch.StartNew();
        var measurementsByNeutralId = new Dictionary<string, ServeMeasurement>(index.Length, StringComparer.Ordinal);

        // Finalize per recording group (session-level A/V offset + rolling shutter calibration + LM fit + SessionStats + Quality).
        foreach (var grp in index.GroupBy(r => r.RecordingGroup).OrderBy(g => g.Key, StringComparer.Ordinal))
        {
            var ids = grp.Select(r => r.NeutralId).ToList();
            var windows = ids.Select(id => sweep.ById[id].Tracked).ToList();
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

        var report = ValidationScorer.ScoreServeMeasurements(measurementsByNeutralId, index,
            referenceName: "serve_index.csv + label-audit/corrections.csv",
            selectSpeed: ReferenceComparisonSpeed);
        output.WriteLine($"=== Stage 4 Blind Near-End Physics Fit ({index.Length} clips, {sweep.Elapsed.TotalSeconds:F1}s shared tracking, fit+session={swFit.ElapsedMilliseconds}ms, {swFit.Elapsed.TotalMilliseconds / index.Length:F1}ms/serve) ===");
        PrintMeasurementReport(report, index, measurementsByNeutralId);
        PrintProductSessionComparison(sweep, index, report);
        PrintFarEndClipReport(sweep, fixture.Inputs.Index);

        Assert.True(report.MeetsReleaseTargets, "Stage 4 blind near-end release targets (10 Dec 2026) not met:\n" + string.Join("\n", report.ReleaseTargetFailures ?? []));
    }

    private void PrintFarEndClipReport(FullDatasetClipResults sweep, IReadOnlyList<ServeIndexRow> index)
    {
        var timer = Stopwatch.StartNew();
        var farEnd = index.Where(row => row.ServerEnd == CourtEnd.Far).ToArray();
        var sessions = farEnd.GroupBy(row => row.RecordingGroup, StringComparer.Ordinal).ToArray();
        var measurements = sessions.SelectMany(session => FitReportSession(sweep, session.ToArray()))
            .ToDictionary(pair => pair.Key, pair => pair.Value, StringComparer.Ordinal);
        var report = ValidationScorer.ScoreServeMeasurements(measurements, farEnd,
            referenceName: "serve_index.csv + label-audit/corrections.csv", selectSpeed: ReferenceComparisonSpeed);

        var groupCounts = string.Join(", ", sessions.Select(session => $"{session.Key}={session.Count()}"));
        output.WriteLine($"=== Stage 4 far-end clips (report only, {groupCounts}, {timer.Elapsed.TotalSeconds:F2}s fit and score) ===");
        PrintSessionScore("Far-end clips", report);
    }

    private void PrintProductSessionComparison(
        FullDatasetClipResults sweep,
        IReadOnlyList<ServeIndexRow> index,
        MeasurementScoreReport recordingReport)
    {
        var timer = Stopwatch.StartNew();
        var sessions = index.GroupBy(row => row.RecordingGroup)
            .SelectMany(group => SplitIntoFiveServeSessions(group.OrderBy(row => row.RowNumber).ToArray()))
            .ToArray();
        var sessionMeasurements = new Dictionary<string, ServeMeasurement>(index.Count, StringComparer.Ordinal);
        foreach (var session in sessions)
        {
            foreach (var (id, measurement) in FitReportSession(sweep, session))
                sessionMeasurements.Add(id, measurement);
        }

        var sessionReport = ValidationScorer.ScoreServeMeasurements(sessionMeasurements, index,
            referenceName: recordingReport.ReferenceName, selectSpeed: ReferenceComparisonSpeed);
        output.WriteLine($"=== Stage 4 product-sized sessions (report only, {timer.Elapsed.TotalSeconds:F2}s) ===");
        foreach (var group in sessions.GroupBy(session => session[0].RecordingGroup))
            output.WriteLine($"  {group.Key} session sizes: {string.Join(", ", group.Select(session => session.Length))}");

        PrintSessionScore("One session per recording", recordingReport);
        PrintSessionScore("Sessions of five", sessionReport);

        var indexByClipId = index.ToDictionary(row => row.ClipId, StringComparer.Ordinal);
        timer.Restart();
        output.WriteLine("  Approved sets finalized independently (near-end members only):");
        foreach (var set in recordingReport.SetChecks ?? [])
        {
            var members = set.ClipIds.Where(indexByClipId.ContainsKey).Select(id => indexByClipId[id])
                .OrderBy(row => row.RowNumber).ToArray();
            var measurements = members.Length > 0 ? FitReportSession(sweep, members) : [];
            var setReport = ValidationScorer.ScoreServeMeasurements(measurements, members,
                referenceName: recordingReport.ReferenceName, selectSpeed: ReferenceComparisonSpeed);
            if (setReport.SetChecks?.FirstOrDefault(result => result.SetId == set.SetId) is { } checkedSet)
                PrintSetSpeedCheck(checkedSet);
        }
        output.WriteLine($"  Approved set fit and score time: {timer.Elapsed.TotalSeconds:F2}s");
    }

    private static IEnumerable<ServeIndexRow[]> SplitIntoFiveServeSessions(ServeIndexRow[] orderedRows)
    {
        for (var offset = 0; offset < orderedRows.Length; offset += 5)
        {
            var remaining = orderedRows.Length - offset;
            // Keep a short tail with the preceding group so the last session has five to nine serves.
            if (remaining < 10)
            {
                yield return orderedRows[offset..];
                yield break;
            }

            yield return orderedRows[offset..(offset + 5)];
        }
    }

    private static Dictionary<string, ServeMeasurement> FitReportSession(
        FullDatasetClipResults sweep, IReadOnlyList<ServeIndexRow> session)
    {
        var windows = session.Select(row => sweep.ById[row.NeutralId].Tracked).ToArray();
        var result = ServeAnalysisPipeline.FinalizeSession(windows[0].Metadata, windows.Select(window => window.Serve).ToArray(), windows);
        return session.Zip(result.Measurements, (row, measurement) => (row.NeutralId, measurement))
            .ToDictionary(pair => pair.NeutralId, pair => pair.measurement, StringComparer.Ordinal);
    }

    private void PrintSessionScore(string name, MeasurementScoreReport report) =>
        output.WriteLine(
            $"  {name}: processed={report.ProcessedCount}/{report.TotalExpectedServes} | " +
            $"speed ±15%={report.SpeedWithin15PctCount}/{report.SpeedEligibleCount} ({report.SpeedWithin15PctRate:P1}), " +
            $">30%={report.SpeedOver30PctCount}, missing={report.SpeedMissingCount}, exclDoubtful={report.DoubtfulSpeedExcludedCount} | " +
            $"speed ±8 km/h={report.SpeedWithinToleranceCount}/{report.ComparableSpeedCount} ({report.SpeedAgreementRate:P1}) | " +
            $"in/fault={report.InFaultAgreementCount}/{report.ComparableInFaultCount} ({report.InFaultAgreementRate:P1}) | " +
            $"bounce median adjusted={report.AdjustedMedianBounceErrorMeters:F3} m, raw={report.MedianBounceErrorMeters:F3} m (n={report.ComparableBounceCount})");

    [Fact]
    [Trait("Category", "FullDataset")]
    public async Task Stage4_AllThreeFullVideos_EndToEndDetectionAndPhysicsValidation()
    {
        var (paths, allIndex, allShots, manifest) = fixture.Inputs;
        var index = allIndex.Where(IsNearEndForStage4).ToArray();
        var nearClipIds = index.Select(row => row.ClipId).ToHashSet(StringComparer.Ordinal);
        var shots = allShots.Where(shot => !shot.IsServe || shot.ClipId is { } id && nearClipIds.Contains(id)).ToArray();
        var ballHash = DetectorOutputCache.HashFileAsync(paths.WasbOnnxModelPath);
        var poseHash = DetectorOutputCache.HashFileAsync(paths.MoveNetOnnxModelPath);
        await Task.WhenAll(ballHash, poseHash);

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

            var sourceHash = await DetectorOutputCache.HashFileAsync(item.NeutralPath);
            var cache = new DetectorOutputCache(paths.DetectorCacheRoot, sourceHash);
            var ball = new CachedValidationBallDetector(cache, ballDetector, await ballHash);
            var pose = new CachedValidationPoseDetector(cache, poseDetector, await poseHash);
            var pipeline = new ServeAnalysisPipeline(new ServeDetector(pose, ball), new CachedValidationCourtDetector(cache), ball, pose);

            var vSw = Stopwatch.StartNew();
            var result = await pipeline.AnalyzeVideoAsync(video, audio);
            vSw.Stop();

            detectionsByVideo[videoFileName] = result.DetectedServes;

            // Join matched near-end serves to serve_index.csv via clip_id (HANDOFF.md section 5).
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
            referenceName: "full_videos -> serve_index.csv (Reference 50/50 travel/bounce blend)",
            selectSpeed: ReferenceComparisonSpeed);

        output.WriteLine($"=== Stage 4 Full-Video End-to-End ({sw.Elapsed.TotalSeconds:F1}s total) ===");
        output.WriteLine(ValidationScorer.FormatReport(detReport, measReport));
        PrintMeasurementReport(measReport, index, measurementsByClipId, keyIsClipId: true);

        Assert.True(detReport.MeetsTargets, "Full-video detection targets not met:\n" + string.Join("\n", detReport.TargetFailures));
        Assert.True(measReport.MeetsReleaseTargets, "Full-video end-to-end release targets (10 Dec 2026) not met:\n" + string.Join("\n", measReport.ReleaseTargetFailures ?? []));
    }

    // Close-call band (owner decision 12 Dec 2026), report only: the release in/fault metric scores the raw call.
    private void PrintCloseCallReport(
        IReadOnlyList<ServeIndexRow> index,
        IReadOnlyDictionary<string, ServeMeasurement> map,
        bool keyIsClipId)
    {
        var rows = index
            .Where(row => row.Result != ServeResult.Unknown)
            .Select(row => (Row: row, M: map.TryGetValue(keyIsClipId ? row.ClipId : row.NeutralId, out var m) ? m : null))
            .Where(x => x.M is { Result: not ServeResult.Unknown })
            .ToList();
        var disputedRows = index
            .Select(row => (Row: row, M: map.TryGetValue(keyIsClipId ? row.ClipId : row.NeutralId, out var m) ? m : null))
            .Where(x => x.M is { CameraDisputed: true })
            .ToList();
        output.WriteLine($"Camera disputed (not measured): {disputedRows.Count} [{string.Join(", ", disputedRows.Select(x => x.Row.ClipId))}]");
        var mapped = index
            .Select(row => (Row: row, M: map.TryGetValue(keyIsClipId ? row.ClipId : row.NeutralId, out var m) ? m : null))
            .Where(x => x.M is not null && x.Row.ServerEnd == CourtEnd.Near)
            .ToList();
        var limited = mapped.Where(x => x.M!.NotMeasuredReason is not null).ToList();
        output.WriteLine($"Fit on a speed limit (not measured): {limited.Count} [{string.Join(", ", limited.Select(x => $"{x.Row.ClipId}: {x.M!.NotMeasuredReason}"))}]");
        var withSpeed = mapped.Where(x => x.M!.SpeedKmh.HasValue).ToList();
        var spinMeasured = withSpeed.Count(x => x.M!.TopspinRpm.HasValue);
        output.WriteLine($"Spin measured: {spinMeasured}/{withSpeed.Count} near-end serves with a speed; withheld: " +
            string.Join(", ", withSpeed.Where(x => x.M!.SpinNotMeasuredReason is not null).GroupBy(x => x.M!.SpinNotMeasuredReason).Select(g => $"{g.Key} = {g.Count()}")));
        var spins = withSpeed.Where(x => x.M!.SpinRpm.HasValue).Select(x => x.M!.SpinRpm!.Value).Order().ToArray();
        if (spins.Length > 0)
            output.WriteLine($"Measured total spin: median {spins[spins.Length / 2]:F0} rpm, range {spins[0]:F0}-{spins[^1]:F0} rpm");
        foreach (var group in rows.GroupBy(x => x.Row.RecordingGroup).OrderBy(g => g.Key).Prepend(rows.GroupBy(_ => "all").Single()))
        {
            var close = group.Where(x => x.M!.IsCloseCall).ToList();
            var open = group.Where(x => !x.M!.IsCloseCall).ToList();
            var openOk = open.Count(x => x.M!.Result == x.Row.Result);
            var caught = close.Where(x => x.M!.Result != x.Row.Result).Select(x => x.Row.NeutralId).ToList();
            output.WriteLine(
                $"   Close calls [{group.Key,-9}] close={close.Count}/{group.Count()} | in/fault on the rest={openOk}/{open.Count} " +
                $"({(open.Count > 0 ? (double)openOk / open.Count : 0):P1}) | wrong calls marked close={caught.Count} [{string.Join(", ", caught)}]");
        }
        var sigmas = rows.Where(x => x.M!.BounceSigmaNetM.HasValue).Select(x => x.M!.BounceSigmaNetM!.Value).Order().ToArray();
        if (sigmas.Length > 0)
            output.WriteLine($"   Bounce sigma along the court: median={sigmas[sigmas.Length / 2]:F2} m, p90={sigmas[(int)(0.9 * (sigmas.Length - 1))]:F2} m, n={sigmas.Length}");
    }

    private void PrintMeasurementReport(
        MeasurementScoreReport report,
        IReadOnlyList<ServeIndexRow> index,
        IReadOnlyDictionary<string, ServeMeasurement> map,
        bool keyIsClipId = false)
    {
        var speedReferences = index.Where(row => row.SpeedKmh.HasValue && !row.IsSpeedDoubtful).ToArray();
        var fittedNetCount = speedReferences.Count(row =>
            map.TryGetValue(keyIsClipId ? row.ClipId : row.NeutralId, out var m) && m.IsNetFault);
        output.WriteLine($"Speed comparison coverage (50/50 travel/end blend, incl net impacts): {report.ComparableSpeedCount}/{report.SpeedEligibleCount} (missing={report.SpeedMissingCount}, fittedNet={fittedNetCount})");
        output.WriteLine(
            $"OVERALL: Processed={report.ProcessedCount}/{report.TotalExpectedServes} | " +
            $"Speed(±15%)={report.SpeedWithin15PctCount}/{report.SpeedEligibleCount} ({report.SpeedWithin15PctRate:P1}, >30%={report.SpeedOver30PctCount}, missing={report.SpeedMissingCount}, exclDoubtful={report.DoubtfulSpeedExcludedCount}) | " +
            $"Speed(±8 goal)={report.SpeedWithinToleranceCount}/{report.ComparableSpeedCount} ({report.SpeedAgreementRate:P1}) | " +
            $"In/Fault={report.InFaultAgreementCount}/{report.ComparableInFaultCount} ({report.InFaultAgreementRate:P1}) | " +
            $"BounceMed adj={(report.AdjustedMedianBounceErrorMeters?.ToString("F2") ?? "N/A")}m (raw={(report.MedianBounceErrorMeters?.ToString("F2") ?? "N/A")}m, n={report.ComparableBounceCount})");

        PrintCloseCallReport(index, map, keyIsClipId);
        PrintNetImpactSpeedComparison(report, index, map, keyIsClipId);
        PrintBounceDepthComparison(report, index, map, keyIsClipId);

        foreach (var g in report.ByRecordingGroup.Values)
        {
            var spd15Rate = g.SpeedEligibleCount > 0 ? (double)g.SpeedWithin15PctCount / g.SpeedEligibleCount : 0.0;
            var spd8Rate = g.ComparableSpeedCount > 0 ? (double)g.SpeedWithinToleranceCount / g.ComparableSpeedCount : 0.0;
            var infRate = g.ComparableInFaultCount > 0 ? (double)g.InFaultAgreementCount / g.ComparableInFaultCount : 0.0;
            output.WriteLine(
                $"  [{g.RecordingGroup,-10}] n={g.ProcessedServes}/{g.TotalServes} cov={g.MeanTrackingCoverage:P0} | " +
                $"Spd(±15%)={g.SpeedWithin15PctCount}/{g.SpeedEligibleCount} ({spd15Rate:P1}, >30%={g.SpeedOver30PctCount}) ±8={g.SpeedWithinToleranceCount}/{g.ComparableSpeedCount} ({spd8Rate:P1}) | " +
                $"In/Fault={g.InFaultAgreementCount}/{g.ComparableInFaultCount} ({infRate:P1}) | " +
                $"BncAdj={(g.AdjustedMedianBounceErrorMeters?.ToString("F2") ?? "N/A")}m (raw={(g.MedianBounceErrorMeters?.ToString("F2") ?? "N/A")}m, n={g.ComparableBounceCount})");
        }

        if (report.SetChecks is { Count: > 0 })
        {
            output.WriteLine("  --- Set Check (5-10 consecutive serves, relaxed 1st/2nd on rec-match) ---");
            foreach (var s in report.SetChecks)
                PrintSetSpeedCheck(s);
        }

        // Diagnostic breakdown of speed signed bias, speed misses, in/fault mismatches, and bounce outliers.
        var spdDiffs = new List<double>();
        var impactDiffs = new List<double>();
        var travelDiffs = new List<double>();
        var bounceDiffs = new List<double>();
        var spdMisses = new List<(string Id, string Grp, CourtEnd End, string Det, double DetSpd, double RefSpd, double Diff, double Rms, bool AudH, bool AudB, double? H, double? Bn, string Call)>();
        var infMisses = new List<(string Id, string Grp, CourtEnd End, ServeResult DetR, string DetC, ServeResult RefR, string RefC, double? Bn, double? Bc, double? RefBn, double? RefBc)>();
        var bncMisses = new List<(string Id, string Grp, CourtEnd End, string Det, double Err, double Bn, double Bc, double RefBn, double RefBc)>();

        foreach (var row in index)
        {
            var key = keyIsClipId ? row.ClipId : row.NeutralId;
            if (!map.TryGetValue(key, out var m)) continue;

            if (!row.IsSpeedDoubtful && row.SpeedKmh is { } reference && ReferenceComparisonSpeed(m) is { } blend)
            {
                var diff = blend - reference;
                spdDiffs.Add(diff);
                if (m.FlightAverageSpeedKmh is { } travel)
                    travelDiffs.Add(travel - reference);
                if (m.FlightEndSpeedKmh is { } endSpd)
                    bounceDiffs.Add(endSpd - reference);
                if (m.SpeedKmh is { } impact)
                    impactDiffs.Add(impact - reference);
                if (Math.Abs(diff) / reference > ValidationTargets.SpeedReleaseToleranceFraction)
                    spdMisses.Add((row.NeutralId, row.RecordingGroup, row.ServerEnd, row.Detail, blend, reference, diff, m.ReprojectionRmsPx ?? double.NaN, m.AudioContactAccepted, m.AudioBounceAccepted, m.ContactHeightM, m.BounceFromNetM, m.CallDetail ?? ""));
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

        PrintSpeedErrors("50/50 travel/end blend", spdDiffs);
        PrintSpeedErrors("Impact speed on the same serves", impactDiffs);
        PrintSpeedErrors("Travel speed on the same serves", travelDiffs);
        PrintSpeedErrors("End-of-flight speed on the same serves", bounceDiffs);
        var endSpeeds = map.Values.Where(m => m.FlightEndSpeedKmh.HasValue).ToArray();
        output.WriteLine($"  End-of-flight speed coverage: {endSpeeds.Count(m => !m.IsNetFault)} first bounces, " +
            $"{endSpeeds.Count(m => m.IsNetFault)} net impacts, {report.TotalExpectedServes - endSpeeds.Length} unavailable");

        output.WriteLine($"  --- Top speed misses > 15% ({spdMisses.Count}) ---");
        foreach (var s in spdMisses.OrderByDescending(x => Math.Abs(x.Diff) / x.RefSpd).Take(20))
            output.WriteLine($"    {s.Id} ({s.Grp,-9} {s.End,-4} {s.Det,-6}): fit={s.DetSpd:F1} ref={s.RefSpd:F0} ({s.Diff:+0.0;-0.0}, {s.Diff / s.RefSpd * 100:+0.0;-0.0}%) rms={s.Rms:F1}px H={s.H:F2} bn={s.Bn:F2} call={s.Call} audH={s.AudH} audB={s.AudB}");

        output.WriteLine($"  --- In/Fault mismatches ({infMisses.Count}) ---");
        foreach (var x in infMisses.Take(20))
            output.WriteLine($"    {x.Id} ({x.Grp,-9} {x.End,-4}): fit={x.DetR}({x.DetC}) ref={x.RefR}({x.RefC}) bnc=({x.Bn:F2},{x.Bc:F2}) ref=({x.RefBn:F2},{x.RefBc:F2})");

        output.WriteLine($"  --- Top bounce misses > 0.70m ({bncMisses.Count}) ---");
        foreach (var b in bncMisses.OrderByDescending(x => x.Err).Take(12))
            output.WriteLine($"    {b.Id} ({b.Grp,-9} {b.End,-4} {b.Det,-6}): err={b.Err:F2}m fit=({b.Bn:F2},{b.Bc:F2}) ref=({b.RefBn:F2},{b.RefBc:F2})");
    }

    private void PrintBounceDepthComparison(
        MeasurementScoreReport current,
        IReadOnlyList<ServeIndexRow> index,
        IReadOnlyDictionary<string, ServeMeasurement> measurements,
        bool keyIsClipId)
    {
        // The release target uses the one-way practice depth correction (owner decision 11 Dec 2026).
        output.WriteLine("  Bounce-depth comparison (release metric = one-way corrected):");
        PrintBounceDepthRow("Overall", current.ComparableBounceCount, current.MedianBounceErrorMeters,
            current.AdjustedMedianBounceErrorMeters, current.InFaultAgreementCount, current.ComparableInFaultCount);
        foreach (var (name, group) in current.ByRecordingGroup)
        {
            PrintBounceDepthRow(name, group.ComparableBounceCount, group.MedianBounceErrorMeters,
                group.AdjustedMedianBounceErrorMeters, group.InFaultAgreementCount, group.ComparableInFaultCount);
        }
    }

    private void PrintBounceDepthRow(string name, int bounces, double? raw, double? oneWay,
        int inFaultAgreed, int inFaultComparable)
    {
        static string Meters(double? value) => value is { } meters ? $"{meters:F3} m" : "N/A";
        var agreement = inFaultComparable > 0 ? $"{(double)inFaultAgreed / inFaultComparable:P1}" : "N/A";
        output.WriteLine(
            $"    {name} | bounces={bounces} | raw={Meters(raw)} | one-way={Meters(oneWay)} | " +
            $"in/fault={inFaultAgreed}/{inFaultComparable} ({agreement})");
    }

    private void PrintNetImpactSpeedComparison(
        MeasurementScoreReport current,
        IReadOnlyList<ServeIndexRow> index,
        IReadOnlyDictionary<string, ServeMeasurement> measurements,
        bool keyIsClipId)
    {
        var netImpacts = new List<(ServeIndexRow Reference, ServeMeasurement Measurement)>();
        var withoutNetImpacts = new List<ServeIndexRow>(index.Count);
        foreach (var row in index)
        {
            var key = keyIsClipId ? row.ClipId : row.NeutralId;
            if (measurements.TryGetValue(key, out var measurement) && measurement.IsNetFault)
                netImpacts.Add((row, measurement));
            else
                withoutNetImpacts.Add(row);
        }

        var countedAsMisses = ValidationScorer.ScoreServeMeasurements(measurements, index,
            keyIsClipId: keyIsClipId, useClipRelativeContact: !keyIsClipId, referenceName: current.ReferenceName,
            selectSpeed: static measurement => measurement.IsNetFault ? null : ReferenceComparisonSpeed(measurement));
        var dropped = ValidationScorer.ScoreServeMeasurements(measurements, withoutNetImpacts,
            keyIsClipId: keyIsClipId, useClipRelativeContact: !keyIsClipId, referenceName: current.ReferenceName,
            selectSpeed: ReferenceComparisonSpeed);

        output.WriteLine("  Net-impact speed comparison (report only, eligible references as denominator):");
        PrintSpeedPolicy("Current comparator", current);
        PrintSpeedPolicy("Fitted net impacts counted as misses", countedAsMisses);
        PrintSpeedPolicy("Fitted net impacts dropped", dropped);
        output.WriteLine("  Fitted net impacts (signed error relative to reference):");
        foreach (var (row, fit) in netImpacts)
        {
            double? error = row.SpeedKmh is > 0 && fit.FlightEndSpeedKmh is { } netSpeed
                ? (netSpeed / row.SpeedKmh.Value - 1) * 100.0 : null;
            var eligibility = row.IsSpeedDoubtful ? "doubtful" : row.SpeedKmh.HasValue ? "eligible" : "no reference";
            output.WriteLine(
                $"    {row.NeutralId} | reference call={row.Result}/{row.Detail} | " +
                $"reference speed={row.SpeedKmh?.ToString("F1") ?? "N/A"} km/h ({eligibility}) | " +
                $"net-impact speed={fit.FlightEndSpeedKmh?.ToString("F1") ?? "N/A"} km/h | " +
                $"signed error={(error is { } percent ? $"{percent:+0.0;-0.0;0.0}%" : "N/A")}");
        }
    }

    private void PrintSpeedPolicy(string name, MeasurementScoreReport report) =>
        output.WriteLine(
            $"    {name} | ±15%={report.SpeedWithin15PctCount}/{report.SpeedEligibleCount} ({report.SpeedWithin15PctRate:P1}) | " +
            $">30%={report.SpeedOver30PctCount} | ±8 km/h={report.SpeedWithinToleranceCount}/{report.SpeedEligibleCount} | " +
            $"comparable={report.ComparableSpeedCount} | missing={report.SpeedMissingCount}");

    private void PrintSetSpeedCheck(SetSpeedCheck set) =>
        output.WriteLine(
            $"    {set.SetId} ({set.RecordingGroup,-9} {set.ServeType,-5} cohort={set.TotalInCohort}/{set.ClipIds.Count} meas={set.MeasuredCount}/{set.EligibleCount}): " +
            $"medFit={(set.MedianMeasuredKmh?.ToString("F1") ?? "N/A")} km/h vs medRef={(set.MedianReferenceKmh?.ToString("F1") ?? "N/A")} km/h " +
            $"diff={(set.DiffKmh?.ToString("+0.0;-0.0") ?? "N/A")} km/h ({(set.DiffPct?.ToString("+0.0;-0.0") ?? "N/A")}%) | " +
            $"median landing offset={(set.LandingOffsetM?.ToString("F2") ?? "N/A")} m " +
            $"(depth {(set.LandingDepthDiffM?.ToString("+0.00;-0.00") ?? "N/A")}, lateral {(set.LandingLateralDiffM?.ToString("+0.00;-0.00") ?? "N/A")}, n={set.LandingPairs})");

    // Audit corrections.csv sets sv020 server_end=far, so ServerEnd == Near is exact.
    private static bool IsNearEndForStage4(ServeIndexRow row) =>
        row.ServerEnd == CourtEnd.Near;

    // 50/50 travel/end-of-flight blend (~0.77x impact) for court bounces; net-impact end speed (~0.80x impact)
    // for net faults so every serve produces a comparable speed (10 Dec 2026 rule: missing speed counts as a miss).
    internal static double? ReferenceComparisonSpeed(ServeMeasurement measurement) =>
        measurement.FlightAverageSpeedKmh is { } travel && measurement.FlightEndSpeedKmh is { } endSpeed
            ? (travel + endSpeed) / 2.0
            : measurement.IsNetFault && measurement.FlightEndSpeedKmh is { } netEnd
                ? netEnd
                : measurement.FlightAverageSpeedKmh ?? measurement.SpeedKmh;

    private void PrintSpeedErrors(string label, List<double> errors)
    {
        if (errors.Count == 0)
            return;

        var signed = errors.Order().ToArray();
        var absolute = errors.Select(Math.Abs).Order().ToArray();
        var within = absolute.Count(error => error <= ValidationTargets.SpeedAgreementToleranceKmh);
        var middle = errors.Count / 2;
        var left = (errors.Count - 1) / 2;
        output.WriteLine($"  {label}: within ±8 km/h={within}/{errors.Count} | " +
            $"median signed error={(signed[left] + signed[middle]) / 2:+0.0;-0.0} km/h | " +
            $"median absolute error={(absolute[left] + absolute[middle]) / 2:F1} km/h");
    }
}
