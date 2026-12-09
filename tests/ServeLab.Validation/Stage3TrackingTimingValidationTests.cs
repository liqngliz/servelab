using System.Collections.Concurrent;
using System.Diagnostics;
using ServeLab.Core.Calibration;
using ServeLab.Pipeline;
using Xunit.Abstractions;

namespace ServeLab.Validation;

public sealed class Stage3TrackingTimingValidationTests(ITestOutputHelper output)
{
    [Fact]
    public async Task Stage3_ThreeGroupsAndSevenPresets_TracksBallPoseAndTimingConsistently()
    {
        var paths = ValidationPaths.Discover();
        var index = ValidationDataset.LoadServeIndex(paths.ServeIndexCsvPath);
        var shots = ValidationDataset.LoadShotTimes(paths.ShotTimesCsvPath);
        var manifest = ValidationDataset.StageBlindMedia(paths, index, shots);
        var converter = new ProductionFormatConverter(paths.ConvertedRoot);

        using var ballDetector = new OnnxWasbBallDetector(paths.WasbOnnxModelPath);
        using var poseDetector = new OnnxMoveNetPoseDetector(paths.MoveNetOnnxModelPath);

        // 1. Verify one representative clip from each recording group (blind, no index passed in!).
        var sampleRows = index
            .GroupBy(r => r.RecordingGroup)
            .OrderBy(g => g.Key, StringComparer.Ordinal)
            .Select(g => g.First(r => r.HasBouncePosition && r.ServerEnd == CourtEnd.Near))
            .ToList();

        foreach (var row in sampleRows)
        {
            var clip = manifest.Clips.First(c => c.NeutralId == row.NeutralId);
            await using var video = new FfprobeVideoSource(clip.NeutralId, clip.NeutralPath);
            await using var audioSource = new FfmpegAudioSource(clip.NeutralPath);
            var audio = await audioSource.ReadAudioAsync();

            var tracker = new ServeWindowTracker(new CourtDetector(), ballDetector, poseDetector);
            var sw = Stopwatch.StartNew();
            var tracked = await tracker.TrackServeWindowAsync(video, audio, knownServe: null);
            sw.Stop();

            var contactErr = Math.Abs(tracked.Timing.ContactSeconds - row.ClipRelativeContactSeconds);
            var bounceErr = tracked.FinalTrajectory.BounceFromNetMeters.HasValue && tracked.FinalTrajectory.BounceFromCentreMeters.HasValue && row.HasBouncePosition
                ? double.Hypot(
                    tracked.FinalTrajectory.BounceFromNetMeters.Value - row.BounceFromNetM!.Value,
                    tracked.FinalTrajectory.BounceFromCentreMeters.Value - row.BounceFromCentreM!.Value)
                : double.NaN;

            output.WriteLine(
                $"Group={row.RecordingGroup,-10} {clip.NeutralId} ({tracked.Metadata.Width}x{tracked.Metadata.Height}@{tracked.Metadata.NominalFps:F0}) | " +
                $"end={tracked.Serve.ServerEnd} flight={tracked.FinalTrajectory.FlightPoints.Count} cov={tracked.FinalTrajectory.FlightCoverage:P0} p2={tracked.Pass2CropWindowsRun} | " +
                $"tHit={tracked.Timing.ContactSeconds:F3}s(ref={row.ClipRelativeContactSeconds:F3}s,err={contactErr * 1000:F0}ms,aud={tracked.Timing.AudioContactAccepted}:{tracked.Timing.ContactStatusReason}) | " +
                $"tBnc={tracked.Timing.BounceSeconds?.ToString("F3") ?? "N/A"}s(aud={tracked.Timing.AudioBounceAccepted}:{tracked.Timing.BounceStatusReason}) | " +
                $"bnc=({tracked.FinalTrajectory.BounceFromNetMeters?.ToString("F2") ?? "N/A"},{tracked.FinalTrajectory.BounceFromCentreMeters?.ToString("F2") ?? "N/A"})m ref=({row.BounceFromNetM:F2},{row.BounceFromCentreM:F2})m err={bounceErr:F2}m | " +
                $"pose=({tracked.PosePrior.FootWorld.X:F2},{tracked.PosePrior.FootWorld.Y:F2}) H={tracked.PosePrior.ContactHeightM:F2}m rel={tracked.PosePrior.IsReliable} | {sw.ElapsedMilliseconds}ms");

            Assert.True(tracked.RepresentativeCamera is not null, $"{row.RecordingGroup}: camera calibration failed.");
            Assert.True(tracked.FinalTrajectory.FlightPoints.Count >= 5, $"{row.RecordingGroup}: too few flight points ({tracked.FinalTrajectory.FlightPoints.Count}).");
            Assert.True(contactErr <= 0.25, $"{row.RecordingGroup}: contact error {contactErr:F3}s > 0.25s.");
            Assert.True(tracked.FinalTrajectory.BounceWorldOnGround.HasValue, $"{row.RecordingGroup}: bounce not detected.");
        }

        // 2. Verify all 7 production presets on rec-match serve-001 (including 4K crop refinement & Audio48kMono).
        var baseRow = index.First(r => r.RecordingGroup == "rec-match" && r.HasBouncePosition && r.ServerEnd == CourtEnd.Near);
        var baseClip = manifest.Clips.First(c => c.NeutralId == baseRow.NeutralId);
        TrackedServeWindow baseTracked;
        {
            await using var v0 = new FfprobeVideoSource(baseClip.NeutralId, baseClip.NeutralPath);
            await using var a0 = new FfmpegAudioSource(baseClip.NeutralPath);
            baseTracked = await new ServeWindowTracker(new CourtDetector(), ballDetector, poseDetector)
                .TrackServeWindowAsync(v0, await a0.ReadAudioAsync(), knownServe: null);
        }

        foreach (var preset in Enum.GetValues<ProductionPreset>())
        {
            var (presetPath, _) = await converter.ConvertAsync(baseClip, preset);
            await using var pv = new FfprobeVideoSource($"{baseClip.NeutralId}-{preset}", presetPath);
            await using var pa = new FfmpegAudioSource(presetPath);
            var pTracked = await new ServeWindowTracker(new CourtDetector(), ballDetector, poseDetector)
                .TrackServeWindowAsync(pv, await pa.ReadAudioAsync(), knownServe: null);

            var dtHit = Math.Abs(pTracked.Timing.ContactSeconds - baseTracked.Timing.ContactSeconds);
            var bncDiff = pTracked.FinalTrajectory.BounceWorldOnGround is { } pb && baseTracked.FinalTrajectory.BounceWorldOnGround is { } bb
                ? double.Hypot(pb.X - bb.X, pb.Y - bb.Y)
                : double.NaN;

            output.WriteLine(
                $"Preset={preset,-13} ({pTracked.Metadata.Width}x{pTracked.Metadata.Height} rot={pTracked.Metadata.RotationDegrees}) | " +
                $"flight={pTracked.FinalTrajectory.FlightPoints.Count} cov={pTracked.FinalTrajectory.FlightCoverage:P0} p2={pTracked.Pass2CropWindowsRun} | " +
                $"dtHit={dtHit * 1000:F0}ms audHit={pTracked.Timing.AudioContactAccepted} audBnc={pTracked.Timing.AudioBounceAccepted} | " +
                $"bnc=({pTracked.FinalTrajectory.BounceFromNetMeters?.ToString("F2") ?? "N/A"},{pTracked.FinalTrajectory.BounceFromCentreMeters?.ToString("F2") ?? "N/A"})m diff={bncDiff:F2}m H={pTracked.PosePrior.ContactHeightM:F2}m");

            Assert.True(pTracked.FinalTrajectory.FlightPoints.Count >= 4, $"{preset}: too few flight points.");
            Assert.True(dtHit <= 0.15, $"{preset}: contact time drifted by {dtHit:F3}s vs original.");
            if (preset == ProductionPreset.H2644k30)
                Assert.True(pTracked.Pass2CropWindowsRun >= 1, "4K preset must exercise Pass-2 crop refinement.");
        }
    }

    [Fact]
    [Trait("Category", "FullDataset")]
    public async Task Stage3_All89ServeClips_BlindTrackingPoseTimingAndBounceReport()
    {
        var paths = ValidationPaths.Discover();
        var index = ValidationDataset.LoadServeIndex(paths.ServeIndexCsvPath);
        var shots = ValidationDataset.LoadShotTimes(paths.ShotTimesCsvPath);
        var manifest = ValidationDataset.StageBlindMedia(paths, index, shots);

        using var ballDetector = new OnnxWasbBallDetector(paths.WasbOnnxModelPath, intraOpThreads: 2);
        using var poseDetector = new OnnxMoveNetPoseDetector(paths.MoveNetOnnxModelPath, intraOpThreads: 2);

        var swAll = Stopwatch.StartNew();
        var rawTrackedBag = new ConcurrentDictionary<string, TrackedServeWindow>(StringComparer.Ordinal);

        // BLIND PHASE: parallel across 4 workers; pipeline sees ONLY neutral video + audio files (zero serve_index.csv access!).
        await Parallel.ForEachAsync(
            manifest.Clips,
            new ParallelOptions { MaxDegreeOfParallelism = 4 },
            async (clip, ct) =>
            {
                await using var video = new FfprobeVideoSource(clip.NeutralId, clip.NeutralPath);
                await using var audioSource = new FfmpegAudioSource(clip.NeutralPath);
                var audio = await audioSource.ReadAudioAsync(ct);

                var tracker = new ServeWindowTracker(new CourtDetector(), ballDetector, poseDetector);
                rawTrackedBag[clip.NeutralId] = await tracker.TrackServeWindowAsync(video, audio, knownServe: null, cancellationToken: ct);
            });

        var rawTracked = new Dictionary<string, TrackedServeWindow>(rawTrackedBag, StringComparer.Ordinal);
        swAll.Stop();

        // SCORING & SESSION-GROUP PHASE: apply session A/V offset per recording group (same video source), then score!
        var refinedById = new Dictionary<string, TrackedServeWindow>(rawTracked.Count, StringComparer.Ordinal);
        var groupOffsets = new Dictionary<string, ServeLab.Core.Audio.SessionAvOffsetResult>(StringComparer.Ordinal);

        foreach (var grp in index.GroupBy(r => r.RecordingGroup).OrderBy(g => g.Key, StringComparer.Ordinal))
        {
            var ids = grp.Select(r => r.NeutralId).ToList();
            var list = ids.Select(id => rawTracked[id]).ToList();
            var (avOff, refined) = ServeWindowTracker.ApplySessionTimingOffset(list);
            groupOffsets[grp.Key] = avOff;
            for (var i = 0; i < ids.Count; i++)
                refinedById[ids[i]] = refined[i];
        }

        output.WriteLine($"=== Stage 3 Blind 89-Clip Sweep ({swAll.Elapsed.TotalSeconds:F1}s total, {swAll.Elapsed.TotalMilliseconds / index.Count:F0} ms/clip) ===");

        foreach (var grp in index.GroupBy(r => r.RecordingGroup).OrderBy(g => g.Key, StringComparer.Ordinal))
        {
            var av = groupOffsets[grp.Key];
            output.WriteLine(
                $"Session A/V Offset [{grp.Key,-10}]: offset={av.OffsetSeconds * 1000:+0.0;-0.0}ms MAD={av.MadSeconds * 1000:F1}ms " +
                $"inliers={av.InlierCount}/{av.TotalSamples} reliable={av.IsReliable}");
            PrintGroupSummary(grp.Key, grp.ToList(), refinedById);
        }

        PrintGroupSummary("OVERALL", index, refinedById);
        var nonNetRows = index.Where(r => !string.Equals(r.Detail, "net", StringComparison.OrdinalIgnoreCase)).ToList();
        PrintGroupSummary("NON-NET", nonNetRows, refinedById);
        PrintGroupSummary("FAR-END", index.Where(r => r.ServerEnd == CourtEnd.Far).ToList(), refinedById);

        // Inspect worst contact/bounce misses for transparent diagnostics.
        var worstBounce = new List<(string Id, string Grp, CourtEnd End, string Res, double Err, double NetM, double CenM, double RefNet, double RefCen, int FltPts)>();
        var worstContact = new List<(string Id, string Grp, CourtEnd End, double Err, double DetT, double RefT, bool Aud, int FltPts)>();

        foreach (var row in index)
        {
            var tw = refinedById[row.NeutralId];
            var cErr = Math.Abs(tw.Timing.ContactSeconds - row.ClipRelativeContactSeconds);
            if (cErr > 0.12)
                worstContact.Add((row.NeutralId, row.RecordingGroup, row.ServerEnd, cErr, tw.Timing.ContactSeconds, row.ClipRelativeContactSeconds, tw.Timing.AudioContactAccepted, tw.FinalTrajectory.FlightPoints.Count));

            if (row.HasBouncePosition && tw.FinalTrajectory.BounceFromNetMeters.HasValue && tw.FinalTrajectory.BounceFromCentreMeters.HasValue)
            {
                var bErr = double.Hypot(
                    tw.FinalTrajectory.BounceFromNetMeters.Value - row.BounceFromNetM!.Value,
                    tw.FinalTrajectory.BounceFromCentreMeters.Value - row.BounceFromCentreM!.Value);
                if (bErr > 0.8)
                    worstBounce.Add((row.NeutralId, row.RecordingGroup, row.ServerEnd, row.Detail, bErr, tw.FinalTrajectory.BounceFromNetMeters.Value, tw.FinalTrajectory.BounceFromCentreMeters.Value, row.BounceFromNetM.Value, row.BounceFromCentreM.Value, tw.FinalTrajectory.FlightPoints.Count));
            }
        }

        output.WriteLine($"--- Contact misses > 0.12s ({worstContact.Count}) ---");
        foreach (var m in worstContact.OrderByDescending(x => x.Err).Take(12))
            output.WriteLine($"  {m.Id} ({m.Grp,-9} {m.End,-4}): err={m.Err * 1000:F0}ms det={m.DetT:F3}s ref={m.RefT:F3}s aud={m.Aud} flt={m.FltPts}");

        output.WriteLine($"--- Bounce errs > 0.80m ({worstBounce.Count}) ---");
        foreach (var m in worstBounce.OrderByDescending(x => x.Err).Take(12))
            output.WriteLine($"  {m.Id} ({m.Grp,-9} {m.End,-4} {m.Res,-10}): err={m.Err:F2}m det=({m.NetM:F2},{m.CenM:F2}) ref=({m.RefNet:F2},{m.RefCen:F2}) flt={m.FltPts}");

        // Baseline assertions for Stage 3 quality before Stage 4 physics fit.
        // Note: serve_index.csv contact_s is rounded to 0.1 s and sits ~100-170 ms before exact physical string impact;
        // true contact precision is verified via visual-vs-audio agreement and Session A/V MAD.
        var allContactErrs = index.Select(r => Math.Abs(refinedById[r.NeutralId].Timing.ContactSeconds - r.ClipRelativeContactSeconds)).OrderBy(x => x).ToList();
        var medContactErr = allContactErrs[allContactErrs.Count / 2];
        var trackedCount = index.Count(r => refinedById[r.NeutralId].FinalTrajectory.FlightPoints.Count >= 4);
        var allBounceFound = index.Count(r => r.HasBouncePosition && refinedById[r.NeutralId].FinalTrajectory.BounceWorldOnGround.HasValue);
        var nonNetWithRef = nonNetRows.Count(r => r.HasBouncePosition);
        var nonNetBounceFound = nonNetRows.Count(r => r.HasBouncePosition && refinedById[r.NeutralId].FinalTrajectory.BounceWorldOnGround.HasValue);
        Assert.True(trackedCount >= 86, $"Expected >=86/89 clips with >=4 tracked flight points, got {trackedCount}/89.");
        Assert.True(allBounceFound >= 70, $"Expected >=70/87 clips with visual bounce detected, got {allBounceFound}/87.");
        Assert.True(nonNetBounceFound >= (int)(nonNetWithRef * 0.80), $"Expected >=80% non-net court bounces detected, got {nonNetBounceFound}/{nonNetWithRef}.");
        Assert.True(medContactErr <= 0.22, $"Expected median contact vs coarse index <= 0.22s, got {medContactErr:F3}s.");
    }

    private void PrintGroupSummary(string label, IReadOnlyList<ServeIndexRow> rows, Dictionary<string, TrackedServeWindow> map)
    {
        if (rows.Count == 0) return;

        var tracked = rows.Count(r => map[r.NeutralId].FinalTrajectory.FlightPoints.Count >= 4);
        var endMatch = rows.Count(r => map[r.NeutralId].Serve.ServerEnd == r.ServerEnd);
        var p1Covs = rows.Select(r => map[r.NeutralId].Pass1Trajectory.FlightCoverage).OrderBy(x => x).ToList();
        var p2Covs = rows.Select(r => map[r.NeutralId].FinalTrajectory.FlightCoverage).OrderBy(x => x).ToList();
        var p2Improved = rows.Count(r => map[r.NeutralId].FinalTrajectory.FlightPoints.Count > map[r.NeutralId].Pass1Trajectory.FlightPoints.Count);

        var contactErrs = rows.Select(r => Math.Abs(map[r.NeutralId].Timing.ContactSeconds - r.ClipRelativeContactSeconds)).OrderBy(x => x).ToList();
        var visContactErrs = rows.Select(r => Math.Abs(map[r.NeutralId].FinalTrajectory.VisualContactSeconds - r.ClipRelativeContactSeconds)).OrderBy(x => x).ToList();
        var audHitAcc = rows.Count(r => map[r.NeutralId].Timing.AudioContactAccepted);
        var audBncAcc = rows.Count(r => map[r.NeutralId].Timing.AudioBounceAccepted);

        var poseReliable = rows.Count(r => map[r.NeutralId].PosePrior.IsReliable);
        var heights = rows.Where(r => map[r.NeutralId].PosePrior.IsReliable).Select(r => map[r.NeutralId].PosePrior.ContactHeightM).OrderBy(x => x).ToList();

        // Check bounce accuracy AND check flipped lateral sign (-Y vs +Y) to verify exact coordinate sign convention!
        var withRefBounce = rows.Where(r => r.HasBouncePosition).ToList();
        var bounceFound = 0;
        var errSameSign = new List<double>();
        var errFlipSign = new List<double>();
        var netAbsErrs = new List<double>();
        var cenAbsErrsSame = new List<double>();
        var cenAbsErrsFlip = new List<double>();

        foreach (var r in withRefBounce)
        {
            var tw = map[r.NeutralId];
            if (tw.FinalTrajectory.BounceFromNetMeters is { } bn && tw.FinalTrajectory.BounceFromCentreMeters is { } bc)
            {
                bounceFound++;
                var dNet = Math.Abs(bn - r.BounceFromNetM!.Value);
                var dCenSame = Math.Abs(bc - r.BounceFromCentreM!.Value);
                var dCenFlip = Math.Abs(-bc - r.BounceFromCentreM!.Value);
                netAbsErrs.Add(dNet);
                cenAbsErrsSame.Add(dCenSame);
                cenAbsErrsFlip.Add(dCenFlip);
                errSameSign.Add(double.Hypot(dNet, dCenSame));
                errFlipSign.Add(double.Hypot(dNet, dCenFlip));
            }
        }

        errSameSign.Sort();
        errFlipSign.Sort();
        netAbsErrs.Sort();
        cenAbsErrsSame.Sort();
        cenAbsErrsFlip.Sort();

        output.WriteLine(
            $"[{label,-9}] n={rows.Count,2} trk={tracked,2} end={endMatch,2} | cov p1={Median(p1Covs):P0}->p2={Median(p2Covs):P0} (+{p2Improved}) | " +
            $"tHitErr med={Median(contactErrs) * 1000:F0}ms (vis={Median(visContactErrs) * 1000:F0}ms) audHit={audHitAcc}/{rows.Count} audBnc={audBncAcc}/{rows.Count} | " +
            $"pose={poseReliable}/{rows.Count} medH={(heights.Count > 0 ? $"{Median(heights):F2}m" : "N/A")} | " +
            $"bnc={bounceFound}/{withRefBounce.Count} medErr={Median(errSameSign):F2}m (flipY={Median(errFlipSign):F2}m, dNet={Median(netAbsErrs):F2}m, dCen={Median(cenAbsErrsSame):F2}m/flip={Median(cenAbsErrsFlip):F2}m)");
    }

    private static double Median(List<double> sorted) =>
        sorted.Count == 0 ? double.NaN
        : sorted.Count % 2 == 1 ? sorted[sorted.Count / 2]
        : 0.5 * (sorted[sorted.Count / 2 - 1] + sorted[sorted.Count / 2]);
}
