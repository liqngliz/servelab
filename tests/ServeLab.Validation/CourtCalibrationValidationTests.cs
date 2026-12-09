using System.Collections.Concurrent;
using System.Diagnostics;
using ServeLab.Core.Calibration;
using ServeLab.Core.Physics;
using ServeLab.Pipeline;
using Xunit.Abstractions;

namespace ServeLab.Validation;

[Collection(FullDatasetCollection.Name)]
public sealed class CourtCalibrationValidationTests(ITestOutputHelper output, FullDatasetFixture fixture)
{
    [Fact]
    public async Task CourtDetector_AllThreeRecordingGroups_Calibrates3DCameraAndTracksSequence()
    {
        var paths = ValidationPaths.Discover();
        var index = ValidationDataset.LoadServeIndex(paths.ServeIndexCsvPath);
        var shots = ValidationDataset.LoadShotTimes(paths.ShotTimesCsvPath);
        var manifest = ValidationDataset.StageBlindMedia(paths, index, shots);

        var samples = index
            .GroupBy(r => r.RecordingGroup)
            .OrderBy(g => g.Key, StringComparer.Ordinal)
            .Select(g => (Group: g.Key, Clip: manifest.Clips.First(c => c.NeutralId == g.First().NeutralId)))
            .ToList();

        var failures = new List<string>();
        foreach (var (group, clip) in samples)
        {
            await using var video = new FfprobeVideoSource(clip.NeutralId, clip.NeutralPath);
            var frames = new List<VideoFrame>();
            await foreach (var f in video.ReadFramesAsync(startSeconds: 0.0, endSeconds: 2.0, targetFps: 10))
                frames.Add(f);

            Assert.True(frames.Count >= 10, $"Expected >=10 frames for {group}");

            var detector = new CourtDetector(fullRedetectIntervalFrames: 15);
            var fullSw = Stopwatch.StartNew();
            var first = await detector.CalibrateAsync(frames[0]);
            fullSw.Stop();

            var trackSw = Stopwatch.StartNew();
            var trackedCount = 0;
            var seqResults = new List<CourtDetectionResult>(frames.Count)
            {
                ToResult(first)
            };
            for (var i = 1; i < frames.Count; i++)
            {
                var cal = await detector.CalibrateAsync(frames[i]);
                if (cal.UsedFastTracking)
                    trackedCount++;
                seqResults.Add(ToResult(cal));
            }
            trackSw.Stop();

            var validFrames = seqResults.Count(r => r.IsValid);
            var (jitterPx, isStab) = CourtLineDetector.EstimateStabilizationJitter(seqResults);
            var cam = first.Camera;
            var hFovDeg = cam is not null
                ? 2.0 * Math.Atan((cam.ImageWidth * 0.5) / cam.FocalLengthPx) * PhysicsConstants.RadToDeg
                : double.NaN;

            output.WriteLine(
                $"Group={group,-10} Clip={clip.NeutralId} ({frames[0].Width}x{frames[0].Height}) | " +
                $"Valid={validFrames}/{frames.Count} lines={first.DetectedGroundLines} netPts={first.NetInlierCount} | " +
                $"groundRms={first.ReprojectionResidualPx:F2}px netRms={(first.NetResidualPx?.ToString("F2") ?? "N/A")}px | " +
                $"cam={(cam is not null ? $"({cam.Position.X:F2},{cam.Position.Y:F2},{cam.Position.Z:F2})m f={cam.FocalLengthPx:F0}px (HFOV={hFovDeg:F1}deg, k1={cam.RadialK1:F3})" : $"NONE [{first.Diagnostic}]")} | " +
                $"jitter={jitterPx:F2}px stab={isStab} | full={fullSw.ElapsedMilliseconds}ms track={trackSw.Elapsed.TotalMilliseconds / Math.Max(1, frames.Count - 1):F1}ms/f (fast={trackedCount}/{frames.Count - 1})");

            var scaleTol = frames[0].Width / 1280.0;
            if (!first.IsValid || cam is null) { failures.Add($"{group}: invalid ({first.Diagnostic})"); continue; }
            if (first.DetectedGroundLines < 6) failures.Add($"{group}: lines={first.DetectedGroundLines}");
            if (first.ReprojectionResidualPx > 3.0 * scaleTol) failures.Add($"{group}: groundRms={first.ReprojectionResidualPx:F2}px");
            if (first.NetInlierCount < 5) failures.Add($"{group}: netPts={first.NetInlierCount}");
            if ((first.NetResidualPx ?? 99) > 3.5 * scaleTol) failures.Add($"{group}: netRms={first.NetResidualPx:F2}px");
            if (validFrames < (int)(frames.Count * 0.9)) failures.Add($"{group}: valid={validFrames}/{frames.Count}");
            if (trackedCount < frames.Count / 2) failures.Add($"{group}: fast={trackedCount}/{frames.Count - 1}");
            if (cam.Position.X is < -20.0 or > 2.0 || cam.Position.Z is < 0.7 or > 15.0 || hFovDeg is < 28.0 or > 105.0)
                failures.Add($"{group}: cam=({cam.Position.X:F2},{cam.Position.Y:F2},{cam.Position.Z:F2}) HFOV={hFovDeg:F1}");
        }

        Assert.Empty(failures);
    }

    [Fact]
    public async Task CourtDetector_AllSevenProductionPresets_CalibratesConsistently()
    {
        var paths = ValidationPaths.Discover();
        var index = ValidationDataset.LoadServeIndex(paths.ServeIndexCsvPath);
        var shots = ValidationDataset.LoadShotTimes(paths.ShotTimesCsvPath);
        var manifest = ValidationDataset.StageBlindMedia(paths, index, shots);
        var converter = new ProductionFormatConverter(paths.ConvertedRoot);

        var recMatchRow = index.First(r => r.RecordingGroup == "rec-match");
        var sourceItem = manifest.Clips.First(c => c.NeutralId == recMatchRow.NeutralId);

        var origFrame = await ReadFirstFrameAsync(sourceItem.NeutralId, sourceItem.NeutralPath);
        var detector = new CourtDetector();
        var origCal = await detector.CalibrateAsync(origFrame);
        Assert.True(origCal.IsValid && origCal.Camera is not null, "Original clip court calibration failed.");

        var origCam = origCal.Camera!;
        var probePoints3D = CourtGeometry.GroundKeypoints
            .Select(k => new Vec3(k.X, k.Y, 0.0))
            .Concat([
                new Vec3(CourtGeometry.XNet, -CourtGeometry.HalfSinglesWidth, CourtGeometry.NetHeightAtY(-CourtGeometry.HalfSinglesWidth)),
                new Vec3(CourtGeometry.XNet, 0.0, CourtGeometry.NetHeightCentre),
                new Vec3(CourtGeometry.XNet, CourtGeometry.HalfSinglesWidth, CourtGeometry.NetHeightAtY(CourtGeometry.HalfSinglesWidth)),
            ])
            .ToArray();

        var origNormProj = probePoints3D
            .Select(p => origCam.TryProject(p))
            .Select(pr => pr is { } q ? (PixelPoint?)new PixelPoint(q.U / origFrame.Width, q.V / origFrame.Height) : null)
            .ToArray();

        output.WriteLine($"Original   ({sourceItem.NeutralId}): {origFrame.Width}x{origFrame.Height} lines={origCal.DetectedGroundLines} net={origCal.NetInlierCount} rms={origCal.ReprojectionResidualPx:F2}px cam=({origCam.Position.X:F2},{origCam.Position.Y:F2},{origCam.Position.Z:F2})m");

        foreach (var preset in Enum.GetValues<ProductionPreset>())
        {
            var (convertedPath, _) = await converter.ConvertAsync(sourceItem, preset);
            var frame = await ReadFirstFrameAsync(sourceItem.NeutralId, convertedPath);
            detector.ResetTracking();
            var sw = Stopwatch.StartNew();
            var cal = await detector.CalibrateAsync(frame);
            sw.Stop();

            Assert.True(cal.IsValid && cal.Camera is not null, $"Preset {preset} failed calibration.");
            if (preset == ProductionPreset.Rotated)
                Assert.True(frame.Width > frame.Height, $"Rotated preset not upright: {frame.Width}x{frame.Height}");

            var cam = cal.Camera!;
            var diffsPx720 = new List<double>();
            for (var i = 0; i < probePoints3D.Length; i++)
            {
                if (origNormProj[i] is not { } refP) continue;
                var curP = cam.TryProject(probePoints3D[i]);
                if (curP is not { } q) continue;
                var du = (q.U / frame.Width - refP.U) * 1280.0;
                var dv = (q.V / frame.Height - refP.V) * 720.0;
                diffsPx720.Add(double.Hypot(du, dv));
            }

            diffsPx720.Sort();
            var medDiff = diffsPx720.Count > 0 ? diffsPx720[diffsPx720.Count / 2] : double.NaN;
            var rms720 = cal.ReprojectionResidualPx * (1280.0 / frame.Width);

            output.WriteLine(
                $"Preset {preset,-14}: {frame.Width}x{frame.Height} lines={cal.DetectedGroundLines} net={cal.NetInlierCount} " +
                $"rms720={rms720:F2}px medDiff={medDiff:F2}px@720p cam=({cam.Position.X:F2},{cam.Position.Y:F2},{cam.Position.Z:F2})m ({sw.ElapsedMilliseconds}ms)");

            Assert.True(medDiff < 4.5, $"Preset {preset} drifted {medDiff:F2} px@720p from original");
        }
    }

    [Fact]
    [Trait("Category", "FullDataset")]
    public async Task CourtDetector_All89ServeClips_CalibratesAcrossEntireDataset()
    {
        var (paths, index, _, manifest) = fixture.Inputs;

        var t0 = Stopwatch.GetTimestamp();
        var results = new ConcurrentDictionary<string, (CourtCalibration Cal, int Width)>(StringComparer.Ordinal);

        await Parallel.ForEachAsync(
            manifest.Clips,
            new ParallelOptions { MaxDegreeOfParallelism = FullDatasetFixture.MaxWorkers },
            async (clip, ct) =>
            {
                var frame = await ReadFirstFrameAsync(clip.NeutralId, clip.NeutralPath, ct);
                var sourceHash = await DetectorOutputCache.HashFileAsync(clip.NeutralPath, ct);
                var cache = new DetectorOutputCache(paths.DetectorCacheRoot, sourceHash);
                var cal = await new CachedValidationCourtDetector(cache).CalibrateSingleFrameAsync(frame, ct);
                results[clip.NeutralId] = (cal, frame.Width);
            });

        var elapsedSec = Stopwatch.GetElapsedTime(t0).TotalSeconds;
        var validTotal = results.Values.Count(r => r.Cal.IsValid);
        var netTotal = results.Values.Count(r => r.Cal.IsValid && r.Cal.NetInlierCount >= 5);

        output.WriteLine($"=== Milestone 3 Stage 2: Court Calibration Sweep (89 Serve Clips) ===");
        output.WriteLine($"Valid: {validTotal}/{results.Count} ({(double)validTotal / results.Count:P1}) | With net tape: {netTotal}/{results.Count} | Wall time: {elapsedSec:F1} s");

        var totalOutliers = 0;
        foreach (var grp in index.GroupBy(r => r.RecordingGroup).OrderBy(g => g.Key, StringComparer.Ordinal))
        {
            var gItems = grp.Select(r => (Row: r, Res: results[r.NeutralId])).ToList();
            var gValid = gItems.Where(x => x.Res.Cal.IsValid && x.Res.Cal.Camera is not null).ToList();
            var rmsList = gValid.Select(x => x.Res.Cal.ReprojectionResidualPx * (1280.0 / x.Res.Width)).OrderBy(v => v).ToList();
            var medRms = rmsList.Count > 0 ? rmsList[rmsList.Count / 2] : double.NaN;
            var maxRms = rmsList.Count > 0 ? rmsList[^1] : double.NaN;
            var zList = gValid.Select(x => x.Res.Cal.Camera!.Position.Z).OrderBy(v => v).ToList();
            var medZ = zList.Count > 0 ? zList[zList.Count / 2] : double.NaN;
            var xList = gValid.Select(x => x.Res.Cal.Camera!.Position.X).OrderBy(v => v).ToList();
            var medX = xList.Count > 0 ? xList[xList.Count / 2] : double.NaN;
            var fList = gValid.Select(x => x.Res.Cal.Camera!.FocalLengthPx * (1280.0 / x.Res.Width)).OrderBy(v => v).ToList();
            var medF = fList.Count > 0 ? fList[fList.Count / 2] : double.NaN;
            var netOk = gValid.Count(x => x.Res.Cal.NetInlierCount >= 5);

            var outliers = gValid
                .Where(x => Math.Abs(x.Res.Cal.Camera!.Position.X - medX) > 1.2 ||
                            Math.Abs(x.Res.Cal.Camera!.Position.Z - medZ) > 0.4)
                .ToList();
            totalOutliers += outliers.Count;

            output.WriteLine(
                $"  Group {grp.Key,-10}: valid={gValid.Count,2}/{gItems.Count,2} netOk={netOk,2}/{gItems.Count,2} outliers={outliers.Count} | " +
                $"medRms720={medRms:F2}px (max={maxRms:F2}px) | medCam=(X={medX:F2}m, Z={medZ:F2}m, f@720p={medF:F0}px)");

            if (outliers.Count > 0)
            {
                output.WriteLine("    Outliers: " + string.Join(", ", outliers.Select(o =>
                    $"{o.Row.NeutralId}(X={o.Res.Cal.Camera!.Position.X:F2},Y={o.Res.Cal.Camera.Position.Y:F2},Z={o.Res.Cal.Camera.Position.Z:F2},rms={o.Res.Cal.ReprojectionResidualPx * (1280.0 / o.Res.Width):F2},lines={o.Res.Cal.DetectedGroundLines})")));
            }

            var failed = gItems.Where(x => !x.Res.Cal.IsValid).ToList();
            if (failed.Count > 0)
                output.WriteLine($"    Failed: {string.Join(", ", failed.Select(x => x.Row.NeutralId))}");
        }

        Assert.True(validTotal >= 85, $"Expected >=85/89 clips calibrated, got {validTotal}/89");
        Assert.True(totalOutliers <= 4, $"Too many pose outliers across 89 clips: {totalOutliers}");
    }

    private static async Task<VideoFrame> ReadFirstFrameAsync(string mediaId, string path, CancellationToken ct = default)
    {
        await using var video = new FfprobeVideoSource(mediaId, path);
        await foreach (var frame in video.ReadFramesAsync(startSeconds: 0.0, endSeconds: 0.5, targetFps: 5, cancellationToken: ct))
            return frame;
        throw new InvalidOperationException($"No frames decoded from {path}");
    }

    private static CourtDetectionResult ToResult(CourtCalibration cal) =>
        new(
            cal.Camera,
            cal.Camera?.ComputeGroundHomography(),
            cal.ReprojectionResidualPx,
            cal.NetResidualPx,
            cal.DetectedGroundLines,
            cal.NetInlierCount,
            cal.UsedFastTracking,
            cal.IsValid);
}
