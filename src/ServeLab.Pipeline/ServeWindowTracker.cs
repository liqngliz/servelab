using ServeLab.Core.Audio;
using ServeLab.Core.Calibration;
using ServeLab.Core.Detection;
using ServeLab.Core.Tracking;

namespace ServeLab.Pipeline;

public sealed record TrackedServeWindow(
    DetectedServe Serve,
    VideoMetadata Metadata,
    CourtSequenceCalibration CourtCalibration,
    CameraModel? RepresentativeCamera,
    IReadOnlyList<(int FrameIndex, double TimestampSeconds, CameraModel? Camera)> FrameCameras,
    TrackedServeTrajectory Pass1Trajectory,
    TrackedServeTrajectory FinalTrajectory,
    int Pass2CropWindowsRun,
    ServerContactPrior PosePrior,
    ServeTimingResult Timing,
    SessionTimingSample? TimingSample,
    IReadOnlyList<AudioOnset> ContactAudioOnsets,
    IReadOnlyList<AudioOnset> BounceAudioOnsets);

/// <summary>
/// Pipeline orchestrator for HANDOFF.md section 3 steps 4, 5, 6, 7 on a serve window:
/// court calibration, multi-candidate + Pass-2 crop ball tracking, server pose prior, and gated audio timing.
/// Supports both pre-detected serve windows (from full videos) and blind single-serve clips.
/// </summary>
public sealed class ServeWindowTracker(
    ICourtSequenceDetector courtDetector,
    IBallDetector ballDetector,
    IPoseDetector poseDetector)
{
    private const long MaxInMemoryWindowBytes = 512L * 1024 * 1024; // 512 MB cap so 4K streams instead of OOMing

    public async Task<TrackedServeWindow> TrackServeWindowAsync(
        IVideoSource video,
        AudioTrack? audio,
        DetectedServe? knownServe = null,
        SessionAvOffsetResult? sessionAvOffset = null,
        IReadOnlyList<AudioOnset>? precomputedContactOnsets = null,
        IReadOnlyList<AudioOnset>? precomputedBounceOnsets = null,
        CancellationToken cancellationToken = default)
    {
        var meta = await video.ProbeAsync(cancellationToken);

        var startSec = knownServe?.StartSeconds;
        var endSec = knownServe?.EndSeconds;

        // 1. Decode/slice audio transients once for the serve window (reusing precomputed onsets on full videos).
        IReadOnlyList<AudioOnset> contactOnsets = [];
        IReadOnlyList<AudioOnset> bounceOnsets = [];
        IReadOnlyList<AudioOnset> coarseOnsets = [];
        if (precomputedContactOnsets is not null && precomputedBounceOnsets is not null)
        {
            var aLo = (startSec ?? 0.0) - 0.30;
            var aHi = (endSec ?? meta.DurationSeconds) + 0.30;
            contactOnsets = precomputedContactOnsets.Where(o => o.TimestampSeconds >= aLo && o.TimestampSeconds <= aHi).ToList();
            bounceOnsets = precomputedBounceOnsets.Where(o => o.TimestampSeconds >= aLo && o.TimestampSeconds <= aHi).ToList();
        }
        else if (audio is { Samples.Length: > 0 })
        {
            if (startSec.HasValue && endSec.HasValue)
            {
                var padLo = Math.Max(0.0, startSec.Value - 0.50);
                var padHi = Math.Min((double)audio.Samples.Length / (audio.SampleRateHz * Math.Max(1, audio.Channels)), endSec.Value + 0.50);
                var startFrame = (int)(padLo * audio.SampleRateHz);
                var endFrame = (int)(padHi * audio.SampleRateHz);
                var ch = Math.Max(1, audio.Channels);
                var sliceStart = Math.Clamp(startFrame * ch, 0, audio.Samples.Length);
                var sliceLen = Math.Clamp((endFrame - startFrame) * ch, 0, audio.Samples.Length - sliceStart);
                if (sliceLen > audio.SampleRateHz / 10)
                {
                    var slice = audio.Samples.AsSpan(sliceStart, sliceLen);
                    contactOnsets = ServeTimingEstimator.DetectContactOnsets(slice, audio.SampleRateHz, ch)
                        .Select(o => o with { TimestampSeconds = o.TimestampSeconds + padLo }).ToList();
                    bounceOnsets = ServeTimingEstimator.DetectBounceOnsets(slice, audio.SampleRateHz, ch)
                        .Select(o => o with { TimestampSeconds = o.TimestampSeconds + padLo }).ToList();
                }
            }
            else
            {
                contactOnsets = ServeTimingEstimator.DetectContactOnsets(audio.Samples, audio.SampleRateHz, audio.Channels);
                bounceOnsets = ServeTimingEstimator.DetectBounceOnsets(audio.Samples, audio.SampleRateHz, audio.Channels);
                if (knownServe is null)
                    coarseOnsets = AudioOnsetDetector.DetectOnsets(audio.Samples, audio.SampleRateHz, audio.Channels);
            }
        }

        // 2. Decide whether frames fit safely in RAM (720p/1080p) or need streaming chunked decode (4K).
        var spanDuration = (endSec ?? meta.DurationSeconds) - (startSec ?? 0.0);
        var estFrames = Math.Max(1.0, spanDuration * Math.Max(20.0, meta.NominalFps));
        var estBytes = (long)(estFrames * Math.Max(1, meta.Width) * Math.Max(1, meta.Height) * 4.0);
        var keepFramesInMemory = estBytes <= MaxInMemoryWindowBytes;

        var cachedFrames = keepFramesInMemory ? new List<VideoFrame>((int)estFrames + 8) : null;
        var frameMetaList = new List<(int FrameIndex, double TimestampSeconds)>();
        var poseSampleFrames = new List<VideoFrame>();
        var courtSampleFrames = new List<VideoFrame>();
        var pass1RawDetections = new List<BallDetection>();

        var width = meta.DisplayWidth;
        var height = meta.DisplayHeight;
        // Trim pose and court sampling to avoid redundant inference on steady cameras:
        // consistent ~5 fps pose (within contact window when knownServe is set), ~4 fps court (densified if handheld).
        var nomFps = Math.Max(24.0, meta.NominalFps);
        var poseStep = Math.Max(1, (int)Math.Round(nomFps / 5.0));
        var courtStep = Math.Max(1, (int)Math.Round(nomFps / 4.0));
        var poseWindowLo = knownServe is not null ? knownServe.ContactSeconds - 0.95 : double.NegativeInfinity;
        var poseWindowHi = knownServe is not null ? knownServe.ContactSeconds + 0.55 : double.PositiveInfinity;

        if (keepFramesInMemory)
        {
            await foreach (var f in video.ReadFramesAsync(startSec, endSec, targetFps: null, cancellationToken))
            {
                width = f.Width;
                height = f.Height;
                cachedFrames!.Add(f);
                frameMetaList.Add((f.Index, f.TimestampSeconds));
            }

            if (cachedFrames!.Count > 0)
            {
                for (var i = 0; i < cachedFrames.Count; i++)
                {
                    var ts = cachedFrames[i].TimestampSeconds;
                    if (ts >= poseWindowLo && ts <= poseWindowHi && (i % poseStep == 0 || i == cachedFrames.Count - 1))
                        poseSampleFrames.Add(cachedFrames[i]);
                    if (i % courtStep == 0 || i == cachedFrames.Count - 1)
                        courtSampleFrames.Add(cachedFrames[i]);
                }

                // Pass-1 multi-candidate ball detection (auto-interleaves 59/60 fps inside detector).
                var p1 = await ballDetector.DetectBallCandidatesAsync(cachedFrames, maxCandidatesPerFrame: 3, scoreThreshold: 0.42f, cancellationToken);
                pass1RawDetections.AddRange(p1);
            }
        }
        else
        {
            // Streaming 4K path: decode in 18-frame chunks so peak RGBA RAM stays <= ~600 MB.
            var chunk = new List<VideoFrame>(18);
            var idx = 0;
            await foreach (var f in video.ReadFramesAsync(startSec, endSec, targetFps: null, cancellationToken))
            {
                width = f.Width;
                height = f.Height;
                frameMetaList.Add((f.Index, f.TimestampSeconds));

                if (f.TimestampSeconds >= poseWindowLo && f.TimestampSeconds <= poseWindowHi && idx % poseStep == 0)
                    poseSampleFrames.Add(f);
                if (idx % courtStep == 0 && courtSampleFrames.Count < 10)
                    courtSampleFrames.Add(f);

                chunk.Add(f);
                idx++;
                if (chunk.Count >= 18)
                {
                    var p1 = await ballDetector.DetectBallCandidatesAsync(chunk, maxCandidatesPerFrame: 3, scoreThreshold: 0.42f, cancellationToken);
                    pass1RawDetections.AddRange(p1);
                    chunk.Clear();
                }
            }

            if (chunk.Count > 0)
            {
                var p1 = await ballDetector.DetectBallCandidatesAsync(chunk, maxCandidatesPerFrame: 3, scoreThreshold: 0.42f, cancellationToken);
                pass1RawDetections.AddRange(p1);
                chunk.Clear();
            }
        }

        // 3. Calibrate court across sampled frames (anchor + fast line tracking); densify only if camera moves/jitters (handheld).
        var courtCal = await courtDetector.CalibrateSequenceAsync(courtSampleFrames, cancellationToken);
        if (keepFramesInMemory && cachedFrames is { Count: > 12 } && courtCal.StaticPointJitterPx > 1.5)
        {
            var denseStep = Math.Max(1, (int)Math.Round(nomFps / 10.0));
            var denseFrames = new List<VideoFrame>();
            for (var i = 0; i < cachedFrames.Count; i++)
            {
                if (i % denseStep == 0 || i == cachedFrames.Count - 1)
                    denseFrames.Add(cachedFrames[i]);
            }
            courtSampleFrames = denseFrames;
            courtCal = await courtDetector.CalibrateSequenceAsync(courtSampleFrames, cancellationToken);
        }
        var frameCameras = BuildPerFrameCameras(frameMetaList, courtSampleFrames, courtCal);
        var repCamera = PickRepresentativeCamera(courtCal);

        // 4. Run pose detection on sampled frames.
        var poseResults = poseSampleFrames.Count > 0
            ? await poseDetector.DetectPoseAsync(poseSampleFrames, cancellationToken)
            : [];
        var framePoses = new List<FramePose>(poseResults.Count);
        foreach (var pr in poseResults)
        {
            if (pr.People is not null)
                framePoses.Add(new FramePose(pr.FrameIndex, pr.TimestampSeconds, width, height, pr.People));
        }

        // 5. Resolve serve approx contact & server end blindly when knownServe is null (single-clip mode).
        var resolvedServe = knownServe ?? InferServeFromClipBlind(
            meta, frameMetaList, framePoses, coarseOnsets, pass1RawDetections, width, height, repCamera);
        var serverEnd = ToDetectedEnd(resolvedServe.ServerEnd);

        // 6. Pass-1 ball tracking (multi-candidate Kalman + clutter rejection + V-bounce + ground unprojection).
        var pass1Points = ToTrackedPoints(pass1RawDetections);
        var pass1Traj = BallTracker.TrackServe(
            pass1Points,
            frameMetaList,
            width,
            height,
            resolvedServe.ContactSeconds,
            serverEnd,
            repCamera);

        // In blind single-clip mode, if the initial contact guess yielded no flight track (< 4 pts),
        // sweep candidate anchors across the clip (audio peaks + evenly spaced times) so early noise never strands flt=0.
        if (knownServe is null && pass1Traj.FlightPoints.Count < 4 && pass1Points.Count >= 4 && frameMetaList.Count > 0)
        {
            var dur = frameMetaList[^1].TimestampSeconds;
            var probeTimes = new List<double>();
            foreach (var o in contactOnsets)
            {
                if (o.TimestampSeconds >= 0.30 && o.TimestampSeconds <= dur - 0.30)
                    probeTimes.Add(o.TimestampSeconds - 0.04);
            }
            for (var tp = 0.60; tp <= dur - 0.40; tp += 0.45)
                probeTimes.Add(tp);

            var bestRescue = pass1Traj;
            var bestRescueEnd = serverEnd;
            var bestRescueContact = resolvedServe.ContactSeconds;
            var bestRescueScore = pass1Traj.FlightPoints.Count + (pass1Traj.VisualBounceSeconds.HasValue ? 8 : 0);

            DetectedCourtEnd[] endsToTry = serverEnd == DetectedCourtEnd.Unknown
                ? [DetectedCourtEnd.Near, DetectedCourtEnd.Far]
                : [serverEnd];

            foreach (var tp in probeTimes)
            {
                foreach (var tryEnd in endsToTry)
                {
                    var cand = BallTracker.TrackServe(pass1Points, frameMetaList, width, height, tp, tryEnd, repCamera);
                    var bounceConsistent = cand.BounceFromNetMeters is null || cand.BounceFromNetMeters.Value >= -1.0;
                    var sc = cand.FlightPoints.Count
                             + (cand.VisualBounceSeconds.HasValue ? (bounceConsistent ? 10 : 2) : 0)
                             + (cand.TossPoints.Count >= 2 ? 3 : 0);
                    if (sc > bestRescueScore)
                    {
                        bestRescueScore = sc;
                        bestRescue = cand;
                        bestRescueEnd = tryEnd;
                        bestRescueContact = tp;
                    }
                }
            }

            if (bestRescue.FlightPoints.Count > pass1Traj.FlightPoints.Count)
            {
                pass1Traj = bestRescue;
                serverEnd = bestRescueEnd;
                resolvedServe = resolvedServe with { ContactSeconds = bestRescueContact, ServerEnd = FromDetectedEnd(bestRescueEnd) };
            }
        }

        // If blind mode guessed Unknown end, infer Near/Far from the tracked ball's down-court travel direction.
        if (serverEnd == DetectedCourtEnd.Unknown && repCamera is not null && pass1Traj.FlightPoints.Count >= 3)
        {
            var gStart = repCamera.UnprojectToPlaneZ(pass1Traj.FlightPoints[0].X, pass1Traj.FlightPoints[0].Y, 0.0);
            var gEnd = repCamera.UnprojectToPlaneZ(pass1Traj.FlightPoints[^1].X, pass1Traj.FlightPoints[^1].Y, 0.0);
            if (gStart is { } gs && gEnd is { } ge)
            {
                serverEnd = ge.X >= gs.X ? DetectedCourtEnd.Near : DetectedCourtEnd.Far;
                resolvedServe = resolvedServe with { ServerEnd = FromDetectedEnd(serverEnd) };
                pass1Traj = BallTracker.TrackServe(pass1Points, frameMetaList, width, height, resolvedServe.ContactSeconds, serverEnd, repCamera);
            }
        }

        // 7. Pass-2 crop refinement for missing flight gaps OR 4K clips (HANDOFF.md section 3 steps 1 & 5).
        var is4K = width >= 2560;
        var cropWindows = BallTracker.BuildPass2CropWindows(
            pass1Traj,
            frameMetaList,
            width,
            height,
            forceFullFlightForHighRes: is4K);

        var finalTraj = pass1Traj;
        var pass2RunCount = 0;

        if (cropWindows.Count > 0)
        {
            var pass2Detections = new List<BallDetection>();
            if (keepFramesInMemory && cachedFrames is not null)
            {
                foreach (var win in cropWindows)
                {
                    var spanFrames = cachedFrames.GetRange(win.StartFrameOffset, win.EndFrameOffsetExclusive - win.StartFrameOffset);
                    var cropDets = await ballDetector.DetectBallInCropAsync(spanFrames, win.CropRegion, maxCandidatesPerFrame: 2, scoreThreshold: 0.30f, cancellationToken);
                    pass2Detections.AddRange(cropDets);
                    pass2RunCount++;
                }
            }
            else
            {
                // 4K streaming Pass 2: re-read only the short flight span [tMin, tMax] from video source
                // and match frames by media timestamp (sub-stream FrameIndex restarts at 0 on seek).
                var tMin = Math.Max(0.0, frameMetaList[cropWindows[0].StartFrameOffset].TimestampSeconds - 0.02);
                var tMax = frameMetaList[cropWindows[^1].EndFrameOffsetExclusive - 1].TimestampSeconds + 0.04;
                var spanDecoded = new List<VideoFrame>();
                await foreach (var f in video.ReadFramesAsync(tMin, tMax, targetFps: null, cancellationToken))
                    spanDecoded.Add(f);

                foreach (var win in cropWindows)
                {
                    var spanFrames = new List<VideoFrame>(win.EndFrameOffsetExclusive - win.StartFrameOffset);
                    for (var o = win.StartFrameOffset; o < win.EndFrameOffsetExclusive; o++)
                    {
                        var (origIdx, origTs) = frameMetaList[o];
                        VideoFrame? best = null;
                        var bestDt = 0.025;
                        foreach (var cand in spanDecoded)
                        {
                            var dt = Math.Abs(cand.TimestampSeconds - origTs);
                            if (dt < bestDt)
                            {
                                bestDt = dt;
                                best = cand;
                            }
                        }
                        if (best is not null)
                            spanFrames.Add(best with { Index = origIdx, TimestampSeconds = origTs });
                    }
                    if (spanFrames.Count >= 3)
                    {
                        var cropDets = await ballDetector.DetectBallInCropAsync(spanFrames, win.CropRegion, maxCandidatesPerFrame: 2, scoreThreshold: 0.30f, cancellationToken);
                        pass2Detections.AddRange(cropDets);
                        pass2RunCount++;
                    }
                }
            }

            if (pass2Detections.Count > 0)
            {
                // Merge Pass-2 crop detections with Pass-1 (for 4K, prefer Pass-2 detections where present).
                var merged = is4K
                    ? MergePreferringPass2(pass1RawDetections, pass2Detections)
                    : pass1RawDetections.Concat(pass2Detections).ToList();

                var candTraj = BallTracker.TrackServe(
                    ToTrackedPoints(merged),
                    frameMetaList,
                    width,
                    height,
                    resolvedServe.ContactSeconds,
                    serverEnd,
                    repCamera);

                // Keep Pass-2 trajectory when it discovers a bounce, improves flight count, or fills a contact toss bracket —
                // but NEVER accept a Pass-2 re-track that loses a bounce already found in Pass-1!
                var lostBounce = pass1Traj.VisualBounceSeconds.HasValue && !candTraj.VisualBounceSeconds.HasValue;
                var improvedBounce = !pass1Traj.VisualBounceSeconds.HasValue && candTraj.VisualBounceSeconds.HasValue;
                var improvedTrack = candTraj.FlightPoints.Count > pass1Traj.FlightPoints.Count;
                var preservedWithToss = candTraj.FlightPoints.Count >= pass1Traj.FlightPoints.Count &&
                                        candTraj.TossPoints.Count > pass1Traj.TossPoints.Count;
                if (!lostBounce &&
                    (improvedBounce || improvedTrack || preservedWithToss || is4K && candTraj.FlightPoints.Count >= pass1Traj.FlightPoints.Count) &&
                    PreservesInitialFlight(pass1Traj, candTraj))
                    finalTraj = candTraj;
            }
        }

        // Targeted wide court-bounce gap refinement: when a non-net court bounce in Pass-1 spans a >120 ms occlusion gap,
        // run zoomed-in WASB crops strictly inside the gap and accept ONLY when the gap closes significantly (<=110 ms,
        // >=50 ms narrower) onto a clearly lower/closer V-bottom (>=0.50 m shorter than linear overshoot across the gap).
        if (!pass1Traj.NetFaultLikely &&
            pass1Traj.BounceFromNetMeters is >= 3.0 and var prevBn &&
            pass1Traj.LastPreBounceSeconds is { } tPre &&
            pass1Traj.FirstPostBounceSeconds is { } tPost &&
            tPost - tPre is > 0.12 and <= 0.35 and var prevGap &&
            pass1Traj.FlightPoints.Count >= 4 && pass1Traj.PostBouncePoints.Count >= 2)
        {
            var pPre = pass1Traj.FlightPoints[^1];
            var pPost = pass1Traj.PostBouncePoints[0];
            var cx = 0.5 * (pPre.X + pPost.X) / width;
            var cy = 0.5 * (pPre.Y + pPost.Y) / height;
            const double side = 0.36;
            var gapRect = new NormalizedRect(
                Math.Clamp(cx - side * 0.5, 0.0, 1.0 - side),
                Math.Clamp(cy - side * 0.5, 0.0, 1.0 - side),
                side, side);
            var gapFrames = new List<VideoFrame>();
            if (keepFramesInMemory && cachedFrames is not null)
            {
                for (var i = 0; i < cachedFrames.Count; i++)
                {
                    var ts = cachedFrames[i].TimestampSeconds;
                    if (ts >= tPre - 0.02 && ts <= tPost + 0.02)
                        gapFrames.Add(cachedFrames[i]);
                }
            }
            else
            {
                var decodedGap = new List<VideoFrame>();
                await foreach (var f in video.ReadFramesAsync(Math.Max(0.0, tPre - 0.02), tPost + 0.04, targetFps: null, cancellationToken))
                    decodedGap.Add(f);
                foreach (var (origIdx, origTs) in frameMetaList)
                {
                    if (origTs < tPre - 0.02 || origTs > tPost + 0.02) continue;
                    VideoFrame? best = null;
                    var bestDt = 0.025;
                    foreach (var cand in decodedGap)
                    {
                        var dt = Math.Abs(cand.TimestampSeconds - origTs);
                        if (dt < bestDt) { bestDt = dt; best = cand; }
                    }
                    if (best is not null)
                        gapFrames.Add(best with { Index = origIdx, TimestampSeconds = origTs });
                }
            }
            var gapDets = new List<BallDetection>();
            // On 50-60+ fps video, interleave even/odd frames so zoomed-in WASB crops see their 30 fps motion scale.
            var gapSubsequences = nomFps >= 45.0 && gapFrames.Count >= 6
                ? new[]
                {
                    gapFrames.Where((_, idx) => (idx & 1) == 0).ToList(),
                    gapFrames.Where((_, idx) => (idx & 1) == 1).ToList()
                }
                : new[] { gapFrames };
            foreach (var seq in gapSubsequences)
            {
                for (var k = 0; k < seq.Count; k += 5)
                {
                    var take = Math.Min(6, seq.Count - k);
                    if (take >= 3)
                    {
                        gapDets.AddRange(await ballDetector.DetectBallInCropAsync(
                            seq.GetRange(k, take), gapRect, maxCandidatesPerFrame: 2, scoreThreshold: 0.30f, cancellationToken));
                        pass2RunCount++;
                    }
                }
            }
            if (gapDets.Count > 0)
            {
                var mergedGap = pass1RawDetections.Concat(gapDets).ToList();
                var gapTraj = BallTracker.TrackServe(
                    ToTrackedPoints(mergedGap),
                    frameMetaList,
                    width,
                    height,
                    resolvedServe.ContactSeconds,
                    serverEnd,
                    repCamera);
                var gapNow = gapTraj.FirstPostBounceSeconds - gapTraj.LastPreBounceSeconds;
                if (!gapTraj.NetFaultLikely &&
                    gapNow is > 0.0 and <= 0.075 && gapNow.Value < prevGap - 0.05 &&
                    gapTraj.BounceFromNetMeters is { } newBn && newBn < prevBn - 1.20 &&
                    PreservesInitialFlight(pass1Traj, gapTraj))
                {
                    finalTraj = gapTraj;
                }
            }
        }

        // Pick the camera closest to the refined contact frame if per-frame cameras vary (handheld clip).
        var contactCamera = LookupCameraAt(frameCameras, finalTraj.VisualContactSeconds) ?? repCamera;

        // 8. Server foot & 3D contact height prior from pose + camera.
        // Only intersect BallTracker's ContactPixel with the baseline plane when a tight toss bracket
        // actually pins contact near the baseline; otherwise ContactPixel is a late firstFlight ball
        // already 2-4 m down court, which biases UnprojectToPlaneX(baseline) 0.5 m too low!
        var hasTightContactBracket = finalTraj.LastTossSeconds.HasValue
            && finalTraj.FirstFlightSeconds.HasValue
            && finalTraj.FirstFlightSeconds.Value - finalTraj.LastTossSeconds.Value is > 0.0 and <= 0.14;
        var posePrior = ServerPoseEstimator.Estimate(
            framePoses,
            finalTraj.VisualContactSeconds,
            serverEnd,
            contactCamera,
            hasTightContactBracket ? finalTraj.ContactPixel : null);

        // 9. Gated audio hit & bounce timing with speed-of-sound & optional session A/V offset.
        var timingSample = ServeTimingEstimator.CollectSessionTimingSample(
            contactOnsets, finalTraj, posePrior, serverEnd, contactCamera);
        var timing = ServeTimingEstimator.RefineServeTiming(
            contactOnsets, bounceOnsets, finalTraj, posePrior, serverEnd, contactCamera, sessionAvOffset);

        var refinedServe = resolvedServe with { ContactSeconds = timing.ContactSeconds };

        return new TrackedServeWindow(
            Serve: refinedServe,
            Metadata: meta,
            CourtCalibration: courtCal,
            RepresentativeCamera: contactCamera,
            FrameCameras: frameCameras,
            Pass1Trajectory: pass1Traj,
            FinalTrajectory: finalTraj,
            Pass2CropWindowsRun: pass2RunCount,
            PosePrior: posePrior,
            Timing: timing,
            TimingSample: timingSample,
            ContactAudioOnsets: contactOnsets,
            BounceAudioOnsets: bounceOnsets);
    }

    private static bool PreservesInitialFlight(TrackedServeTrajectory original, TrackedServeTrajectory refined)
    {
        if (original.FlightPoints.Count < 4)
            return true;
        if (refined.FlightPoints.Count == 0)
            return false;

        var firstRefined = refined.FlightPoints[0];
        if (firstRefined.FrameIndex <= original.FlightPoints[0].FrameIndex + 3 ||
            firstRefined.FrameIndex <= original.FlightPoints[2].FrameIndex)
            return true;

        // Never allow Pass-2 to jump >0.15 s later and discard an established >=6-point initial flight
        // (e.g. replacing a real net-fault flight with post-net dribble).
        if (original.FlightPoints.Count >= 6 &&
            firstRefined.TimestampSeconds - original.FlightPoints[0].TimestampSeconds > 0.15)
            return false;

        // A crop can extend the original ball's track into the bounce, even if the
        // refined track starts later. Require a shared ball observation before
        // accepting that bounce so a return or another object cannot replace the flight.
        return !original.VisualBounceSeconds.HasValue && refined.VisualBounceSeconds.HasValue &&
               original.FlightPoints.Any(point => point.FrameIndex == firstRefined.FrameIndex &&
                   double.Hypot(point.X - firstRefined.X, point.Y - firstRefined.Y) <= 3.0);
    }

    /// <summary>
    /// Re-applies session-level A/V sync offset across already-tracked serves from the same recording
    /// without re-decoding video or re-running ONNX.
    /// </summary>
    public static (SessionAvOffsetResult SessionOffset, IReadOnlyList<TrackedServeWindow> Refined) ApplySessionTimingOffset(
        IReadOnlyList<TrackedServeWindow> trackedServes)
    {
        var samples = trackedServes
            .Where(t => t.TimingSample is not null)
            .Select(t => t.TimingSample!)
            .ToList();

        var sessionOffset = ServeTimingEstimator.EstimateSessionAvOffset(samples);
        var refined = new List<TrackedServeWindow>(trackedServes.Count);

        foreach (var item in trackedServes)
        {
            var newTiming = ServeTimingEstimator.RefineServeTiming(
                item.ContactAudioOnsets,
                item.BounceAudioOnsets,
                item.FinalTrajectory,
                item.PosePrior,
                ToDetectedEnd(item.Serve.ServerEnd),
                item.RepresentativeCamera,
                sessionOffset);

            refined.Add(item with
            {
                Serve = item.Serve with { ContactSeconds = newTiming.ContactSeconds },
                Timing = newTiming
            });
        }

        return (sessionOffset, refined);
    }

    private static DetectedServe InferServeFromClipBlind(
        VideoMetadata meta,
        List<(int FrameIndex, double TimestampSeconds)> frameMetas,
        List<FramePose> poses,
        IReadOnlyList<AudioOnset> coarseOnsets,
        List<BallDetection> rawBalls,
        int width,
        int height,
        CameraModel? camera)
    {
        var duration = frameMetas.Count > 0 ? frameMetas[^1].TimestampSeconds : meta.DurationSeconds;
        var ballPoints = rawBalls
            .GroupBy(b => b.FrameIndex)
            .Select(g => g.OrderByDescending(x => x.Confidence).First())
            .Select(b => new BallPoint(b.FrameIndex, b.TimestampSeconds, b.X, b.Y, b.Confidence))
            .OrderBy(b => b.TimestampSeconds)
            .ToList();

        // First reuse ServeCandidateScorer (Stage 1) directly on this clip's pose + audio + ball detections.
        var cands = ServeCandidateScorer.ProposeCandidates(poses, [], coarseOnsets, Math.Max(duration, 1.0));
        ConfirmedServeCandidate? bestConfirmed = null;
        foreach (var cand in cands)
        {
            var conf = ServeCandidateScorer.ConfirmCandidate(cand, ballPoints, poses, coarseOnsets, width, height, duration);
            if (conf is not null && (bestConfirmed is null || conf.Confidence > bestConfirmed.Confidence))
                bestConfirmed = conf;
        }

        if (bestConfirmed is not null)
        {
            var confirmedEnd = bestConfirmed.ServerEnd;
            var confirmedContact = bestConfirmed.ContactSeconds;

            // Verify server end against calibrated 3D baseline poses when ConfirmCandidate lacked pose support
            // (prevents stray far-court balls/clutter from flipping a near-baseline serve to Far).
            if (!bestConfirmed.HasPoseSupport && camera is not null && poses.Count > 0)
            {
                double nearMax = -1, nearPeakT = confirmedContact;
                double farMax = -1, farPeakT = confirmedContact;
                foreach (var fp in poses)
                {
                    foreach (var p in fp.People)
                    {
                        if (p.Score < 0.20) continue;
                        var fw = camera.UnprojectToPlaneZ(p.CenterX, p.FootY(), 0.0);
                        if (fw is not { } g || Math.Abs(g.Y) > 6.5) continue;
                        var raise = p.ArmRaiseRatio();
                        if (!double.IsFinite(raise)) continue;
                        if (g.X >= -3.0 && g.X <= 4.0 && raise > nearMax)
                        {
                            nearMax = raise;
                            nearPeakT = fp.TimestampSeconds;
                        }
                        else if (g.X >= 19.5 && g.X <= 28.0 && raise > farMax)
                        {
                            farMax = raise;
                            farPeakT = fp.TimestampSeconds;
                        }
                    }
                }

                if (confirmedEnd == DetectedCourtEnd.Far && nearMax >= 0.15 && farMax < 0.10)
                {
                    confirmedEnd = DetectedCourtEnd.Near;
                    if (Math.Abs(confirmedContact - nearPeakT) > 0.55)
                        confirmedContact = nearPeakT;
                }
                else if (confirmedEnd == DetectedCourtEnd.Near && farMax >= 0.15 && nearMax < 0.10)
                {
                    confirmedEnd = DetectedCourtEnd.Far;
                    if (Math.Abs(confirmedContact - farPeakT) > 0.55)
                        confirmedContact = farPeakT;
                }
            }

            return new DetectedServe(
                StartSeconds: bestConfirmed.StartSeconds,
                ContactSeconds: confirmedContact,
                EndSeconds: bestConfirmed.EndSeconds,
                ServerEnd: FromDetectedEnd(confirmedEnd),
                ServeNumber: ServeNumber.Unknown,
                Confidence: bestConfirmed.Confidence);
        }

        // Single-serve clip fallback: score candidates + strong audio onsets by actual post-contact ball detections
        // so an early noise spike with zero ball motion (e.g. far-end serve) never hijacks the serve window.
        var fallbackContact = duration * 0.40;
        var fallbackEnd = DetectedCourtEnd.Unknown;
        var probeList = new List<(double T, DetectedCourtEnd End, double Prior)>();
        foreach (var c in cands)
            probeList.Add((c.ApproxContactSeconds, c.EndHint, c.PriorScore));
        foreach (var o in coarseOnsets)
        {
            if (o.TimestampSeconds >= 0.30 && o.TimestampSeconds <= duration - 0.35)
                probeList.Add((o.TimestampSeconds, DetectedCourtEnd.Unknown, Math.Min(o.LocalSnr * 0.15, 2.0)));
        }

        if (probeList.Count > 0)
        {
            var bestFallbackScore = double.NegativeInfinity;
            foreach (var (tProbe, endProbe, prior) in probeList)
            {
                var postBalls = ballPoints.Count(b => b.TimestampSeconds >= tProbe - 0.05 && b.TimestampSeconds <= tProbe + 1.0);
                var sc = prior + Math.Min(postBalls, 15) * 0.6;
                if (sc > bestFallbackScore)
                {
                    bestFallbackScore = sc;
                    fallbackContact = tProbe;
                    fallbackEnd = endProbe;
                }
            }
        }

        // Infer Near vs Far from which end has a player raising their arm in the clip.
        if (fallbackEnd == DetectedCourtEnd.Unknown && camera is not null && poses.Count > 0)
        {
            double nearMax = -1, farMax = -1;
            foreach (var fp in poses)
            {
                foreach (var p in fp.People)
                {
                    if (p.Score < 0.2) continue;
                    var fw = camera.UnprojectToPlaneZ(p.CenterX, p.FootY(), 0.0);
                    if (fw is not { } g) continue;
                    var raise = p.ArmRaiseRatio();
                    if (!double.IsFinite(raise)) continue;
                    if (g.X <= 4.0 && raise > nearMax) nearMax = raise;
                    else if (g.X >= 19.5 && raise > farMax) farMax = raise;
                }
            }
            if (nearMax > 0.10 || farMax > 0.10)
                fallbackEnd = nearMax >= farMax ? DetectedCourtEnd.Near : DetectedCourtEnd.Far;
        }

        return new DetectedServe(
            StartSeconds: 0.0,
            ContactSeconds: fallbackContact,
            EndSeconds: duration,
            ServerEnd: FromDetectedEnd(fallbackEnd),
            ServeNumber: ServeNumber.Unknown,
            Confidence: 0.5);
    }

    private static List<TrackedBallPoint> ToTrackedPoints(IReadOnlyList<BallDetection> dets) =>
        dets.Select(d => new TrackedBallPoint(d.FrameIndex, d.TimestampSeconds, d.X, d.Y, d.Confidence, d.StreakAngleRad)).ToList();

    private static List<BallDetection> MergePreferringPass2(List<BallDetection> pass1, List<BallDetection> pass2)
    {
        var p2Frames = pass2.Select(d => d.FrameIndex).ToHashSet();
        var merged = new List<BallDetection>(pass1.Count + pass2.Count);
        foreach (var d in pass1)
        {
            if (!p2Frames.Contains(d.FrameIndex))
                merged.Add(d);
        }
        merged.AddRange(pass2);
        return merged;
    }

    private static List<(int FrameIndex, double TimestampSeconds, CameraModel? Camera)> BuildPerFrameCameras(
        List<(int FrameIndex, double TimestampSeconds)> allFrames,
        List<VideoFrame> sampledFrames,
        CourtSequenceCalibration seqCal)
    {
        var validSamples = new List<(double T, CameraModel Cam)>();
        for (var i = 0; i < Math.Min(sampledFrames.Count, seqCal.FrameCalibrations.Count); i++)
        {
            if (seqCal.FrameCalibrations[i].IsValid && seqCal.FrameCalibrations[i].Camera is { } cam)
                validSamples.Add((sampledFrames[i].TimestampSeconds, cam));
        }

        var result = new List<(int, double, CameraModel?)>(allFrames.Count);
        foreach (var (fi, t) in allFrames)
        {
            CameraModel? nearest = null;
            var bestDt = double.PositiveInfinity;
            foreach (var (st, cam) in validSamples)
            {
                var dt = Math.Abs(st - t);
                if (dt < bestDt)
                {
                    bestDt = dt;
                    nearest = cam;
                }
            }
            result.Add((fi, t, nearest));
        }
        return result;
    }

    private static CameraModel? PickRepresentativeCamera(CourtSequenceCalibration seqCal)
    {
        var valid = seqCal.FrameCalibrations
            .Where(f => f.IsValid && f.Camera is not null)
            .OrderBy(f => f.GroundResidualPx)
            .ToList();
        return valid.Count > 0 ? valid[valid.Count / 2].Camera : null;
    }

    private static CameraModel? LookupCameraAt(
        List<(int FrameIndex, double TimestampSeconds, CameraModel? Camera)> frameCameras,
        double targetSeconds)
    {
        CameraModel? best = null;
        var bestDt = double.PositiveInfinity;
        foreach (var (_, t, cam) in frameCameras)
        {
            if (cam is null) continue;
            var dt = Math.Abs(t - targetSeconds);
            if (dt < bestDt)
            {
                bestDt = dt;
                best = cam;
            }
        }
        return best;
    }

    private static DetectedCourtEnd ToDetectedEnd(CourtEnd end) => end switch
    {
        CourtEnd.Near => DetectedCourtEnd.Near,
        CourtEnd.Far => DetectedCourtEnd.Far,
        _ => DetectedCourtEnd.Unknown
    };

    private static CourtEnd FromDetectedEnd(DetectedCourtEnd end) => end switch
    {
        DetectedCourtEnd.Near => CourtEnd.Near,
        DetectedCourtEnd.Far => CourtEnd.Far,
        _ => CourtEnd.Unknown
    };
}
