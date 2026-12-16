using ServeLab.Core.Calibration;
using ServeLab.Core.Detection;
using ServeLab.Core.Physics;

namespace ServeLab.Core.Tracking;

public readonly record struct TrackedBallPoint(
    int FrameIndex,
    double TimestampSeconds,
    double X,
    double Y,
    double Confidence,
    double? StreakAngleRad = null,
    double? SmoothedX = null,
    double? SmoothedY = null);

public sealed record Pass2CropWindow(
    int StartFrameOffset,
    int EndFrameOffsetExclusive,
    NormalizedRect CropRegion);

public sealed record TrackedServeTrajectory(
    IReadOnlyList<TrackedBallPoint> TossPoints,
    IReadOnlyList<TrackedBallPoint> FlightPoints,
    IReadOnlyList<TrackedBallPoint> PostBouncePoints,
    double? LastTossSeconds,
    double? FirstFlightSeconds,
    double VisualContactSeconds,
    PixelPoint? ContactPixel,
    double? LastPreBounceSeconds,
    double? FirstPostBounceSeconds,
    double? VisualBounceSeconds,
    PixelPoint? BouncePixel,
    Vec3? BounceWorldOnGround,
    double? BounceFromNetMeters,
    double? BounceFromCentreMeters,
    bool NetFaultLikely,
    double FlightCoverage,
    IReadOnlyList<int> MissingFlightFrameIndices);

/// <summary>
/// Pure C# multi-candidate Kalman ball tracker, static-clutter rejector, contact-bracket estimator,
/// and sub-frame V-reversal bounce detector (HANDOFF.md section 3 step 5).
/// </summary>
public static class BallTracker
{
    public static TrackedServeTrajectory TrackServe(
        IReadOnlyList<TrackedBallPoint> rawCandidates,
        IReadOnlyList<(int FrameIndex, double TimestampSeconds)> windowFrames,
        int frameWidth,
        int frameHeight,
        double approxContactSeconds,
        DetectedCourtEnd serverEnd,
        CameraModel? camera = null)
    {
        if (rawCandidates.Count == 0 || windowFrames.Count == 0)
            return Empty(approxContactSeconds);

        var diag = double.Hypot(frameWidth, frameHeight);
        var clean = FilterStaticClutter(rawCandidates, diag);
        if (clean.Count == 0)
            return Empty(approxContactSeconds);

        // Group candidates by frame index sorted in time.
        var byFrame = clean
            .GroupBy(c => c.FrameIndex)
            .OrderBy(g => g.First().TimestampSeconds)
            .Select(g => (
                FrameIndex: g.Key,
                Timestamp: g.First().TimestampSeconds,
                Cands: g.OrderByDescending(x => x.Confidence).ToList()))
            .ToList();

        // 1. Build piecewise-smooth Kalman tracklets across the serve window.
        var tracklets = BuildKalmanTracklets(byFrame, diag);
        if (tracklets.Count == 0)
            return Empty(approxContactSeconds);

        // 2. Select the primary post-contact serve flight chain around approxContactSeconds.
        var flightChain = SelectServeFlightChain(
            tracklets, approxContactSeconds, serverEnd, frameWidth, frameHeight, diag, camera);

        if (flightChain.Count < 2)
            return Empty(approxContactSeconds);

        // 3. Trim any leading toss points smoothly linked onto the front of the flight chain (sharp contact kink).
        var (trimmedTossLead, postContactChain) = SplitLeadingContactKink(
            flightChain, approxContactSeconds, serverEnd, frameHeight, diag);

        // Trim a single isolated pre-contact toss orphan left across a >75 ms gap ahead of steep/fast flight.
        if (postContactChain.Count >= 5)
        {
            var dt01 = postContactChain[1].TimestampSeconds - postContactChain[0].TimestampSeconds;
            var dt12 = postContactChain[2].TimestampSeconds - postContactChain[1].TimestampSeconds;
            if (dt01 > 0.075 && dt12 is > 1e-4 and <= 0.05)
            {
                var vx01 = (postContactChain[1].X - postContactChain[0].X) / dt01;
                var vy01 = (postContactChain[1].Y - postContactChain[0].Y) / dt01;
                var vx12 = (postContactChain[2].X - postContactChain[1].X) / dt12;
                var vy12 = (postContactChain[2].Y - postContactChain[1].Y) / dt12;
                var spd01 = double.Hypot(vx01, vy01);
                var spd12 = double.Hypot(vx12, vy12);
                var slowOrVerticalOrphan =
                    (vy12 > frameHeight * 0.15 && Math.Abs(vy01) < vy12 * 0.35) ||
                    (spd12 > diag * 0.45 && spd01 < spd12 * 0.50);
                if (slowOrVerticalOrphan)
                {
                    trimmedTossLead = [.. trimmedTossLead, postContactChain[0]];
                    postContactChain = postContactChain.Skip(1).ToList();
                }
            }
        }

        // 4. Detect the exact bounce split (sharp upward V-reversal / net hit) inside the post-contact chain.
        var (trimmedFlight, postBounceRaw, bounceInfo) = SplitAtBounce(
            postContactChain, serverEnd, frameWidth, frameHeight, diag, camera);

        // Drop isolated 1-frame detector glitches inside pre-bounce flight before smoothing & physics fit.
        trimmedFlight = FilterSingleFrameGlitches(trimmedFlight, frameHeight);

        // 5. Find the toss tracklet preceding the first flight point.
        var firstFlight = trimmedFlight[0];
        var tossPoints = CollectTossPoints(
            clean, trimmedTossLead, firstFlight, serverEnd, frameWidth, frameHeight, diag);

        // 6. Smooth the flight track with a variable-dt 2D constant-acceleration Kalman filter.
        var smoothedFlight = SmoothWithKalman2D(trimmedFlight, diag);
        var smoothedPost = postBounceRaw.Count >= 2 ? SmoothWithKalman2D(postBounceRaw, diag) : postBounceRaw;

        // 6b. A missed early flight can leave an outgoing ball, a glitch or a still ball at the end of the toss: drop
        // such points so they never bound the racket impact (contact audit 18 Dec 2026, serve-055/063/067/071).
        tossPoints = DropImplausibleTossTail(tossPoints, smoothedFlight);

        // 7. Compute contact bracket [LastTossSeconds, FirstFlightSeconds] and sub-frame contact estimate.
        double? lastTossSec = tossPoints.Count > 0 ? tossPoints[^1].TimestampSeconds : null;
        var firstFlightSec = smoothedFlight[0].TimestampSeconds;
        var (visualContactSec, contactPx) = EstimateVisualContact(
            tossPoints, smoothedFlight, approxContactSeconds, frameWidth, frameHeight);

        // 8. Recompute sub-frame bounce intersection on smoothed pre/post curves + ground-plane unprojection.
        var (lastPreBounceSec, firstPostBounceSec, visualBounceSec, bouncePx, bounceWorld, bounceFromNet, bounceFromCentre, netFaultLikely) =
            RefineBounceAndProject(smoothedFlight, smoothedPost, bounceInfo, serverEnd, camera);

        // 9. Compute flight coverage and missing frame indices between contact and bounce for Pass-2 crop recovery.
        var flightEndSec = visualBounceSec ?? smoothedFlight[^1].TimestampSeconds;
        var expectedFlightFrames = windowFrames
            .Where(f => f.TimestampSeconds >= firstFlightSec - 1e-4 && f.TimestampSeconds <= flightEndSec + 1e-4)
            .ToList();
        var presentSet = smoothedFlight.Select(p => p.FrameIndex).ToHashSet();
        var missingFrames = expectedFlightFrames
            .Where(f => !presentSet.Contains(f.FrameIndex))
            .Select(f => f.FrameIndex)
            .ToList();
        var coverage = expectedFlightFrames.Count > 0
            ? Math.Clamp((double)(expectedFlightFrames.Count - missingFrames.Count) / expectedFlightFrames.Count, 0.0, 1.0)
            : 0.0;

        return new TrackedServeTrajectory(
            TossPoints: tossPoints,
            FlightPoints: smoothedFlight,
            PostBouncePoints: smoothedPost,
            LastTossSeconds: lastTossSec,
            FirstFlightSeconds: firstFlightSec,
            VisualContactSeconds: visualContactSec,
            ContactPixel: contactPx,
            LastPreBounceSeconds: lastPreBounceSec,
            FirstPostBounceSeconds: firstPostBounceSec,
            VisualBounceSeconds: visualBounceSec,
            BouncePixel: bouncePx,
            BounceWorldOnGround: bounceWorld,
            BounceFromNetMeters: bounceFromNet,
            BounceFromCentreMeters: bounceFromCentre,
            NetFaultLikely: netFaultLikely,
            FlightCoverage: coverage,
            MissingFlightFrameIndices: missingFrames);
    }

    /// <summary>
    /// Builds Pass-2 crop windows around predicted ball positions for missing flight frames or 4K refinement
    /// (HANDOFF.md section 3 steps 1 & 5). Each crop window shares a single fixed NormalizedRect across
    /// its 3-6 frame span so WASB's temporal background remains completely static.
    /// </summary>
    public static IReadOnlyList<Pass2CropWindow> BuildPass2CropWindows(
        TrackedServeTrajectory pass1,
        IReadOnlyList<(int FrameIndex, double TimestampSeconds)> windowFrames,
        int frameWidth,
        int frameHeight,
        bool forceFullFlightForHighRes = false)
    {
        if (pass1.FlightPoints.Count < 3 || windowFrames.Count < 3)
            return [];

        var targetOffsets = new List<int>();
        var frameIdxToOffset = new Dictionary<int, int>(windowFrames.Count);
        for (var i = 0; i < windowFrames.Count; i++)
            frameIdxToOffset[windowFrames[i].FrameIndex] = i;

        if (forceFullFlightForHighRes)
        {
            var tLo = (pass1.LastTossSeconds ?? (pass1.VisualContactSeconds - 0.08));
            var tHi = (pass1.VisualBounceSeconds ?? (pass1.FlightPoints[^1].TimestampSeconds + 0.35)) + 0.12;
            for (var i = 0; i < windowFrames.Count; i++)
            {
                var t = windowFrames[i].TimestampSeconds;
                if (t >= tLo && t <= tHi)
                    targetOffsets.Add(i);
            }
        }
        else
        {
            var added = new HashSet<int>();
            foreach (var missingIdx in pass1.MissingFlightFrameIndices)
            {
                if (frameIdxToOffset.TryGetValue(missingIdx, out var off) && added.Add(off))
                    targetOffsets.Add(off);
            }

            // If no bounce was found in Pass 1 (common on elevated/distant cameras where the ball shrinks near the far box),
            // project forward along the flight track for +0.48 s to recover the bounce with zoomed-in WASB crops!
            if (!pass1.VisualBounceSeconds.HasValue)
            {
                var tEnd = pass1.FlightPoints[^1].TimestampSeconds;
                for (var i = 0; i < windowFrames.Count; i++)
                {
                    var t = windowFrames[i].TimestampSeconds;
                    if (t > tEnd + 0.004 && t <= tEnd + 0.48 && added.Add(i))
                        targetOffsets.Add(i);
                }
            }

            // If contact had no toss anchor, look back 0.14 s before firstFlight to recover blurred post-contact frames.
            if (pass1.TossPoints.Count == 0)
            {
                var tStart = pass1.FlightPoints[0].TimestampSeconds;
                for (var i = 0; i < windowFrames.Count; i++)
                {
                    var t = windowFrames[i].TimestampSeconds;
                    if (t >= tStart - 0.14 && t < tStart - 0.004 && added.Add(i))
                        targetOffsets.Add(i);
                }
            }
        }

        if (targetOffsets.Count == 0)
            return [];

        targetOffsets.Sort();
        var cropW = frameWidth >= 2560 ? 0.24 : 0.36;
        var cropH = cropW; // Preserve 16:9 aspect ratio in normalized coords

        // Group adjacent target offsets into short spans of up to 6 frames (always at least 3 frames for WASB).
        var windows = new List<Pass2CropWindow>();
        var iStart = 0;
        var tFlightFirst = pass1.FlightPoints[0].TimestampSeconds;
        var tFlightLast = pass1.FlightPoints[^1].TimestampSeconds;
        while (iStart < targetOffsets.Count && windows.Count < 10)
        {
            var lo = Math.Max(0, targetOffsets[iStart] - 1);
            var hi = Math.Min(windowFrames.Count, targetOffsets[iStart] + 2);
            var j = iStart + 1;
            while (j < targetOffsets.Count && targetOffsets[j] - lo < 6)
            {
                hi = Math.Min(windowFrames.Count, Math.Max(hi, targetOffsets[j] + 2));
                j++;
            }

            if (hi - lo < 3)
            {
                if (lo > 0) lo--;
                if (hi - lo < 3 && hi < windowFrames.Count) hi++;
            }

            // Predict ball positions across [lo, hi) using linear extrapolation outside [tFlightFirst, tFlightLast]
            // so forward bounce extension doesn't curl backward.
            double minU = double.PositiveInfinity, maxU = double.NegativeInfinity;
            double minV = double.PositiveInfinity, maxV = double.NegativeInfinity;
            for (var k = lo; k < hi; k++)
            {
                var tk = windowFrames[k].TimestampSeconds;
                var pred = tk < tFlightFirst || tk > tFlightLast
                    ? PredictLinearAt(pass1.FlightPoints, tk)
                    : PredictPositionAt(pass1.FlightPoints, tk);
                if (pred is { } p)
                {
                    var cu = Math.Clamp(p.U, 0.0, frameWidth - 1);
                    var cv = Math.Clamp(p.V, 0.0, frameHeight - 1);
                    if (cu < minU) minU = cu;
                    if (cu > maxU) maxU = cu;
                    if (cv < minV) minV = cv;
                    if (cv > maxV) maxV = cv;
                }
            }

            if (double.IsFinite(minU))
            {
                var spanW = Math.Max(cropW, (maxU - minU) / frameWidth + 0.14);
                var spanH = Math.Max(cropH, (maxV - minV) / frameHeight + 0.14);
                var side = Math.Clamp(Math.Max(spanW, spanH), 0.18, 0.65);
                var cx = 0.5 * (minU + maxU) / frameWidth;
                var cy = 0.5 * (minV + maxV) / frameHeight;
                var x0 = Math.Clamp(cx - side * 0.5, 0.0, 1.0 - side);
                var y0 = Math.Clamp(cy - side * 0.5, 0.0, 1.0 - side);
                windows.Add(new Pass2CropWindow(lo, hi, new NormalizedRect(x0, y0, side, side)));
            }

            iStart = j;
        }

        return windows;
    }

    private static TrackedServeTrajectory Empty(double approxContactSeconds) =>
        new([], [], [], null, null, approxContactSeconds, null, null, null, null, null, null, null, null, false, 0.0, []);

    /// <summary>
    /// Removes motionless background balls (baskets, stray balls lying along the net/fence).
    /// Any cluster staying within ~5.8 px@720p across >= 6 frames spanning >= 0.50 s is static clutter
    /// (protects even slow far-end toss apexes, which move significantly within 0.50 s).
    /// </summary>
    private static List<TrackedBallPoint> FilterStaticClutter(
        IReadOnlyList<TrackedBallPoint> raw,
        double diag)
    {
        var radPx = Math.Max(4.0, diag * 0.0040);
        var radSq = radPx * radPx;
        var clusters = new List<(double SumX, double SumY, int Count, double MinT, double MaxT, List<int> Indices)>();

        for (var i = 0; i < raw.Count; i++)
        {
            var p = raw[i];
            var matched = -1;
            for (var c = 0; c < clusters.Count; c++)
            {
                var mx = clusters[c].SumX / clusters[c].Count;
                var my = clusters[c].SumY / clusters[c].Count;
                var dx = p.X - mx;
                var dy = p.Y - my;
                if (dx * dx + dy * dy <= radSq)
                {
                    matched = c;
                    break;
                }
            }

            if (matched >= 0)
            {
                var cl = clusters[matched];
                cl.Indices.Add(i);
                clusters[matched] = (
                    cl.SumX + p.X,
                    cl.SumY + p.Y,
                    cl.Count + 1,
                    Math.Min(cl.MinT, p.TimestampSeconds),
                    Math.Max(cl.MaxT, p.TimestampSeconds),
                    cl.Indices);
            }
            else
            {
                clusters.Add((p.X, p.Y, 1, p.TimestampSeconds, p.TimestampSeconds, [i]));
            }
        }

        var blocked = new bool[raw.Count];
        foreach (var cl in clusters)
        {
            if (cl.Count >= 6 && cl.MaxT - cl.MinT >= 0.50)
            {
                foreach (var idx in cl.Indices)
                    blocked[idx] = true;
            }
        }

        var clean = new List<TrackedBallPoint>(raw.Count);
        for (var i = 0; i < raw.Count; i++)
        {
            if (!blocked[i])
                clean.Add(raw[i]);
        }

        return clean;
    }

    private sealed class ActiveTracklet
    {
        public List<TrackedBallPoint> Points { get; } = [];
        public double X, Y, Vx, Vy, Ax, Ay;
        public double LastT;

        public (double PredX, double PredY) Predict(double t)
        {
            var dt = t - LastT;
            return (X + Vx * dt + 0.5 * Ax * dt * dt, Y + Vy * dt + 0.5 * Ay * dt * dt);
        }

        public void AddPoint(TrackedBallPoint pt)
        {
            if (Points.Count == 0)
            {
                X = pt.X; Y = pt.Y; Vx = 0; Vy = 0; Ax = 0; Ay = 0;
            }
            else
            {
                var prev = Points[^1];
                var dt = pt.TimestampSeconds - prev.TimestampSeconds;
                if (dt > 1e-4)
                {
                    var newVx = (pt.X - prev.X) / dt;
                    var newVy = (pt.Y - prev.Y) / dt;
                    if (Points.Count >= 2)
                    {
                        var rawAx = (newVx - Vx) / dt;
                        var rawAy = (newVy - Vy) / dt;
                        Ax = 0.55 * Ax + 0.45 * Math.Clamp(rawAx, -6000.0, 6000.0);
                        Ay = 0.55 * Ay + 0.45 * Math.Clamp(rawAy, -6000.0, 6000.0);
                    }
                    Vx = Points.Count == 1 ? newVx : 0.35 * Vx + 0.65 * newVx;
                    Vy = Points.Count == 1 ? newVy : 0.35 * Vy + 0.65 * newVy;
                }
                X = pt.X;
                Y = pt.Y;
            }
            LastT = pt.TimestampSeconds;
            Points.Add(pt);
        }
    }

    private static List<List<TrackedBallPoint>> BuildKalmanTracklets(
        List<(int FrameIndex, double Timestamp, List<TrackedBallPoint> Cands)> byFrame,
        double diag)
    {
        var active = new List<ActiveTracklet>();
        var finished = new List<List<TrackedBallPoint>>();
        const double maxGapSec = 0.16;
        var baseGate = diag * 0.055;       // ~80 px at 720p for fast serves with 1-frame initial jump
        var maxStepFirst = diag * 0.145;   // Fast 200 km/h serve can move ~180 px in 33 ms near camera

        foreach (var (_, t, cands) in byFrame)
        {
            // Retire stale tracklets.
            for (var i = active.Count - 1; i >= 0; i--)
            {
                if (t - active[i].LastT > maxGapSec)
                {
                    finished.Add(active[i].Points);
                    active.RemoveAt(i);
                }
            }

            // Greedy best-match assignment between active tracklets and current-frame candidates.
            var pairs = new List<(int TIdx, int CIdx, double Cost)>();
            for (var ti = 0; ti < active.Count; ti++)
            {
                var tr = active[ti];
                var dt = t - tr.LastT;
                if (dt <= 1e-4) continue;
                var (px, py) = tr.Predict(t);
                var speed = double.Hypot(tr.Vx, tr.Vy);
                var gate = tr.Points.Count == 1
                    ? Math.Min(maxStepFirst, Math.Max(baseGate, diag * 0.14 * (dt / 0.034)))
                    : Math.Min(diag * 0.16, Math.Max(diag * 0.025, baseGate * (0.45 + 6.0 * dt) + speed * dt * 0.38));

                for (var ci = 0; ci < cands.Count; ci++)
                {
                    var c = cands[ci];
                    var dist = double.Hypot(c.X - px, c.Y - py);
                    if (dist > gate) continue;

                    // Bonus if motion-blur streak angle aligns with predicted travel direction.
                    var cost = dist;
                    if (c.StreakAngleRad.HasValue && speed > diag * 0.15)
                    {
                        var travelAngle = Math.Atan2(tr.Vy, tr.Vx);
                        var diff = Math.Abs(Math.Sin(c.StreakAngleRad.Value - travelAngle));
                        cost += diff * diag * 0.015;
                    }
                    pairs.Add((ti, ci, cost));
                }
            }

            pairs.Sort((a, b) => a.Cost.CompareTo(b.Cost));
            var usedT = new HashSet<int>();
            var usedC = new HashSet<int>();

            foreach (var (ti, ci, _) in pairs)
            {
                if (!usedT.Add(ti) || !usedC.Add(ci)) continue;
                active[ti].AddPoint(cands[ci]);
            }

            // Spawn new tracklets for unmatched candidates.
            for (var ci = 0; ci < cands.Count; ci++)
            {
                if (usedC.Contains(ci)) continue;
                var tr = new ActiveTracklet();
                tr.AddPoint(cands[ci]);
                active.Add(tr);
            }
        }

        foreach (var tr in active)
            finished.Add(tr.Points);

        return finished.Where(t => t.Count >= 2).OrderBy(t => t[0].TimestampSeconds).ToList();
    }

    private static List<TrackedBallPoint> SelectServeFlightChain(
        List<List<TrackedBallPoint>> tracklets,
        double approxContactSeconds,
        DetectedCourtEnd serverEnd,
        int frameWidth,
        int frameHeight,
        double diag,
        CameraModel? camera)
    {
        // Score each tracklet as the primary post-contact serve flight segment.
        List<TrackedBallPoint>? best = null;
        var bestScore = double.NegativeInfinity;

        foreach (var tr in tracklets)
        {
            var t0 = tr[0].TimestampSeconds;
            var t1 = tr[^1].TimestampSeconds;
            var dur = t1 - t0;
            if (tr.Count < 3 || dur < 0.06)
                continue;

            // Must overlap the post-contact serve flight window [approxContact - 0.15 .. approxContact + 1.1].
            var overlapLo = Math.Max(t0, approxContactSeconds - 0.10);
            var overlapHi = Math.Min(t1, approxContactSeconds + 1.15);
            if (overlapHi - overlapLo < 0.06)
                continue;

            var postPts = tr.Where(p => p.TimestampSeconds >= approxContactSeconds - 0.12 &&
                                        p.TimestampSeconds <= approxContactSeconds + 1.25).ToList();
            if (postPts.Count < 3)
                continue;

            var netDisp = double.Hypot(postPts[^1].X - postPts[0].X, postPts[^1].Y - postPts[0].Y);
            var totalPath = 0.0;
            for (var i = 1; i < postPts.Count; i++)
                totalPath += double.Hypot(postPts[i].X - postPts[i - 1].X, postPts[i].Y - postPts[i - 1].Y);

            var avgSpeedNorm = totalPath / Math.Max(0.05, postPts[^1].TimestampSeconds - postPts[0].TimestampSeconds) / diag;
            if (avgSpeedNorm < 0.08)
                continue;

            // Direction check: serves move downward on screen from contact height (~2.5 m) toward bounce on court (Z=0).
            // Check over the first ~0.40 s of post-contact points so a return shot flying upward is rejected.
            var midIdx = 1;
            while (midIdx + 1 < postPts.Count && postPts[midIdx].TimestampSeconds - postPts[0].TimestampSeconds < 0.35)
                midIdx++;
            var dyDown = (postPts[midIdx].Y - postPts[0].Y) / frameHeight;
            var dyTotal = (postPts[^1].Y - postPts[0].Y) / frameHeight;
            if (dyDown < -0.04 && dyTotal < -0.06)
                continue; // Upward-flying return shot or lob, not a serve

            var startDelta = postPts[0].TimestampSeconds - approxContactSeconds;
            var startProximity = Math.Abs(startDelta);

            var score = Math.Min(postPts.Count, 12) * 1.15
                        + Math.Min(avgSpeedNorm, 1.2) * 5.0
                        + Math.Min(netDisp / diag, 0.5) * 6.0
                        + (dyDown > 0.02 ? 4.5 : -3.0)
                        - startProximity * 5.5
                        - (startDelta > 0.35 ? (startDelta - 0.35) * 10.0 : 0.0)
                        + postPts.Average(p => p.Confidence) * 2.0;

            // Bonus when projected end moves into the expected receiving half of the court.
            if (camera is not null)
            {
                var pEnd = postPts[^1];
                var gEnd = camera.UnprojectToPlaneZ(pEnd.X, pEnd.Y, 0.0);
                if (gEnd is { } g)
                {
                    if (serverEnd == DetectedCourtEnd.Near && g.X >= 9.0 && g.X <= 28.0) score += 2.5;
                    else if (serverEnd == DetectedCourtEnd.Far && g.X >= -4.0 && g.X <= 14.0) score += 2.5;
                }
            }

            if (score > bestScore)
            {
                bestScore = score;
                best = tr;
            }
        }

        if (best is null)
            return [];

        // If the serve flight broke across a bounce or 1-3 frame occlusion gap into a continuation tracklet,
        // stitch the immediate post-bounce continuation tracklet so bounce V-intersection can see both sides!
        var chain = new List<TrackedBallPoint>(best);
        var last = chain[^1];
        var stitchScaleH = frameHeight / 720.0;
        var hasTailVel = false;
        double tailVx = 0.0, tailVy = 0.0;
        if (chain.Count >= 3)
        {
            var prevRef = chain[Math.Max(0, chain.Count - 3)];
            var dtTail = last.TimestampSeconds - prevRef.TimestampSeconds;
            if (dtTail >= 0.015)
            {
                tailVx = (last.X - prevRef.X) / dtTail;
                tailVy = (last.Y - prevRef.Y) / dtTail;
                hasTailVel = true;
            }
        }
        List<TrackedBallPoint>? continuation = null;
        var bestContDist = double.PositiveInfinity;

        foreach (var other in tracklets)
        {
            if (ReferenceEquals(other, best) || other.Count < 2) continue;
            // Allow a continuation tracklet that branched from a secondary peak 1-2 frames before `last`
            // (<= 0.06 s overlap) and then carried the rest of the serve after `last`.
            var tail = other;
            if (other[0].TimestampSeconds <= last.TimestampSeconds + 0.005)
            {
                if (last.TimestampSeconds - other[0].TimestampSeconds > 0.06 ||
                    other[^1].TimestampSeconds <= last.TimestampSeconds + 0.05)
                    continue;
                tail = other.Where(p => p.TimestampSeconds > last.TimestampSeconds + 0.005).ToList();
                if (tail.Count < 2) continue;
            }
            var dt = tail[0].TimestampSeconds - last.TimestampSeconds;
            if (dt <= 0.005 || dt > 0.34) continue;
            if (tail[0].TimestampSeconds > approxContactSeconds + 1.60) continue;

            var d = double.Hypot(tail[0].X - last.X, tail[0].Y - last.Y);
            if (d >= diag * 0.22 || d >= bestContDist) continue;

            // Only guard distant jumps (>80 px) against static sideline clutter or lateral teleports off the flight line.
            if (d > 80.0 * stitchScaleH)
            {
                var otherSpan = double.Hypot(tail[^1].X - tail[0].X, tail[^1].Y - tail[0].Y);
                if (otherSpan < 5.0 * stitchScaleH) continue;
                if (hasTailVel)
                {
                    var predX = last.X + tailVx * dt;
                    var maxLatErr = Math.Max(90.0 * stitchScaleH, Math.Abs(tailVx) * dt * 0.65 + 45.0 * stitchScaleH);
                    if (Math.Abs(tail[0].X - predX) > maxLatErr) continue;
                }
            }

            bestContDist = d;
            continuation = tail;
        }

        if (continuation is not null)
            chain.AddRange(continuation);

        return chain;
    }

    private readonly record struct BounceSplitInfo(
        int SplitIndex,
        bool FoundReversal,
        bool IsNetHitLikely);

    /// <summary>
    /// Detects the bounce along the post-contact trajectory using the unmistakable upward V-reversal
    /// in image Y (vy jumps sharply negative when vertical velocity vz flips from downward to upward).
    /// </summary>
    private static (List<TrackedBallPoint> Flight, List<TrackedBallPoint> PostBounce, BounceSplitInfo Info) SplitAtBounce(
        List<TrackedBallPoint> chain,
        DetectedCourtEnd serverEnd,
        int frameWidth,
        int frameHeight,
        double diag,
        CameraModel? camera)
    {
        if (chain.Count < 5)
            return (chain, [], new BounceSplitInfo(chain.Count - 1, false, false));

        var candidates = new List<(int Index, double Time, double Score, bool IsNetHit)>();

        // Require at least 3 flight points before the bounce and 2 post-bounce points after it.
        var tStart = chain[0].TimestampSeconds;
        for (var i = 2; i < chain.Count - 2; i++)
        {
            var pt = chain[i];
            var elapsed = pt.TimestampSeconds - tStart;
            if (elapsed < 0.18 || elapsed > 1.35)
                continue;

            // Compute local incoming (pre) and outgoing (post) velocities over a frame-rate-independent ~60 ms window
            // (2 frames at 30 fps, ~4 frames at 59/60 fps) so 59 fps velocity noise doesn't trigger or hide bounces.
            var iPrev = i - 1;
            while (iPrev > 0 && pt.TimestampSeconds - chain[iPrev].TimestampSeconds < 0.055)
                iPrev--;
            var iNext = i + 1;
            while (iNext < chain.Count - 1 && chain[iNext].TimestampSeconds - pt.TimestampSeconds < 0.055)
                iNext++;
            var dtPre = pt.TimestampSeconds - chain[iPrev].TimestampSeconds;
            var dtPost = chain[iNext].TimestampSeconds - pt.TimestampSeconds;
            if (dtPre < 0.01 || dtPost < 0.01)
                continue;

            var vyPre = (pt.Y - chain[iPrev].Y) / dtPre;
            var vyPost = (chain[iNext].Y - pt.Y) / dtPost;
            var vxPre = (pt.X - chain[iPrev].X) / dtPre;
            var vxPost = (chain[iNext].X - pt.X) / dtPost;

            // Also check immediate 1-step velocities right across the vertex so sharp bounces aren't diluted.
            var dtPre1 = pt.TimestampSeconds - chain[i - 1].TimestampSeconds;
            var dtPost1 = chain[i + 1].TimestampSeconds - pt.TimestampSeconds;
            var vyPre1 = dtPre1 > 1e-4 ? (pt.Y - chain[i - 1].Y) / dtPre1 : vyPre;
            var vyPost1 = dtPost1 > 1e-4 ? (chain[i + 1].Y - pt.Y) / dtPost1 : vyPost;

            // Gap-aware bounce slopes: when multi-frame net-mesh occlusion (>85 ms, avoiding 30 fps 1-frame drops)
            // bridges a bounce V-bottom and flattens vyPre or vyPost, recover the slope just outside the gap.
            var vyPreGap = vyPre;
            if (dtPre1 > 0.085 && vyPre < frameHeight * 0.12 && i >= 2)
            {
                var jPrev = i - 2;
                while (jPrev > 0 && chain[i - 1].TimestampSeconds - chain[jPrev].TimestampSeconds < 0.055)
                    jPrev--;
                var dtPreG = chain[i - 1].TimestampSeconds - chain[jPrev].TimestampSeconds;
                if (dtPreG >= 0.01)
                    vyPreGap = (chain[i - 1].Y - chain[jPrev].Y) / dtPreG;
            }
            var vyPostGap = vyPost;
            if (dtPost1 > 0.085 && vyPost > -frameHeight * 0.12 && i + 2 < chain.Count)
            {
                var jNext = i + 2;
                while (jNext < chain.Count - 1 && chain[jNext].TimestampSeconds - chain[i + 1].TimestampSeconds < 0.055)
                    jNext++;
                var dtPostG = chain[jNext].TimestampSeconds - chain[i + 1].TimestampSeconds;
                if (dtPostG >= 0.01)
                    vyPostGap = (chain[jNext].Y - chain[i + 1].Y) / dtPostG;
            }

            // Bounce signature: incoming motion downward (vyPre > 0) followed by sharp upward jump (vyPost < vyPre),
            // OR an abrupt speed collapse at the net plane (ball hits net cord/mesh and dribbles dead).
            var preDown = Math.Max(Math.Max(vyPre, vyPre1), vyPreGap);
            var postUp = Math.Min(Math.Min(vyPost, vyPost1), vyPostGap);
            var deltaVy = preDown - postUp; // positive = sharp upward acceleration impulse!
            var scaleH = frameHeight / 720.0;
            var speedPre = double.Hypot(vxPre, vyPre);
            var speedPost = double.Hypot(vxPost, vyPost);

            var gwCheck = camera?.UnprojectToPlaneZ(pt.X, pt.Y, PhysicsConstants.Radius);
            var pastFarBaseline = gwCheck is null ||
                                  (serverEnd == DetectedCourtEnd.Near
                                      ? gwCheck.Value.X > CourtGeometry.XFarBaseline + 1.0
                                      : gwCheck.Value.X < -1.0);
            var netCordCollapse = false;
            if (camera is not null && pastFarBaseline &&
                dtPost1 <= 0.05 &&
                camera.UnprojectToPlaneX(pt.X, pt.Y, CourtGeometry.XNet) is { } netPt &&
                Math.Abs(netPt.Y) <= 5.5 &&
                netPt.Z >= 0.65 && netPt.Z <= CourtGeometry.NetHeightAtY(netPt.Y) + 0.12)
            {
                // Require >= 3 contiguous post-impact frames spanning >= 80 ms with no >50 ms gap
                // (rejects court-bounce gaps across the net tape) and sustained dead collapse (speed & vy <= 32%).
                var iLong = i + 1;
                var gapFree = true;
                while (iLong < chain.Count - 1 && chain[iLong].TimestampSeconds - pt.TimestampSeconds < 0.095)
                {
                    if (chain[iLong + 1].TimestampSeconds - chain[iLong].TimestampSeconds > 0.05)
                    {
                        gapFree = false;
                        break;
                    }
                    iLong++;
                }
                var dtLong = chain[iLong].TimestampSeconds - pt.TimestampSeconds;
                if (gapFree && iLong - i >= 3 && dtPost >= 0.04 && dtLong >= 0.08)
                {
                    var vxLong = (chain[iLong].X - pt.X) / dtLong;
                    var vyLong = (chain[iLong].Y - pt.Y) / dtLong;
                    var speedLong = double.Hypot(vxLong, vyLong);
                    netCordCollapse = vyPre >= frameHeight * 0.22 &&
                                      speedPre >= frameHeight * 0.35 &&
                                      vyPost >= 0.0 && vyLong >= 0.0 &&
                                      speedPost <= speedPre * 0.32 && speedLong <= speedPre * 0.32 &&
                                      vyPost <= vyPre * 0.32 && vyLong <= vyPre * 0.32;
                }
            }

            if (!netCordCollapse && (preDown < frameHeight * 0.04 || deltaVy < frameHeight * 0.16))
                continue;

            var isLocalMaxY = pt.Y >= chain[i - 1].Y - 1.5 * scaleH && pt.Y >= chain[i + 1].Y - 1.5 * scaleH;
            var isFarApproach = serverEnd == DetectedCourtEnd.Far;
            var sharpFarFlatten = isFarApproach && deltaVy >= frameHeight * 0.28 && postUp < preDown * 0.30 && vyPost < frameHeight * 0.10;

            // Reject 1-frame jitter mid-flight when the ~60 ms post-vertex velocity is STILL clearly falling downward!
            if (!netCordCollapse)
            {
                if (vyPost > frameHeight * (isFarApproach ? 0.12 : 0.05))
                    continue;
                if (!isLocalMaxY && !sharpFarFlatten && postUp > frameHeight * 0.05)
                    continue;

                // Reject premature split when the ball still drops lower within the next 0.12 s (not the true V-bottom yet).
                var hasLowerSoon = false;
                for (var k = i + 1; k < chain.Count && chain[k].TimestampSeconds - pt.TimestampSeconds <= 0.12; k++)
                {
                    if (chain[k].Y > pt.Y + 1.5 * scaleH)
                    {
                        hasLowerSoon = true;
                        break;
                    }
                }
                if (hasLowerSoon)
                    continue;
            }

            var score = (deltaVy / frameHeight) * 2.5 + (isLocalMaxY ? 1.5 : 0.0);
            if (postUp < -frameHeight * 0.04)
                score += 1.5; // Clear upward rebound
            if (netCordCollapse)
                score += 2.5;

            // Penalize huge horizontal direction reversals (that's a receiver's return shot, not a court bounce!).
            var vxDot = vxPre * vxPost;
            if (speedPre > diag * 0.15 && speedPost > diag * 0.15 && vxDot < -0.5 * speedPre * speedPost)
                score -= 3.0;

            var localNetHit = netCordCollapse;
            if (camera is not null && !localNetHit)
            {
                var g = camera.UnprojectToPlaneZ(pt.X, pt.Y, PhysicsConstants.Radius);
                if (g is { } gw)
                {
                    if (serverEnd == DetectedCourtEnd.Near)
                    {
                        if (gw.X >= 13.0 && gw.X <= 28.0 && Math.Abs(gw.Y) <= 6.5) score += 2.5;
                        else if (gw.X >= 8.5 && gw.X < 13.0 && Math.Abs(gw.Y) <= 6.5) { score += 0.5; localNetHit = true; }
                        else score -= 3.0;
                    }
                    else if (serverEnd == DetectedCourtEnd.Far)
                    {
                        if (gw.X >= -2.5 && gw.X <= 10.77 && Math.Abs(gw.Y) <= 6.5) score += 2.5;
                        else if (gw.X > 10.77 && gw.X <= 15.0 && Math.Abs(gw.Y) <= 6.5) { score += 0.5; localNetHit = true; }
                        else score -= 3.0;
                    }
                }
            }

            if (score >= 2.2)
                candidates.Add((i, pt.TimestampSeconds, score, localNetHit));
        }

        if (candidates.Count == 0)
            return (chain, [], new BounceSplitInfo(chain.Count - 1, false, false));

        // The serve's bounce is ALWAYS the FIRST valid court bounce (not a later 2nd bounce or receiver return shot
        // closer to the camera!). Pick the best-scoring peak within the earliest candidate's +-0.10 s cluster.
        var firstTime = candidates[0].Time;
        var chosen = candidates
            .Where(c => c.Time <= firstTime + 0.10)
            .OrderByDescending(c => c.Score)
            .First();

        var bestIdx = chosen.Index;
        var isNetHit = chosen.IsNetHit;

        // Decide whether the vertex point chain[bestIdx] belongs to pre-bounce or post-bounce
        // by comparing its vertical distance from pre-bounce vs post-bounce linear extrapolations.
        var flight = chain.Take(bestIdx + 1).ToList();
        var post = chain.Skip(bestIdx + 1).ToList();

        // Check if chain[bestIdx] is actually already on the rising post-bounce leg (happens when bounce occurred right before frame bestIdx).
        // Do not reassign a still-descending point across a >60 ms gap to post[0]: it belongs to pre-bounce flight.
        var descendingIntoWideGap =
            chain[bestIdx + 1].TimestampSeconds - chain[bestIdx].TimestampSeconds > 0.06 &&
            chain[bestIdx].Y >= chain[bestIdx - 1].Y - 1.0;
        if (bestIdx >= 3 && post.Count >= 2 && !descendingIntoWideGap)
        {
            var preExtrY = LinearExtrapolateY(chain[bestIdx - 2], chain[bestIdx - 1], chain[bestIdx].TimestampSeconds);
            var postExtrY = LinearExtrapolateY(chain[bestIdx + 1], chain[bestIdx + 2], chain[bestIdx].TimestampSeconds);
            if (Math.Abs(chain[bestIdx].Y - postExtrY) < Math.Abs(chain[bestIdx].Y - preExtrY) * 0.65 &&
                chain[bestIdx].Y < preExtrY - 2.0)
            {
                flight = chain.Take(bestIdx).ToList();
                post = chain.Skip(bestIdx).ToList();
            }
        }

        // Drop a spurious 1-frame upward spike right at post[0] (ball drops back down to post[1], then rises cleanly).
        var postScaleH = frameHeight / 720.0;
        if (post.Count >= 4 &&
            post[1].Y - post[0].Y > 8.0 * postScaleH &&
            post[2].Y < post[1].Y &&
            post[3].Y < post[2].Y)
        {
            post = post.Skip(1).ToList();
        }

        return (flight, post, new BounceSplitInfo(flight.Count - 1, true, isNetHit));
    }

    private static List<TrackedBallPoint> FilterSingleFrameGlitches(List<TrackedBallPoint> pts, int frameHeight)
    {
        if (pts.Count < 4)
            return pts;

        var scaleH = frameHeight / 720.0;
        var filtered = new List<TrackedBallPoint>(pts.Count) { pts[0] };
        for (var i = 1; i < pts.Count - 1; i++)
        {
            var prev = filtered[^1];
            var cur = pts[i];
            var next = pts[i + 1];
            var dev = MidpointDev(prev, cur, next, out var step);
            if (dev > Math.Max(18.0 * scaleH, 0.35 * step) || (dev > 5.0 * scaleH && dev > 1.2 * Math.Max(step, 1.0)))
            {
                // If the NEXT point deviates even more from (cur, pts[i+2]), then next is the glitch, not cur!
                if (i + 2 < pts.Count)
                {
                    var nextDev = MidpointDev(cur, next, pts[i + 2], out _);
                    if (nextDev > dev)
                    {
                        filtered.Add(cur);
                        continue;
                    }
                }
                continue;
            }
            filtered.Add(cur);
        }
        filtered.Add(pts[^1]);
        return filtered;
    }

    private static double MidpointDev(TrackedBallPoint prev, TrackedBallPoint cur, TrackedBallPoint next, out double step)
    {
        step = double.Hypot(next.X - prev.X, next.Y - prev.Y);
        var span = next.TimestampSeconds - prev.TimestampSeconds;
        if (span is <= 1e-4 or > 0.10)
            return 0.0;
        var alpha = (cur.TimestampSeconds - prev.TimestampSeconds) / span;
        var expX = prev.X + (next.X - prev.X) * alpha;
        var expY = prev.Y + (next.Y - prev.Y) * alpha;
        return double.Hypot(cur.X - expX, cur.Y - expY);
    }

    /// <summary>
    /// If the Kalman tracker linked the falling toss directly into the post-contact serve flight,
    /// splits off the leading toss points at the contact kink.
    /// </summary>
    private static (List<TrackedBallPoint> TossLead, List<TrackedBallPoint> Flight) SplitLeadingContactKink(
        List<TrackedBallPoint> flightRaw,
        double approxContactSeconds,
        DetectedCourtEnd serverEnd,
        int frameHeight,
        double diag)
    {
        if (flightRaw.Count < 6)
            return ([], flightRaw);

        // Look for an abrupt acceleration/direction kink within [-0.50s .. +0.45s] of approxContactSeconds.
        // Far-end serves are ~4x smaller in pixels at 30 m distance, so perspective-scale the velocity kink threshold.
        var bestSplit = -1;
        var bestKink = 0.0;
        var isFar = serverEnd == DetectedCourtEnd.Far;
        var dvMin = isFar ? 0.055 : 0.15;
        var dvxMin = isFar ? 0.042 : 0.11;

        for (var i = 1; i < flightRaw.Count - 3; i++)
        {
            var pt = flightRaw[i];
            if (pt.TimestampSeconds < approxContactSeconds - 0.50)
                continue;
            if (pt.TimestampSeconds > approxContactSeconds + 0.45)
                break;

            var iPrev = Math.Max(0, i - 3);
            var iNext = Math.Min(flightRaw.Count - 1, i + 3);
            var dt1 = pt.TimestampSeconds - flightRaw[iPrev].TimestampSeconds;
            var dt2 = flightRaw[iNext].TimestampSeconds - pt.TimestampSeconds;
            if (dt1 < 0.005 || dt2 < 0.005) continue;

            var vx1 = (pt.X - flightRaw[iPrev].X) / dt1;
            var vy1 = (pt.Y - flightRaw[iPrev].Y) / dt1;
            var vx2 = (flightRaw[iNext].X - pt.X) / dt2;
            var vy2 = (flightRaw[iNext].Y - pt.Y) / dt2;

            var dv = double.Hypot(vx2 - vx1, vy2 - vy1) / diag;
            var s1 = double.Hypot(vx1, vy1) / diag;
            var s2 = double.Hypot(vx2, vy2) / diag;

            // Reject fast sideways flight being misread as a toss: a real ball toss moves mostly vertically
            // (small |vx1|), whereas a struck serve moves rapidly across the court.
            var maxTossVx = isFar ? diag * 0.09 : diag * 0.22;
            if (Math.Abs(vx1) > maxTossVx && Math.Abs(vx1) > Math.Abs(vy1) * 1.15)
                continue;

            // Toss -> serve hit produces a sharp speed jump, lateral acceleration/reversal (not perspective deceleration),
            // or upward-to-downward reversal.
            var dvx = Math.Abs(vx2 - vx1) / diag;
            var lateralKick = dvx > dvxMin && (Math.Abs(vx2) > Math.Abs(vx1) * 1.15 || vx1 * vx2 < 0.0);
            if (dv > dvMin && (s2 > s1 * 1.18 || lateralKick || (vy1 < 0 && vy2 > 0)))
            {
                var kinkScore = dv + (s2 - s1) * 0.7 - Math.Abs(pt.TimestampSeconds - approxContactSeconds) * 0.6;
                if (kinkScore > bestKink)
                {
                    bestKink = kinkScore;
                    bestSplit = i;
                }
            }
        }

        if (bestSplit <= 0)
            return ([], flightRaw);

        // The vertex point at bestSplit may be the last toss frame (if speed jumps right after it).
        return (flightRaw.Take(bestSplit + 1).ToList(), flightRaw.Skip(bestSplit + 1).ToList());
    }

    // Toss-tail checks against the first three flight points (validated on the 17 tight near-end brackets, where the
    // impact lies between toss and flight in 13 and after the "last toss" in 4):
    //  - on the outgoing line: within 6 px of the backward-extrapolated flight and moving the same way (cos >= 0.95);
    //  - faster than the served ball (> 1.3x the first flight speed): a toss near its apex is slow;
    //  - more than 90 px from the backward-extrapolated flight start: not the ball that was hit.
    // After a drop, the remaining toss points within 120 ms of the flight go too.
    public static List<TrackedBallPoint> DropImplausibleTossTail(List<TrackedBallPoint> toss, IReadOnlyList<TrackedBallPoint> flight)
    {
        if (toss.Count == 0 || flight.Count < 3)
            return toss;
        var f0 = flight[0];
        var dtF = flight[2].TimestampSeconds - f0.TimestampSeconds;
        if (dtF <= 1e-4)
            return toss;
        var fvx = (flight[2].X - f0.X) / dtF;
        var fvy = (flight[2].Y - f0.Y) / dtF;
        var fSpeed = Math.Sqrt(fvx * fvx + fvy * fvy);
        var kept = toss.ToList();
        while (kept.Count > 0)
        {
            var t1 = kept[^1];
            var back = t1.TimestampSeconds - f0.TimestampSeconds;
            var offLine = Math.Sqrt(Math.Pow(t1.X - (f0.X + fvx * back), 2) + Math.Pow(t1.Y - (f0.Y + fvy * back), 2));
            var bad = offLine > 90.0;
            if (!bad && kept.Count >= 2)
            {
                var t0 = kept[^2];
                var dt = Math.Max(1e-3, t1.TimestampSeconds - t0.TimestampSeconds);
                var tvx = (t1.X - t0.X) / dt;
                var tvy = (t1.Y - t0.Y) / dt;
                var tSpeed = Math.Sqrt(tvx * tvx + tvy * tvy);
                var cos = (tvx * fvx + tvy * fvy) / Math.Max(1e-6, tSpeed * fSpeed);
                bad = tSpeed > 1.3 * fSpeed || (offLine <= 6.0 && cos >= 0.95);
            }
            if (!bad)
                break;
            kept.RemoveAt(kept.Count - 1);
        }
        // Once the tail held a point that was not the toss, its neighbours near impact are suspect too (serve-063 and
        // serve-071 kept a second post-impact point): no toss point within 120 ms of the flight, so nothing brackets
        // the impact and the fit places it from the flight.
        if (kept.Count < toss.Count)
            kept.RemoveAll(p => f0.TimestampSeconds - p.TimestampSeconds <= 0.12);
        return kept;
    }

    private static List<TrackedBallPoint> CollectTossPoints(
        List<TrackedBallPoint> clean,
        List<TrackedBallPoint> leadingToss,
        TrackedBallPoint firstFlight,
        DetectedCourtEnd serverEnd,
        int frameWidth,
        int frameHeight,
        double diag)
    {
        if (leadingToss.Count >= 2)
            return leadingToss;

        // Collect ball points in [firstFlight - 1.2s .. firstFlight - 0.005s] spatially near the flight start X.
        var maxDx = serverEnd == DetectedCourtEnd.Far ? frameWidth * 0.09 : frameWidth * 0.14;
        var cands = clean
            .Where(p => p.TimestampSeconds >= firstFlight.TimestampSeconds - 1.20 &&
                        p.TimestampSeconds < firstFlight.TimestampSeconds - 0.005 &&
                        Math.Abs(p.X - firstFlight.X) <= maxDx &&
                        p.Y <= firstFlight.Y + frameHeight * 0.32)
            .GroupBy(p => p.FrameIndex)
            .Select(g => g.OrderBy(p => Math.Abs(p.X - firstFlight.X)).First())
            .OrderBy(p => p.TimestampSeconds)
            .ToList();

        if (cands.Count == 0)
            return leadingToss;

        // Walk backward from firstFlight requiring the immediate last toss point to be within <= 0.22 s
        // so a stray ball point 1.0 s earlier never hijacks the contact bracket!
        var toss = new List<TrackedBallPoint>();
        var cur = firstFlight;
        for (var i = cands.Count - 1; i >= 0; i--)
        {
            var p = cands[i];
            var dt = cur.TimestampSeconds - p.TimestampSeconds;
            if (dt > (toss.Count == 0 ? 0.22 : 0.25)) break;
            var dist = double.Hypot(cur.X - p.X, cur.Y - p.Y);
            if (dist > diag * (0.08 + 0.35 * dt))
                continue;
            toss.Add(p);
            cur = p;
        }

        toss.Reverse();
        return toss.Count > 0 ? toss : leadingToss;
    }

    /// <summary>
    /// Variable-dt 2D constant-acceleration Kalman forward filter + Rauch-Tung-Striebel backward smoother.
    /// Smooths 1-2 px detector jitter while preserving gravity/Magnus curvature and VFR frame spacing.
    /// </summary>
    public static List<TrackedBallPoint> SmoothWithKalman2D(
        IReadOnlyList<TrackedBallPoint> points,
        double diag)
    {
        var n = points.Count;
        if (n < 3)
            return points.Select(p => p with { SmoothedX = p.X, SmoothedY = p.Y }).ToList();

        var measVar = Math.Pow(Math.Max(1.5, diag * 0.0018), 2); // ~2.6 px SD at 720p
        var processJerkVar = Math.Pow(diag * 12.0, 2);           // allows Magnus & perspective acceleration change

        var sx = Smooth1DKalmanRts(points.Select(p => (p.TimestampSeconds, p.X, p.Confidence)).ToList(), measVar, processJerkVar);
        var sy = Smooth1DKalmanRts(points.Select(p => (p.TimestampSeconds, p.Y, p.Confidence)).ToList(), measVar, processJerkVar);

        var result = new List<TrackedBallPoint>(n);
        for (var i = 0; i < n; i++)
            result.Add(points[i] with { SmoothedX = sx[i], SmoothedY = sy[i] });
        return result;
    }

    private static double[] Smooth1DKalmanRts(
        List<(double T, double Z, double Conf)> obs,
        double baseMeasVar,
        double jerkVar)
    {
        var n = obs.Count;
        // State vector: [pos, vel, acc]
        var xFilt = new double[n][];
        var pFilt = new double[n][,];
        var xPred = new double[n][];
        var pPred = new double[n][,];
        var fMat = new double[n][,];

        var dt0 = Math.Max(0.01, obs[1].T - obs[0].T);
        var v0 = (obs[1].Z - obs[0].Z) / dt0;
        var x = new[] { obs[0].Z, v0, 0.0 };
        var p = new double[3, 3];
        p[0, 0] = baseMeasVar;
        p[1, 1] = baseMeasVar / (dt0 * dt0) * 4.0;
        p[2, 2] = jerkVar * 0.01;

        xFilt[0] = (double[])x.Clone();
        pFilt[0] = (double[,])p.Clone();

        for (var k = 1; k < n; k++)
        {
            var dt = Math.Clamp(obs[k].T - obs[k - 1].T, 1e-3, 0.5);
            var dt2 = dt * dt;
            var dt3 = dt2 * dt;
            var dt4 = dt2 * dt2;
            var dt5 = dt4 * dt;

            var F = new double[3, 3]
            {
                { 1, dt, 0.5 * dt2 },
                { 0, 1,  dt },
                { 0, 0,  1 }
            };
            fMat[k] = F;

            // Continuous white-noise jerk process covariance Q.
            var Q = new double[3, 3]
            {
                { jerkVar * dt5 / 20.0, jerkVar * dt4 / 8.0,  jerkVar * dt3 / 6.0 },
                { jerkVar * dt4 / 8.0,  jerkVar * dt3 / 3.0,  jerkVar * dt2 / 2.0 },
                { jerkVar * dt3 / 6.0,  jerkVar * dt2 / 2.0,  jerkVar * dt }
            };

            // Predict: x_p = F x, P_p = F P F^T + Q
            var xp = MulMatVec3(F, x);
            var pp = Add3(Mul3(Mul3(F, p), Transpose3(F)), Q);
            xPred[k] = xp;
            pPred[k] = pp;

            // Update with scalar observation H = [1, 0, 0]
            var r = baseMeasVar / Math.Clamp(obs[k].Conf, 0.35, 1.0);
            var s = pp[0, 0] + r;
            var invS = 1.0 / s;
            var innov = obs[k].Z - xp[0];
            var k0 = pp[0, 0] * invS;
            var k1 = pp[1, 0] * invS;
            var k2 = pp[2, 0] * invS;

            x = [xp[0] + k0 * innov, xp[1] + k1 * innov, xp[2] + k2 * innov];
            p = new double[3, 3];
            for (var i = 0; i < 3; i++)
            {
                var ki = i == 0 ? k0 : i == 1 ? k1 : k2;
                for (var j = 0; j < 3; j++)
                    p[i, j] = pp[i, j] - ki * pp[0, j];
            }

            xFilt[k] = (double[])x.Clone();
            pFilt[k] = (double[,])p.Clone();
        }

        // RTS backward smoothing pass.
        var xSmooth = new double[n][];
        xSmooth[n - 1] = xFilt[n - 1];
        for (var k = n - 2; k >= 0; k--)
        {
            var invPp = Invert3(pPred[k + 1]);
            if (invPp is null)
            {
                xSmooth[k] = xFilt[k];
                continue;
            }

            var C = Mul3(Mul3(pFilt[k], Transpose3(fMat[k + 1])), invPp);
            var diff = new[]
            {
                xSmooth[k + 1][0] - xPred[k + 1][0],
                xSmooth[k + 1][1] - xPred[k + 1][1],
                xSmooth[k + 1][2] - xPred[k + 1][2]
            };
            var corr = MulMatVec3(C, diff);
            xSmooth[k] = [xFilt[k][0] + corr[0], xFilt[k][1] + corr[1], xFilt[k][2] + corr[2]];
        }

        var smoothed = new double[n];
        for (var i = 0; i < n; i++)
            smoothed[i] = xSmooth[i][0];
        return smoothed;
    }

    private static (double VisualContactSeconds, PixelPoint? ContactPixel) EstimateVisualContact(
        List<TrackedBallPoint> toss,
        List<TrackedBallPoint> flight,
        double approxContactSeconds,
        int frameWidth,
        int frameHeight)
    {
        if (flight.Count == 0)
            return (approxContactSeconds, null);

        var tFirstFlight = flight[0].TimestampSeconds;
        var pFirstFlight = new PixelPoint(flight[0].SmoothedX ?? flight[0].X, flight[0].SmoothedY ?? flight[0].Y);

        if (toss.Count == 0 || tFirstFlight - toss[^1].TimestampSeconds > 0.22)
        {
            // No adjacent toss frame brackets contact: extrapolate back half a frame before first flight frame.
            var dt = flight.Count >= 2 ? Math.Clamp(flight[1].TimestampSeconds - flight[0].TimestampSeconds, 0.015, 0.05) : 0.033;
            var tEst = tFirstFlight - 0.5 * dt;
            var px = PredictLinearAt(flight, tEst) ?? pFirstFlight;
            return (tEst, px);
        }

        var tLastToss = toss[^1].TimestampSeconds;
        var gap = tFirstFlight - tLastToss;
        if (gap <= 0.002)
            return (tLastToss, new PixelPoint(toss[^1].X, toss[^1].Y));

        // Search inside [tLastToss, tFirstFlight] for closest approach between forward-extrapolated toss and backward-extrapolated flight.
        var searchLo = tLastToss;
        var searchHi = tFirstFlight;
        var bestT = 0.5 * (searchLo + searchHi);
        var bestDist = double.PositiveInfinity;
        var bestPx = pFirstFlight;

        const int steps = 24;
        for (var s = 0; s <= steps; s++)
        {
            var t = searchLo + (searchHi - searchLo) * s / steps;
            var ptToss = PredictLinearAt(toss, t) ?? new PixelPoint(toss[^1].X, toss[^1].Y);
            var ptFlight = PredictLinearAt(flight, t) ?? pFirstFlight;
            var d = double.Hypot(ptFlight.U - ptToss.U, ptFlight.V - ptToss.V);
            if (d < bestDist)
            {
                bestDist = d;
                bestT = t;
                bestPx = new PixelPoint(0.5 * (ptToss.U + ptFlight.U), 0.5 * (ptToss.V + ptFlight.V));
            }
        }

        // Clamp pixel to frame bounds.
        bestPx = new PixelPoint(
            Math.Clamp(bestPx.U, 0.0, frameWidth - 1),
            Math.Clamp(bestPx.V, 0.0, frameHeight - 1));
        return (bestT, bestPx);
    }

    private static (
        double? LastPreBounceSec,
        double? FirstPostBounceSec,
        double? VisualBounceSec,
        PixelPoint? BouncePx,
        Vec3? BounceWorld,
        double? BounceFromNetM,
        double? BounceFromCentreM,
        bool NetFaultLikely) RefineBounceAndProject(
        List<TrackedBallPoint> flight,
        List<TrackedBallPoint> postBounce,
        BounceSplitInfo info,
        DetectedCourtEnd serverEnd,
        CameraModel? camera)
    {
        if (!info.FoundReversal || flight.Count < 2 || postBounce.Count == 0)
            return (null, null, null, null, null, null, null, info.IsNetHitLikely);

        var tPre = flight[^1].TimestampSeconds;
        var tPost = postBounce[0].TimestampSeconds;

        // Fit local LINEAR tangents to the immediate 3 pre-bounce points and immediate 3 post-bounce points
        // so later bounce-arc curvature doesn't tilt the vertex intercept downward.
        var preTail = flight.Skip(Math.Max(0, flight.Count - 3)).ToList();
        var postHead = postBounce.Take(Math.Min(3, postBounce.Count)).ToList();

        // Intersect strictly between tPre and tPost (bounce happens after the last descending pre-bounce frame).
        var lo = tPost > tPre + 0.008 ? tPre + 0.002 : tPre;
        var hi = Math.Min(tPost, tPre + 0.30);
        var bestT = 0.5 * (tPre + tPost);
        var bestErr = double.PositiveInfinity;
        var lastPreU = flight[^1].SmoothedX ?? flight[^1].X;
        var lastPreV = flight[^1].SmoothedY ?? flight[^1].Y;
        var firstPostV = postBounce[0].SmoothedY ?? postBounce[0].Y;
        var bestPx = new PixelPoint(lastPreU, lastPreV);

        const int steps = 40;
        for (var s = 0; s <= steps; s++)
        {
            var t = lo + (hi - lo) * s / steps;
            var pPre = FitLocalLinearEval(preTail, t);
            var pPost = FitLocalLinearEval(postHead, t);
            if (pPre is not { } a || pPost is not { } b) continue;

            // Weight V (vertical bounce reversal) strongly and U moderately.
            var err = Math.Abs(a.V - b.V) * 1.5 + Math.Abs(a.U - b.U) * 0.6;
            if (err < bestErr)
            {
                bestErr = err;
                bestT = t;
                bestPx = new PixelPoint(0.5 * (a.U + b.U), 0.5 * (a.V + b.V));
            }
        }

        // Physical ground-plane vertex constraint: on a downward-to-upward bounce, Z=0 is at least as low on screen
        // as the lowest raw observed ball point max(flight[^1].Y, postBounce[0].Y) (not Kalman-rounded SmoothedY).
        var obsMaxV = Math.Max(flight[^1].Y, postBounce[0].Y);
        var dtGap = Math.Max(0.015, tPost - tPre);
        var vyPreEst = preTail.Count >= 2
            ? Math.Max(0.0, ((preTail[^1].SmoothedY ?? preTail[^1].Y) - (preTail[0].SmoothedY ?? preTail[0].Y)) /
                            Math.Max(0.01, preTail[^1].TimestampSeconds - preTail[0].TimestampSeconds))
            : 0.0;
        var scaleH = camera is not null ? camera.ImageHeight / 720.0 : 1.0;
        var maxExtraDrop = Math.Min(32.0 * scaleH, 0.50 * vyPreEst * dtGap + 1.0 * scaleH);
        bestPx = new PixelPoint(bestPx.U, Math.Clamp(bestPx.V, obsMaxV, obsMaxV + maxExtraDrop));

        var netHitLikely = info.IsNetHitLikely;
        // If post-split points actually fall downward instead of rebounding upward off the court, it's a net-cord drop!
        if (!netHitLikely && postBounce.Count >= 3 &&
            postBounce[Math.Min(3, postBounce.Count - 1)].Y > postBounce[0].Y + 6.0 * scaleH)
        {
            netHitLikely = true;
        }

        Vec3? bounceWorld = null;
        double? bounceFromNet = null;
        double? bounceFromCentre = null;

        if (camera is not null)
        {
            if (netHitLikely)
            {
                var netHit = camera.UnprojectToPlaneX(bestPx.U, bestPx.V, CourtGeometry.XNet);
                if (netHit is { } nh && Math.Abs(nh.Y) <= 6.5)
                {
                    bounceWorld = new Vec3(CourtGeometry.XNet, nh.Y, Math.Clamp(nh.Z, 0.0, 1.1));
                    bounceFromNet = 0.0;
                    bounceFromCentre = -nh.Y;
                }
            }

            if (bounceWorld is null)
            {
                // Ball center at bounce sits one ball radius (0.0335 m) above the court plane Z = 0.
                var world = camera.UnprojectToPlaneZ(bestPx.U, bestPx.V, PhysicsConstants.Radius);
                if (world is { } w && w.X >= -6.0 && w.X <= 30.0 && Math.Abs(w.Y) <= 10.0)
                {
                    bounceWorld = w;
                    bounceFromNet = serverEnd == DetectedCourtEnd.Far
                        ? CourtGeometry.XNet - w.X
                        : w.X - CourtGeometry.XNet;
                    // Screen-right positive (-Y_world) matches broadcast/minimap left(-) / right(+) sign convention.
                    bounceFromCentre = -w.Y;
                    if (bounceFromNet.Value <= 1.115 && bounceFromNet.Value >= -3.5)
                        netHitLikely = true;
                }
            }
        }

        return (tPre, tPost, bestT, bestPx, bounceWorld, bounceFromNet, bounceFromCentre, netHitLikely);
    }

    private static PixelPoint? PredictLinearAt(IReadOnlyList<TrackedBallPoint> pts, double t)
    {
        if (pts.Count == 0) return null;
        if (pts.Count == 1) return new PixelPoint(pts[0].SmoothedX ?? pts[0].X, pts[0].SmoothedY ?? pts[0].Y);
        var nearest = pts.OrderBy(p => Math.Abs(p.TimestampSeconds - t)).Take(4).OrderBy(p => p.TimestampSeconds).ToList();
        return FitLocalLinearEval(nearest, t);
    }

    private static PixelPoint? FitLocalLinearEval(IReadOnlyList<TrackedBallPoint> pts, double t)
    {
        if (pts.Count == 0) return null;
        if (pts.Count == 1) return new PixelPoint(pts[0].SmoothedX ?? pts[0].X, pts[0].SmoothedY ?? pts[0].Y);

        var tRef = pts[0].TimestampSeconds;
        var dtEval = t - tRef;
        double sw = 0, st = 0, stt = 0, su = 0, stu = 0, sv = 0, stv = 0;
        for (var i = 0; i < pts.Count; i++)
        {
            var s = pts[i].TimestampSeconds - tRef;
            var u = pts[i].SmoothedX ?? pts[i].X;
            var v = pts[i].SmoothedY ?? pts[i].Y;
            var w = Math.Clamp(pts[i].Confidence, 0.3, 1.0);
            sw += w;
            st += w * s;
            stt += w * s * s;
            su += w * u;
            stu += w * s * u;
            sv += w * v;
            stv += w * s * v;
        }

        var det = sw * stt - st * st;
        if (Math.Abs(det) < 1e-9)
            return new PixelPoint(su / sw, sv / sw);

        var au = (stt * su - st * stu) / det;
        var bu = (sw * stu - st * su) / det;
        var av = (stt * sv - st * stv) / det;
        var bv = (sw * stv - st * sv) / det;
        return new PixelPoint(au + bu * dtEval, av + bv * dtEval);
    }

    private static PixelPoint? PredictPositionAt(IReadOnlyList<TrackedBallPoint> pts, double t)
    {
        if (pts.Count == 0) return null;
        if (pts.Count == 1) return new PixelPoint(pts[0].SmoothedX ?? pts[0].X, pts[0].SmoothedY ?? pts[0].Y);

        // Pick up to 4 nearest points around t for local quadratic/linear fit.
        var nearest = pts.OrderBy(p => Math.Abs(p.TimestampSeconds - t)).Take(4).OrderBy(p => p.TimestampSeconds).ToList();
        return FitLocalCurveEval(nearest, t);
    }

    private static PixelPoint? FitLocalCurveEval(IReadOnlyList<TrackedBallPoint> pts, double t)
    {
        if (pts.Count == 0) return null;
        if (pts.Count == 1) return new PixelPoint(pts[0].SmoothedX ?? pts[0].X, pts[0].SmoothedY ?? pts[0].Y);

        var tRef = pts[0].TimestampSeconds;
        var dt = t - tRef;

        if (pts.Count == 2)
        {
            var span = pts[1].TimestampSeconds - tRef;
            if (Math.Abs(span) < 1e-6) return new PixelPoint(pts[0].X, pts[0].Y);
            var f = dt / span;
            var x0 = pts[0].SmoothedX ?? pts[0].X;
            var y0 = pts[0].SmoothedY ?? pts[0].Y;
            var x1 = pts[1].SmoothedX ?? pts[1].X;
            var y1 = pts[1].SmoothedY ?? pts[1].Y;
            return new PixelPoint(x0 + (x1 - x0) * f, y0 + (y1 - y0) * f);
        }

        // Weighted least-squares quadratic for pts.Count >= 3 (falls back to linear if poorly conditioned).
        var u = FitPoly2Eval(pts, tRef, dt, useY: false);
        var v = FitPoly2Eval(pts, tRef, dt, useY: true);
        return double.IsFinite(u) && double.IsFinite(v) ? new PixelPoint(u, v) : null;
    }

    private static double FitPoly2Eval(IReadOnlyList<TrackedBallPoint> pts, double tRef, double dtEval, bool useY)
    {
        var ata = new double[3, 3];
        var atb = new double[3];
        for (var i = 0; i < pts.Count; i++)
        {
            var s = pts[i].TimestampSeconds - tRef;
            var y = useY ? (pts[i].SmoothedY ?? pts[i].Y) : (pts[i].SmoothedX ?? pts[i].X);
            var w = Math.Clamp(pts[i].Confidence, 0.3, 1.0);
            double[] r = [1.0, s, s * s];
            for (var a = 0; a < 3; a++)
            {
                atb[a] += w * r[a] * y;
                for (var b = 0; b < 3; b++)
                    ata[a, b] += w * r[a] * r[b];
            }
        }

        // Tiny Tikhonov damping on quadratic curvature prevents blow-up on very short 3-frame spans.
        ata[2, 2] += 1e-4;
        var coeff = HomographySolver.SolveLinearSystem(ata, atb);
        if (coeff is not null)
            return coeff[0] + coeff[1] * dtEval + coeff[2] * dtEval * dtEval;

        // Linear fallback
        var first = pts[0];
        var last = pts[^1];
        var span = Math.Max(1e-6, last.TimestampSeconds - first.TimestampSeconds);
        var y0 = useY ? (first.SmoothedY ?? first.Y) : (first.SmoothedX ?? first.X);
        var y1 = useY ? (last.SmoothedY ?? last.Y) : (last.SmoothedX ?? last.X);
        return y0 + (y1 - y0) * (dtEval / span);
    }

    private static double LinearExtrapolateY(TrackedBallPoint a, TrackedBallPoint b, double t)
    {
        var dt = b.TimestampSeconds - a.TimestampSeconds;
        if (Math.Abs(dt) < 1e-6) return b.Y;
        return a.Y + (b.Y - a.Y) * ((t - a.TimestampSeconds) / dt);
    }

    private static double[] MulMatVec3(double[,] m, double[] v) =>
    [
        m[0, 0] * v[0] + m[0, 1] * v[1] + m[0, 2] * v[2],
        m[1, 0] * v[0] + m[1, 1] * v[1] + m[1, 2] * v[2],
        m[2, 0] * v[0] + m[2, 1] * v[1] + m[2, 2] * v[2]
    ];

    private static double[,] Mul3(double[,] a, double[,] b)
    {
        var c = new double[3, 3];
        for (var i = 0; i < 3; i++)
            for (var j = 0; j < 3; j++)
                c[i, j] = a[i, 0] * b[0, j] + a[i, 1] * b[1, j] + a[i, 2] * b[2, j];
        return c;
    }

    private static double[,] Transpose3(double[,] a) => new[,]
    {
        { a[0, 0], a[1, 0], a[2, 0] },
        { a[0, 1], a[1, 1], a[2, 1] },
        { a[0, 2], a[1, 2], a[2, 2] }
    };

    private static double[,] Add3(double[,] a, double[,] b)
    {
        var c = new double[3, 3];
        for (var i = 0; i < 3; i++)
            for (var j = 0; j < 3; j++)
                c[i, j] = a[i, j] + b[i, j];
        return c;
    }

    private static double[,]? Invert3(double[,] m)
    {
        double a = m[0, 0], b = m[0, 1], c = m[0, 2];
        double d = m[1, 0], e = m[1, 1], f = m[1, 2];
        double g = m[2, 0], h = m[2, 1], i = m[2, 2];

        var c00 = e * i - f * h;
        var c01 = -(d * i - f * g);
        var c02 = d * h - e * g;
        var det = a * c00 + b * c01 + c * c02;
        if (Math.Abs(det) < 1e-14)
            return null;

        var inv = 1.0 / det;
        return new[,]
        {
            { c00 * inv, -(b * i - c * h) * inv,  (b * f - c * e) * inv },
            { c01 * inv,  (a * i - c * g) * inv, -(a * f - c * d) * inv },
            { c02 * inv, -(a * h - b * g) * inv,  (a * e - b * d) * inv }
        };
    }
}
