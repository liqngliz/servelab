using ServeLab.Core.Calibration;
using ServeLab.Core.Detection;
using ServeLab.Core.Physics;

namespace ServeLab.Core.Tracking;

public sealed record ServerContactPrior(
    Vec3 FootWorld,
    Vec3 EstimatedContactWorld,
    double ContactHeightM,
    double ContactHeightSigmaM,
    double ContactPositionSigmaXM,
    double ContactPositionSigmaYM,
    PixelPoint? FootPixel,
    PixelPoint? PeakWristPixel,
    double PoseConfidence,
    int SampleCount,
    bool IsReliable);

/// <summary>
/// Estimates the server's 3D ground foot position and 3D contact-point / contact-height prior
/// from MoveNet MultiPose detections and calibrated 3D camera geometry (HANDOFF.md section 3 step 6).
/// </summary>
public static class ServerPoseEstimator
{
    public const double DefaultContactHeightM = 2.45;
    public const double DefaultJumpInMeters = 0.25;
    private const double WristToSweetSpotReachM = 0.50;

    public static ServerContactPrior Estimate(
        IReadOnlyList<FramePose> poses,
        double contactSeconds,
        DetectedCourtEnd serverEnd,
        CameraModel? camera,
        PixelPoint? contactPixel = null)
    {
        var fallbackX = serverEnd == DetectedCourtEnd.Far ? CourtGeometry.XFarBaseline - 0.15 : 0.15;
        var fallbackFoot = new Vec3(serverEnd == DetectedCourtEnd.Far ? CourtGeometry.XFarBaseline : 0.0, 0.0, 0.0);

        if (poses.Count == 0 || camera is null)
        {
            // Even without pose, if we have camera + contactPixel, project contact onto baseline + jump-in plane.
            if (camera is not null && contactPixel is { } cp)
            {
                var rayHit = camera.UnprojectToPlaneX(cp.U, cp.V, fallbackX);
                if (rayHit is { } rh && rh.Z is >= 1.60 and <= 3.60 && Math.Abs(rh.Y) <= 5.5)
                {
                    return new ServerContactPrior(
                        FootWorld: new Vec3(fallbackFoot.X, rh.Y, 0.0),
                        EstimatedContactWorld: rh,
                        ContactHeightM: rh.Z,
                        ContactHeightSigmaM: 0.22,
                        ContactPositionSigmaXM: 0.75,
                        ContactPositionSigmaYM: 0.45,
                        FootPixel: null,
                        PeakWristPixel: null,
                        PoseConfidence: 0.0,
                        SampleCount: 0,
                        IsReliable: false);
                }
            }

            return new ServerContactPrior(
                FootWorld: fallbackFoot,
                EstimatedContactWorld: new Vec3(fallbackX, 0.0, DefaultContactHeightM),
                ContactHeightM: DefaultContactHeightM,
                ContactHeightSigmaM: 0.35,
                ContactPositionSigmaXM: 0.90,
                ContactPositionSigmaYM: 1.50,
                FootPixel: null,
                PeakWristPixel: null,
                PoseConfidence: 0.0,
                SampleCount: 0,
                IsReliable: false);
        }

        // Gather candidate server poses around [-0.65 s .. +0.15 s] of contact.
        var matched = new List<(double T, PersonPose Person, PixelPoint FootPx, Vec3 FootWorld, double ArmRaise)>();
        var effectiveEnd = serverEnd;

        foreach (var fp in poses)
        {
            var dt = fp.TimestampSeconds - contactSeconds;
            if (dt < -0.70 || dt > 0.18 || fp.People.Count == 0)
                continue;

            PersonPose? bestPerson = null;
            var bestScore = double.NegativeInfinity;
            PixelPoint bestFootPx = default;
            Vec3 bestFootWorld = default;
            var bestArmRaise = double.NaN;

            foreach (var p in fp.People)
            {
                var minPersonScore = effectiveEnd == DetectedCourtEnd.Far ? 0.11 : 0.16;
                var minBoxH = effectiveEnd == DetectedCourtEnd.Far ? 0.032 : 0.05;
                if (p.Score < minPersonScore || p.BoxHeight < fp.FrameHeight * minBoxH)
                    continue;

                var footPx = ComputeFootPixel(p);
                var footWorldOpt = camera.UnprojectToPlaneZ(footPx.U, footPx.V, 0.0);
                if (footWorldOpt is not { } fw)
                    continue;

                if (Math.Abs(fw.Y) > 6.5)
                    continue;

                if (effectiveEnd == DetectedCourtEnd.Near && (fw.X < -3.0 || fw.X > 4.0))
                    continue;
                if (effectiveEnd == DetectedCourtEnd.Far && (fw.X < 19.5 || fw.X > 28.0))
                    continue;
                if (effectiveEnd == DetectedCourtEnd.Unknown && fw.X > 4.0 && fw.X < 19.5)
                    continue;

                var targetBaseX = effectiveEnd == DetectedCourtEnd.Far || (effectiveEnd == DetectedCourtEnd.Unknown && fw.X > CourtGeometry.XNet)
                    ? CourtGeometry.XFarBaseline
                    : 0.0;
                var distBaseline = Math.Abs(fw.X - targetBaseX);
                var armRaise = p.ArmRaiseRatio(0.12);

                var score = p.Score * 3.0 - distBaseline * 0.7;
                if (double.IsFinite(armRaise) && armRaise > 0.0)
                    score += Math.Min(armRaise, 0.8) * 2.5;

                if (contactPixel is { } cp)
                {
                    var dxNorm = Math.Abs(p.CenterX - cp.U) / Math.Max(1.0, fp.FrameWidth);
                    score -= dxNorm * 8.0;
                }

                if (score > bestScore)
                {
                    bestScore = score;
                    bestPerson = p;
                    bestFootPx = footPx;
                    bestFootWorld = fw;
                    bestArmRaise = armRaise;
                }
            }

            if (bestPerson is not null)
                matched.Add((fp.TimestampSeconds, bestPerson, bestFootPx, bestFootWorld, bestArmRaise));
        }

        if (matched.Count == 0)
        {
            // No server pose detected near baseline; use contactPixel ray if available.
            if (contactPixel is { } cp)
            {
                var rayHit = camera.UnprojectToPlaneX(cp.U, cp.V, fallbackX);
                if (rayHit is { } rh && rh.Z is >= 1.60 and <= 3.60 && Math.Abs(rh.Y) <= 5.5)
                {
                    return new ServerContactPrior(
                        FootWorld: new Vec3(fallbackFoot.X, rh.Y, 0.0),
                        EstimatedContactWorld: rh,
                        ContactHeightM: rh.Z,
                        ContactHeightSigmaM: 0.22,
                        ContactPositionSigmaXM: 0.75,
                        ContactPositionSigmaYM: 0.45,
                        FootPixel: null,
                        PeakWristPixel: null,
                        PoseConfidence: 0.0,
                        SampleCount: 0,
                        IsReliable: false);
                }
            }

            return new ServerContactPrior(
                FootWorld: fallbackFoot,
                EstimatedContactWorld: new Vec3(fallbackX, 0.0, DefaultContactHeightM),
                ContactHeightM: DefaultContactHeightM,
                ContactHeightSigmaM: 0.35,
                ContactPositionSigmaXM: 0.90,
                ContactPositionSigmaYM: 1.50,
                FootPixel: null,
                PeakWristPixel: null,
                PoseConfidence: 0.0,
                SampleCount: 0,
                IsReliable: false);
        }

        // Prefer planted stance frames [-0.60 s .. -0.08 s] before jump-off so airborne ankles don't bias ground unprojection.
        var stance = matched.Where(m => m.T <= contactSeconds - 0.08).ToList();
        if (stance.Count == 0)
            stance = matched;

        var footX = Median(stance.Select(s => s.FootWorld.X));
        var footY = Median(stance.Select(s => s.FootWorld.Y));
        var footU = Median(stance.Select(s => s.FootPx.U));
        var footV = Median(stance.Select(s => s.FootPx.V));
        var footWorld = new Vec3(footX, footY, 0.0);
        var footPixel = new PixelPoint(footU, footV);

        if (effectiveEnd == DetectedCourtEnd.Unknown)
            effectiveEnd = footX > CourtGeometry.XNet ? DetectedCourtEnd.Far : DetectedCourtEnd.Near;

        // Clamp stance X to plausible serving baseline region (a server cannot legally stand >0.35 m inside court).
        var baseLineX = effectiveEnd == DetectedCourtEnd.Far ? CourtGeometry.XFarBaseline : 0.0;
        var clampedFootX = effectiveEnd == DetectedCourtEnd.Far
            ? Math.Clamp(footX, baseLineX - 0.35, baseLineX + 0.90)
            : Math.Clamp(footX, baseLineX - 0.90, baseLineX + 0.35);
        var jumpDir = effectiveEnd == DetectedCourtEnd.Far ? -1.0 : 1.0;
        var contactPlaneX = clampedFootX + jumpDir * DefaultJumpInMeters;

        // Find highest wrist pixel near contact [-0.30 s .. +0.12 s] as racket-region anchor
        // (wider look-behind catches overhead peak even when VisualContactSeconds is ~80-120 ms late).
        PixelPoint? peakWristPx = null;
        var bestWristY = double.PositiveInfinity;
        foreach (var m in matched)
        {
            var dtW = m.T - contactSeconds;
            if (dtW < -0.32 || dtW > 0.12)
                continue;
            var w = HighestConfidentWrist(m.Person, 0.14);
            if (w is { } wp && wp.V < bestWristY)
            {
                bestWristY = wp.V;
                peakWristPx = wp;
            }
        }

        // Compute 3D contact point & height: prefer BallTracker's contactPixel intersected with X = contactPlaneX.
        var contactWorld = new Vec3(contactPlaneX, footY, DefaultContactHeightM);
        var contactHeight = DefaultContactHeightM;
        var heightSigma = 0.30;
        var posSigmaX = 0.55;
        var posSigmaY = 0.35;

        // Underarm serves (owner decision 14 Dec 2026): a contact below 1.65 m is accepted only when no wrist near contact
        // is raised above it, so a stray low ball pixel cannot pull an overhead serve's prior down.
        var wristTopZ = peakWristPx is { } pw ? camera.UnprojectToPlaneX(pw.U, pw.V, contactPlaneX)?.Z : null;
        if (contactPixel is { } cpx)
        {
            var hit = camera.UnprojectToPlaneX(cpx.U, cpx.V, contactPlaneX);
            var heightOk = hit is { } hz && (hz.Z is >= 1.65 and <= 3.55
                || (hz.Z is >= PhysicsConstants.MinContactHeightM and < 1.65 && wristTopZ is { } wz && wz <= hz.Z + 0.35));
            if (heightOk && hit is { } h && Math.Abs(h.Y - footY) <= 2.2)
            {
                contactWorld = h;
                contactHeight = h.Z;
                heightSigma = 0.16;
                posSigmaX = 0.45;
                posSigmaY = 0.28;
            }
        }

        // Fallback to highest raised wrist + racket reach if contactPixel was unavailable or out of range.
        if (heightSigma > 0.20 && peakWristPx is { } wpx)
        {
            var wristHit = camera.UnprojectToPlaneX(wpx.U, wpx.V, contactPlaneX);
            if (wristHit is { } wh && wh.Z is >= 1.25 and <= 2.95)
            {
                contactHeight = Math.Clamp(wh.Z + WristToSweetSpotReachM, 1.75, 3.40);
                contactWorld = new Vec3(contactPlaneX, wh.Y, contactHeight);
                heightSigma = 0.22;
                posSigmaX = 0.50;
                posSigmaY = 0.35;
            }
        }

        var meanConf = matched.Average(m => m.Person.Score);
        var minRelConf = effectiveEnd == DetectedCourtEnd.Far ? 0.15 : 0.22;
        var reliable = stance.Count >= 1 && meanConf >= minRelConf && Math.Abs(footX - baseLineX) <= 2.4;

        return new ServerContactPrior(
            FootWorld: footWorld,
            EstimatedContactWorld: contactWorld,
            ContactHeightM: contactHeight,
            ContactHeightSigmaM: heightSigma,
            ContactPositionSigmaXM: reliable ? posSigmaX : 0.80,
            ContactPositionSigmaYM: reliable ? posSigmaY : 0.65,
            FootPixel: footPixel,
            PeakWristPixel: peakWristPx,
            PoseConfidence: meanConf,
            SampleCount: matched.Count,
            IsReliable: reliable);
    }

    private static PixelPoint ComputeFootPixel(PersonPose p)
    {
        if (p.Keypoints.Count >= CocoKeypoint.Count)
        {
            var la = p.Keypoints[CocoKeypoint.LeftAnkle];
            var ra = p.Keypoints[CocoKeypoint.RightAnkle];
            const double minScore = 0.16;
            if (la.Score >= minScore && ra.Score >= minScore)
            {
                // Midpoint horizontally, lower ankle vertically (planted foot).
                return new PixelPoint(0.5 * (la.X + ra.X), Math.Max(la.Y, ra.Y));
            }
            if (la.Score >= minScore)
                return new PixelPoint(la.X, la.Y);
            if (ra.Score >= minScore)
                return new PixelPoint(ra.X, ra.Y);
        }

        return new PixelPoint(p.CenterX, p.BottomY);
    }

    private static PixelPoint? HighestConfidentWrist(PersonPose p, double minScore)
    {
        if (p.Keypoints.Count < CocoKeypoint.Count)
            return null;

        var lw = p.Keypoints[CocoKeypoint.LeftWrist];
        var rw = p.Keypoints[CocoKeypoint.RightWrist];
        PixelPoint? best = null;
        if (lw.Score >= minScore)
            best = new PixelPoint(lw.X, lw.Y);
        if (rw.Score >= minScore && (best is null || rw.Y < best.Value.V))
            best = new PixelPoint(rw.X, rw.Y);
        return best;
    }

    private static double Median(IEnumerable<double> values)
    {
        var arr = values.OrderBy(v => v).ToArray();
        if (arr.Length == 0) return double.NaN;
        return arr.Length % 2 == 1
            ? arr[arr.Length / 2]
            : 0.5 * (arr[arr.Length / 2 - 1] + arr[arr.Length / 2]);
    }
}
