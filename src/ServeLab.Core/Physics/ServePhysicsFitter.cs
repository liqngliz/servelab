using ServeLab.Core.Audio;
using ServeLab.Core.Calibration;
using ServeLab.Core.Detection;
using ServeLab.Core.Tracking;

namespace ServeLab.Core.Physics;

public sealed record ServeFitInput(
    IReadOnlyList<TrackedBallPoint> FlightPoints,
    IReadOnlyList<TrackedBallPoint> PostBouncePoints,
    CameraModel RepresentativeCamera,
    DetectedCourtEnd ServerEnd,
    ServerContactPrior PosePrior,
    ServeTimingResult Timing,
    IReadOnlyList<(int FrameIndex, double TimestampSeconds, CameraModel? Camera)>? FrameCameras = null,
    double? LastTossSeconds = null,
    PixelPoint? BouncePixel = null,
    Vec3? BounceWorldHint = null,
    bool NetFaultHint = false,
    bool IsStabilizedCamera = false,
    double? SessionReadoutSeconds = null,
    double LiftScale = 1.0,
    CourtSurface? Surface = null,
    bool ObservedBounceBeyondNet = false);

public sealed record ServeFitResult(
    bool IsValid,
    bool Converged,
    double SpeedKmh,
    double SpeedSigmaKmh,
    double LaunchAngleDeg,
    double LaunchAngleSigmaDeg,
    double AzimuthDeg,
    double TopspinRpm,
    double SidespinRpm,
    double TotalSpinRpm,
    double SpinSigmaRpm,
    double ContactHeightM,
    double ContactHeightSigmaM,
    Vec3 ContactWorld,
    double ContactTimeSeconds,
    double ReadoutTimeSeconds,
    double? BounceTimeSeconds,
    Vec3? BounceWorld,
    double? BounceFromNetM,
    double? BounceFromCentreM,
    double? NetClearanceM,
    bool IsNetFault,
    bool IsIn,
    string CallDetail,
    double ReprojectionRmsPx,
    int InlierCount,
    int Iterations,
    IReadOnlyList<Vec3> FittedPathWorld,
    double? FlightAverageSpeedKmh = null,
    double? FlightEndSpeedKmh = null,
    double? BounceSigmaNetM = null,
    double? BounceSigmaCentreM = null,
    bool IsCloseCall = false,
    IReadOnlyList<double>? FittedPathTimes = null,
    bool SpeedAtLimit = false,
    bool SpinAtLimit = false,
    double SpinDataFraction = 0.0,
    bool ContactTimeAtLimit = false)
{
    /// <summary>
    /// Spin counts as measured when speed and both spin components are inside their bounds and the video, not the
    /// spin priors, supplies at least <see cref="ServePhysicsFitter.MinSpinDataFraction"/> of the total-spin information.
    /// </summary>
    public bool SpinMeasured => IsValid && !SpeedAtLimit && !SpinAtLimit && SpinDataFraction >= ServePhysicsFitter.MinSpinDataFraction;
}

/// <summary>
/// Pure C# 3D physics-constrained Levenberg-Marquardt serve trajectory fitter with Huber robust loss,
/// rolling-shutter row-readout parameter, per-frame camera projection, and Jacobian + aerodynamic model uncertainty
/// (HANDOFF.md section 3 steps 8 & 9).
/// Simulates both Near and Far serves in canonical +X coordinates using exact 180-deg court symmetry.
/// </summary>
public static class ServePhysicsFitter
{
    private const int ParamCount = 10;

    /// <summary>Upper bound of the fitted launch speed (72 m/s); a fit at this bound did not find the serve.</summary>
    public const double MaxLaunchSpeedKmh = 72.0 * 3.6;

    /// <summary>Lower bound of the fitted launch speed (10 m/s); a fit at this bound did not find the serve either.</summary>
    public const double MinLaunchSpeedKmh = 10.0 * 3.6;

    /// <summary>A fitted value within this fraction of a bound's parameter step counts as sitting on the bound.</summary>
    private const double BoundSlackSteps = 2.0;

    /// <summary>
    /// Spin is shown as measured only when the video supplies at least this share of the total-spin information:
    /// 1 - posterior variance / prior variance along the spin direction (judgement value, 13 Dec 2026).
    /// </summary>
    public const double MinSpinDataFraction = 0.5;

    private const double TopspinPriorRpm = 850.0;
    private const double TopspinPriorSigmaRpm = 950.0;
    private const double SidespinPriorSigmaRpm = 1800.0;
    private const double FitDt = 0.004;
    private const double FinalDt = 0.002;
    private const double DefaultReadoutSeconds = 0.012;
    private const double HuberDelta = 2.15;
    private const double NetContactToleranceM = PhysicsConstants.Radius * 0.4;
    private const double ServiceBoxLengthM = CourtGeometry.XFarServiceLine - CourtGeometry.XNet; // 6.40 m
    private const double LineToleranceM = 0.07; // 5 cm line width + ball contact patch

    /// <summary>A landing whose call changes within this many bounce sigmas is reported as close (owner decision 12 Dec 2026).</summary>
    public const double CloseCallSigmas = 1.5;

    // Parameter indices in canonical serve coordinates (+X down court from server baseline at X=0):
    // 0: vMs (m/s), 1: elevDeg, 2: azimDeg, 3: topspinRpm, 4: sidespinRpm,
    // 5: x0M, 6: y0M, 7: h0M, 8: t0Sec, 9: readoutSec
    private static readonly double[] ParamMin = [10.0, -14.0, -28.0, 0.0, -3500.0, -1.2, -5.2, PhysicsConstants.MinContactHeightM, -100.0, 0.0];
    private static readonly double[] ParamMax = [72.0,  36.0,  28.0, 4500.0,  3500.0,  1.0,  5.2, 3.60, 1e6,    0.032];
    private static readonly double[] DiffStep = [0.06,  0.03,  0.03,  25.0,    25.0,   0.015, 0.015, 0.012, 0.0015, 0.001];

    public static ServeFitResult Fit(ServeFitInput input)
    {
        if (input.FlightPoints.Count < 3)
            return Invalid();

        var surface = input.Surface ?? CourtSurface.Hard;
        var isFar = input.ServerEnd == DetectedCourtEnd.Far;
        var camRep = input.RepresentativeCamera;
        var scaleH = camRep.ImageHeight / 720.0;
        var baseSigmaPx = Math.Max(1.6, 2.05 * scaleH);

        // Build lookup from FrameIndex -> CameraModel so handheld motion is modeled per frame.
        var camByFrame = new Dictionary<int, CameraModel>();
        if (input.FrameCameras is not null)
        {
            foreach (var (fi, _, cam) in input.FrameCameras)
            {
                if (cam is not null)
                    camByFrame[fi] = cam;
            }
        }

        // Convert flight observations + optional early post-bounce observations (only when clearly rising past net).
        var flightObs = new List<Obs2D>(input.FlightPoints.Count + 6);
        foreach (var pt in input.FlightPoints)
        {
            var cam = camByFrame.GetValueOrDefault(pt.FrameIndex, camRep);
            var sig = baseSigmaPx / Math.Sqrt(Math.Clamp(pt.Confidence, 0.35, 1.0));
            flightObs.Add(new Obs2D(pt.TimestampSeconds, pt.X, pt.Y, sig, cam, IsPostBounce: false));
        }

        var usePostBounce = ShouldUsePostBounce(input);
        var tBounceRef = input.Timing.BounceSeconds ?? input.FlightPoints[^1].TimestampSeconds;
        if (usePostBounce)
        {
            var maxPost = Math.Min(6, input.PostBouncePoints.Count);
            for (var i = 0; i < maxPost; i++)
            {
                var pt = input.PostBouncePoints[i];
                var cam = camByFrame.GetValueOrDefault(pt.FrameIndex, camRep);
                // Propagate bounce-model (e, mu) velocity uncertainty linearly with elapsed time after bounce:
                // early post-bounce frames tightly anchor the bounce vertex, while later frames near apex carry less weight.
                var dtAfter = Math.Max(0.0, pt.TimestampSeconds - tBounceRef);
                var sig = double.Hypot(baseSigmaPx * 1.45, 21.0 * scaleH * dtAfter)
                          / Math.Sqrt(Math.Clamp(pt.Confidence, 0.35, 1.0));
                flightObs.Add(new Obs2D(pt.TimestampSeconds, pt.X, pt.Y, sig, cam, IsPostBounce: true));
            }
        }

        // Canonicalize pose prior & bounce hint into +X serve frame.
        var priorContactCanon = ToCanonical(input.PosePrior.EstimatedContactWorld, isFar);
        var priorX0 = Math.Clamp(priorContactCanon.X, -0.75, 0.55);
        var priorY0 = Math.Clamp(priorContactCanon.Y, -4.8, 4.8);
        var priorH0 = Math.Clamp(input.PosePrior.ContactHeightM, PhysicsConstants.MinContactHeightM, 3.45);
        var sigX0 = Math.Clamp(input.PosePrior.ContactPositionSigmaXM, 0.25, 0.40);
        var sigY0 = Math.Clamp(input.PosePrior.ContactPositionSigmaYM, 0.20, 1.50);
        var sigH0 = Math.Clamp(input.PosePrior.ContactHeightSigmaM, 0.12, 0.45);

        // Contact-time prior: tight when audio or tight toss-flight bracket exists; wide & free to slide earlier when no toss!
        var tFirstFlight = input.FlightPoints[0].TimestampSeconds;
        var hasTightToss = input.LastTossSeconds.HasValue && tFirstFlight - input.LastTossSeconds.Value is > 0.0 and <= 0.12;
        var priorT0 = input.Timing.ContactSeconds;
        double sigT0;
        double t0Min, t0Max;
        if (input.Timing.AudioContactAccepted)
        {
            sigT0 = Math.Clamp(input.Timing.ContactSigmaSeconds, 0.004, 0.020);
            t0Min = priorT0 - 0.08;
            t0Max = Math.Min(tFirstFlight + 0.02, priorT0 + 0.08);
        }
        else if (hasTightToss)
        {
            sigT0 = Math.Clamp(input.Timing.ContactSigmaSeconds, 0.012, 0.045);
            t0Min = input.LastTossSeconds!.Value - 0.04;
            t0Max = tFirstFlight + 0.015;
        }
        else
        {
            // No toss or audio contact: VisualContactSeconds is just ~0.5 frame before firstFlight, which is typically
            // 70-120 ms after true contact when blurred early frames are missed. Center weak prior ~85 ms earlier
            // with wide sigma so 3D baseline X0 + flight rays determine t0 without pulling speed up / bounce long.
            priorT0 = tFirstFlight - UnbracketedContactLeadSeconds;
            sigT0 = UnbracketedContactSigmaSeconds;
            t0Min = tFirstFlight - 0.28;
            t0Max = tFirstFlight + 0.005;
        }

        var priorReadout = input.SessionReadoutSeconds ?? (input.IsStabilizedCamera ? 0.006 : DefaultReadoutSeconds);
        var sigReadout = input.SessionReadoutSeconds.HasValue ? 0.003 : (input.IsStabilizedCamera ? 0.012 : 0.008);

        // Optional bounce pixel & bounce time observations.
        // Only trust 2D linear-tangent visual BouncePixel / BounceTime when the frame gap bracketing the bounce vertex
        // (on either side) is tight (<= 80 ms); across wider gaps, linear tangents ignore gravity curvature on both arcs
        // and systematically intersect too high on screen (too long in depth).
        var bounceGapSec = input.PostBouncePoints.Count > 0
            ? Math.Max(
                input.PostBouncePoints[0].TimestampSeconds - input.FlightPoints[^1].TimestampSeconds,
                input.FlightPoints.Count >= 2 ? input.FlightPoints[^1].TimestampSeconds - input.FlightPoints[^2].TimestampSeconds : 0.0)
            : double.NaN;
        var wideGapWithPost = usePostBounce && double.IsFinite(bounceGapSec) && bounceGapSec > 0.080;
        var useBouncePx = !wideGapWithPost && input.BouncePixel.HasValue && !input.NetFaultHint &&
                          (input.BounceWorldHint is null || ToCanonical(input.BounceWorldHint.Value, isFar).X >= CourtGeometry.XNet - 0.5);
        var bouncePxSigma = usePostBounce ? baseSigmaPx * 2.0 : baseSigmaPx * 1.35;
        var bounceCam = input.Timing.BounceSeconds.HasValue && input.FrameCameras is not null
            ? LookupCamera(input.FrameCameras, input.Timing.BounceSeconds.Value) ?? camRep
            : camRep;
        var useBounceTime = (!wideGapWithPost || input.Timing.AudioBounceAccepted) &&
                            input.Timing.BounceSeconds.HasValue && !input.NetFaultHint &&
                            input.Timing.BounceSeconds.Value > tFirstFlight + 0.12;
        var bounceTimeSig = input.Timing.AudioBounceAccepted
            ? Math.Clamp(input.Timing.BounceSigmaSeconds ?? 0.008, 0.005, 0.020)
            : usePostBounce
                ? Math.Clamp((input.Timing.BounceSigmaSeconds ?? 0.022) * 2.2, 0.035, 0.075)
                : Math.Clamp((input.Timing.BounceSigmaSeconds ?? 0.022) * 1.4, 0.018, 0.060);

        var ctx = new FitContext(
            Obs: flightObs,
            IsFar: isFar,
            Surface: surface,
            LiftScale: Math.Clamp(input.LiftScale, 0.75, 1.25),
            UseBouncePixel: useBouncePx,
            BouncePixel: input.BouncePixel ?? default,
            BouncePixelSigma: bouncePxSigma,
            BounceCam: bounceCam,
            UseBounceTime: useBounceTime,
            BounceTimeSec: input.Timing.BounceSeconds ?? 0.0,
            BounceTimeSigma: bounceTimeSig,
            ObservedBounceBeyondNet: input.ObservedBounceBeyondNet && !input.NetFaultHint,
            NetFaultHint: input.NetFaultHint,
            PriorX0: priorX0, SigX0: sigX0,
            PriorY0: priorY0, SigY0: sigY0,
            PriorH0: priorH0, SigH0: sigH0,
            PriorT0: priorT0, SigT0: sigT0,
            T0Min: t0Min, T0Max: t0Max,
            PriorReadout: priorReadout, SigReadout: sigReadout,
            NeedBounceInSim: usePostBounce || useBouncePx || useBounceTime);

        var maxObsTime = flightObs[^1].T;
        var tMaxSim = Math.Clamp(maxObsTime - t0Min + 0.35, 0.90, 2.40);
        var scratchPath = new Vec3[(int)(tMaxSim / FitDt) + 16];

        // 1. Multi-seed initialization so LM always starts in the global basin (handles fast D1, kick, slow, and net faults).
        var seeds = BuildInitialSeeds(input, ctx, isFar, priorX0, priorY0, priorH0, priorT0, priorReadout);
        double[]? bestP = null;
        var bestCost = double.PositiveInfinity;
        var bestIter = 0;
        var bestConv = false;

        // Evaluate all seeds quickly, then run full LM on top 2 distinct seeds.
        var rankedSeeds = new List<(double Cost, double[] P)>(seeds.Count);
        foreach (var seed in seeds)
        {
            ClampParams(seed, ctx);
            var r = EvaluateResiduals(seed, ctx, FitDt, tMaxSim, scratchPath, applyHuber: true);
            rankedSeeds.Add((SumSq(r), seed));
        }
        rankedSeeds.Sort((a, b) => a.Cost.CompareTo(b.Cost));

        var startsToRun = rankedSeeds.Count;
        for (var s = 0; s < startsToRun; s++)
        {
            var (pSol, cost, iters, conv) = RunLevenbergMarquardt(rankedSeeds[s].P, ctx, FitDt, tMaxSim, scratchPath, maxIterations: 32);
            if (cost < bestCost)
            {
                bestCost = cost;
                bestP = pSol;
                bestIter = iters;
                bestConv = conv;
            }
        }

        if (bestP is null)
            return Invalid();

        // 2. Final high-resolution RK4 evaluation (dt = 0.002 s) + Jacobian uncertainty!
        var finalBuf = new Vec3[(int)(tMaxSim / FinalDt) + 16];
        var finalSim = SimulateCanonical(bestP, ctx.Surface, ctx.LiftScale, FinalDt, Math.Max(tMaxSim, 2.0), doBounce: true, finalBuf);

        // Physical consistency refit for net faults: if the fitted path itself hits the net (or lands short
        // of the net when visual tracking already flagged a net hit, e.g. post-net drop frames pulling the arc
        // down) and no verified post-net court bounce was observed, drop bounce anchors and trim post-net frames.
        for (var netPass = 0; netPass < 2; netPass++)
        {
            var curNetClearance = finalSim.HasNet ? finalSim.ZNet - CourtGeometry.NetHeightAtY(finalSim.YNet) : (double?)null;
            var landedShortOnNetHint = input.NetFaultHint && finalSim.HasLand && finalSim.XLand < CourtGeometry.XNet;
            if ((!(curNetClearance < -NetContactToleranceM) && !landedShortOnNetHint) || ctx.ObservedBounceBeyondNet)
                break;

            var curFlightOnly = ctx.Obs.Where(o => !o.IsPostBounce).ToList();
            var preNetObs = curNetClearance < -NetContactToleranceM && finalSim.HasNet
                ? curFlightOnly.Where(o => o.T <= bestP[8] + finalSim.TNet + 0.010).ToList()
                : curFlightOnly;

            var hasPostNetTrim = preNetObs.Count >= 6 && preNetObs.Count < curFlightOnly.Count;
            var dropAnchors = netPass == 0 && (ctx.UseBouncePixel || ctx.UseBounceTime || ctx.Obs.Any(o => o.IsPostBounce));
            if (!dropAnchors && !hasPostNetTrim)
                break;

            var netObs = hasPostNetTrim ? preNetObs : curFlightOnly;
            var netCtx = ctx with
            {
                Obs = netObs,
                UseBouncePixel = false,
                UseBounceTime = false,
                ObservedBounceBeyondNet = false,
                NeedBounceInSim = false
            };
            var netSeeds = BuildInitialSeeds(input with { BounceWorldHint = null }, netCtx, isFar, priorX0, priorY0, priorH0, priorT0, priorReadout);
            netSeeds.Insert(0, (double[])bestP.Clone());

            double[]? netBestP = null;
            var netBestCost = double.PositiveInfinity;
            var netBestIter = 0;
            var netBestConv = false;
            for (var ns = 0; ns < Math.Min(3, netSeeds.Count); ns++)
            {
                ClampParams(netSeeds[ns], netCtx);
                var (pSol, cost, iters, conv) = RunLevenbergMarquardt(netSeeds[ns], netCtx, FitDt, tMaxSim, scratchPath, maxIterations: 28);
                if (cost < netBestCost)
                {
                    netBestCost = cost;
                    netBestP = pSol;
                    netBestIter = iters;
                    netBestConv = conv;
                }
            }

            if (netBestP is null)
                break;

            bestP = netBestP;
            bestIter = netBestIter;
            bestConv = netBestConv;
            ctx = netCtx;
            finalSim = SimulateCanonical(bestP, ctx.Surface, ctx.LiftScale, FinalDt, Math.Max(tMaxSim, 2.0), doBounce: true, finalBuf);
        }

        // Compute Jacobian covariance at optimum using Huber weights from final residuals.
        var (speedSigKmh, elevSigDeg, spinSigRpm, heightSigM, rmsPx, inliers, covariance, spinDataFraction) =
            EstimateUncertaintyAndRms(bestP, ctx, FinalDt, tMaxSim, finalBuf);
        var speedAtLimit = AtBound(bestP, 0, ctx);
        var spinAtLimit = AtBound(bestP, 3, ctx) || AtBound(bestP, 4, ctx);

        // Extract physical quantities and transform canonical points back to world coordinates.
        var speedKmh = bestP[0] * 3.6;
        var elevDeg = bestP[1];
        var azimDeg = bestP[2];
        var topspinRpm = bestP[3];
        var sidespinRpm = bestP[4];
        var totalSpinRpm = double.Hypot(topspinRpm, sidespinRpm);
        var contactCanon = new Vec3(bestP[5], bestP[6], bestP[7]);
        var contactWorld = FromCanonical(contactCanon, isFar);
        var contactTime = bestP[8];
        var readoutTime = bestP[9];

        // Classify net fault vs court landing & In/Fault from the fitted 3D physics trajectory!
        var netClearance = finalSim.HasNet
            ? finalSim.ZNet - CourtGeometry.NetHeightAtY(finalSim.YNet)
            : (double?)null;

        // Ball hits the net if its fitted center crosses X = 11.885 m below net tape minus half a ball radius.
        var isNetFault = netClearance < -NetContactToleranceM;

        Vec3? bounceWorld = null;
        double? bounceFromNet = null;
        double? bounceFromCentre = null;
        double? bounceTime = null;
        bool isIn;
        string callDetail;
        double? bounceSigmaNet = null;
        double? bounceSigmaCentre = null;
        var isCloseCall = false;

        if (isNetFault && finalSim.HasNet)
        {
            var netCanon = new Vec3(CourtGeometry.XNet, finalSim.YNet, Math.Max(0.0, finalSim.ZNet));
            bounceWorld = FromCanonical(netCanon, isFar);
            bounceFromNet = 0.0;
            bounceFromCentre = -bounceWorld.Value.Y;
            bounceTime = contactTime + finalSim.TNet;
            isIn = false;
            callDetail = "net";
        }
        else if (finalSim.HasLand)
        {
            var landCanon = new Vec3(finalSim.XLand, finalSim.YLand, PhysicsConstants.Radius);
            bounceWorld = FromCanonical(landCanon, isFar);
            bounceFromNet = finalSim.XLand - CourtGeometry.XNet;
            bounceFromCentre = -bounceWorld.Value.Y;
            bounceTime = contactTime + finalSim.TLand;

            (isIn, callDetail) = ClassifyLanding(bounceFromNet.Value, bounceWorld.Value.Y, contactWorld.Y, isFar);

            if (covariance is not null &&
                EstimateBounceSigma(bestP, ctx, finalSim, covariance, Math.Max(tMaxSim, 2.0)) is { } bounceSigma)
            {
                bounceSigmaNet = bounceSigma.NetM;
                bounceSigmaCentre = bounceSigma.CentreM;
                isCloseCall = IsCloseLanding(bounceFromNet.Value, bounceWorld.Value.Y, contactWorld.Y, isFar, isIn,
                    CloseCallSigmas * bounceSigma.NetM, CloseCallSigmas * bounceSigma.CentreM);
            }
        }
        else
        {
            isIn = false;
            callDetail = "unknown";
        }

        // Sample fitted 3D world trajectory every ~15 ms for replay visualization.
        var pathWorld = new List<Vec3>(80);
        var pathTimes = new List<double>(80);
        var pathEndT = isNetFault && finalSim.HasNet
            ? finalSim.TNet
            : (finalSim.HasLand ? Math.Min(finalSim.TLand + 0.45, finalSim.StepCount * FinalDt) : finalSim.StepCount * FinalDt);
        var stride = Math.Max(1, (int)Math.Round(0.015 / FinalDt));
        var maxIdx = Math.Min(finalSim.StepCount - 1, (int)(pathEndT / FinalDt));
        for (var idx = 0; idx <= maxIdx; idx += stride)
        {
            pathWorld.Add(FromCanonical(finalBuf[idx], isFar));
            pathTimes.Add(contactTime + idx * FinalDt);
        }
        if (maxIdx > 0 && maxIdx % stride != 0)
        {
            pathWorld.Add(FromCanonical(finalBuf[maxIdx], isFar));
            pathTimes.Add(contactTime + maxIdx * FinalDt);
        }

        return new ServeFitResult(
            IsValid: true,
            Converged: bestConv,
            SpeedKmh: speedKmh,
            SpeedSigmaKmh: speedSigKmh,
            LaunchAngleDeg: elevDeg,
            LaunchAngleSigmaDeg: elevSigDeg,
            AzimuthDeg: azimDeg,
            TopspinRpm: topspinRpm,
            SidespinRpm: sidespinRpm,
            TotalSpinRpm: totalSpinRpm,
            SpinSigmaRpm: spinSigRpm,
            ContactHeightM: bestP[7],
            ContactHeightSigmaM: heightSigM,
            ContactWorld: contactWorld,
            ContactTimeSeconds: contactTime,
            ReadoutTimeSeconds: readoutTime,
            BounceTimeSeconds: bounceTime,
            BounceWorld: bounceWorld,
            BounceFromNetM: bounceFromNet,
            BounceFromCentreM: bounceFromCentre,
            NetClearanceM: netClearance,
            IsNetFault: isNetFault,
            IsIn: isIn,
            CallDetail: callDetail,
            ReprojectionRmsPx: rmsPx,
            InlierCount: inliers,
            Iterations: bestIter,
            FittedPathWorld: pathWorld,
            FlightAverageSpeedKmh: isNetFault ? null : ComputeFlightAverageSpeed(finalSim, finalBuf),
            FlightEndSpeedKmh: isNetFault ? finalSim.SpeedAtNetMs * 3.6
                : finalSim.HasLand ? finalSim.SpeedAtLandingMs * 3.6 : null,
            BounceSigmaNetM: bounceSigmaNet,
            BounceSigmaCentreM: bounceSigmaCentre,
            IsCloseCall: isCloseCall,
            FittedPathTimes: pathTimes,
            SpeedAtLimit: speedAtLimit,
            SpinAtLimit: spinAtLimit,
            SpinDataFraction: spinDataFraction,
            ContactTimeAtLimit: contactTime <= t0Min + 0.004 || contactTime >= t0Max - 0.004);
    }

    /// <summary>
    /// Session-level rolling shutter calibration (HANDOFF.md step 8 & 9):
    /// returns median readout time across well-constrained serves if >= 3 converged fits exist.
    /// </summary>
    public static double? EstimateSessionReadoutSeconds(IReadOnlyList<ServeFitResult> fits)
    {
        var good = fits
            .Where(f => f.IsValid && f.Converged && f.InlierCount >= 6 && f.ReprojectionRmsPx <= 6.0)
            .Select(f => f.ReadoutTimeSeconds)
            .OrderBy(v => v)
            .ToArray();
        if (good.Length < 3)
            return null;
        return good.Length % 2 == 1 ? good[good.Length / 2] : 0.5 * (good[good.Length / 2 - 1] + good[good.Length / 2]);
    }

    private static (bool IsIn, string Detail) ClassifyLanding(
        double bounceFromNetM,
        double bounceWorldY,
        double contactWorldY,
        bool isFar)
    {
        if (bounceFromNetM < 0.0)
            return (false, "short");
        if (bounceFromNetM > ServiceBoxLengthM + LineToleranceM)
            return (false, "long");
        if (Math.Abs(bounceWorldY) > CourtGeometry.HalfSinglesWidth + LineToleranceM)
            return (false, "wide");

        // Diagonal service-box check: server on one side of centre mark (|Y| >= 0.35 m) must land on opposite side.
        // Allow 0.14 m tolerance across centre service line for line width + lateral calibration uncertainty on T serves.
        if (Math.Abs(contactWorldY) >= 0.35)
        {
            var sameSideOfCentre = (contactWorldY > 0.0 && bounceWorldY > 0.14) ||
                                   (contactWorldY < 0.0 && bounceWorldY < -0.14);
            if (sameSideOfCentre)
                return (false, "wide");
        }

        // In-box placement descriptor (T / body / wide)
        var absY = Math.Abs(bounceWorldY);
        var zone = absY <= 1.25 ? "T" : (absY >= 2.75 ? "wide" : "body");
        return (true, zone);
    }

    private static bool ShouldUsePostBounce(ServeFitInput input)
    {
        if (input.NetFaultHint || input.PostBouncePoints.Count < 2)
            return false;

        if (input.BounceWorldHint is { } bw)
        {
            var canonX = ToCanonical(bw, input.ServerEnd == DetectedCourtEnd.Far).X;
            if (canonX < CourtGeometry.XNet + 0.5)
                return false;
        }

        // Verify early post-bounce points are actually rising off the court (not dropping into net mesh or past-apex tail).
        var p0 = input.PostBouncePoints[0];
        var pLast = input.PostBouncePoints[Math.Min(3, input.PostBouncePoints.Count - 1)];
        var dt = pLast.TimestampSeconds - p0.TimestampSeconds;
        if (dt <= 0.01)
            return false;
        var vy = (pLast.Y - p0.Y) / dt;
        var maxDown = input.ServerEnd == DetectedCourtEnd.Far
            ? input.RepresentativeCamera.ImageHeight * 0.12
            : 0.0;
        return vy <= maxDown;
    }

    /// <summary>Pose contact heights below this add upward-launch starting points (underarm serves, 14 Dec 2026).</summary>
    /// <summary>
    /// Impact-time prior with no impact sound and no toss point bracketing the impact: this long before the first
    /// tracked flight point (median 85 ms on the near-end validation clips, range 34-169 ms).
    /// </summary>
    public static double UnbracketedContactLeadSeconds { get; set; } = 0.085;

    /// <summary>
    /// Spread of that prior (s). 0.45 s let the fit drift late by 40-55 ms on five serves; 0.05 s (contact audit
    /// 18 Dec 2026, near-end clips): impact error p90 33 ms, speed within 15% 59/70 vs 58/70, no serve over 30%.
    /// </summary>
    public static double UnbracketedContactSigmaSeconds { get; set; } = 0.05;

    public const double UnderarmContactHeightM = 1.65;

    private static List<double[]> BuildInitialSeeds(
        ServeFitInput input,
        FitContext ctx,
        bool isFar,
        double x0,
        double y0,
        double h0,
        double t0,
        double readout)
    {
        var seeds = new List<double[]>(4);

        if (input.BounceWorldHint is { } bw && input.Timing.BounceSeconds is { } tBnc && tBnc > t0 + 0.22)
        {
            var bCanon = ToCanonical(bw, isFar);
            var dx = Math.Max(6.0, bCanon.X - x0);
            var dy = bCanon.Y - y0;
            var dist = double.Hypot(dx, dy);
            var tf = Math.Clamp(tBnc - t0, 0.28, 1.35);
            // Account for aerodynamic drag (~20-26% speed drop over serve flight).
            var v0 = Math.Clamp((dist / tf) * 1.22, 16.0, 62.0);
            var az = Math.Clamp(Math.Atan2(dy, dx) * PhysicsConstants.RadToDeg, -24.0, 24.0);
            var vz0 = (PhysicsConstants.Radius - h0 + 0.5 * PhysicsConstants.G * tf * tf) / tf;
            var el = Math.Clamp(Math.Atan2(vz0, v0 * 0.90) * PhysicsConstants.RadToDeg, -10.0, 24.0);

            seeds.Add([v0, el, az, 900.0, 0.0, x0, y0, h0, t0, readout]);
            seeds.Add([Math.Clamp(v0 * 0.88, 15.0, 58.0), el + 2.5, az, 1900.0, 0.0, x0, y0, h0, t0 - (input.Timing.AudioContactAccepted ? 0.0 : 0.05), readout]);
            seeds.Add([Math.Clamp(v0 * 1.12, 18.0, 64.0), el - 1.8, az, 150.0, 0.0, x0, y0, h0, t0, readout]);
        }
        else
        {
            // No reliable bounce hint (e.g., short flight or net fault): derive rough azimuth from last flight pixel ray.
            var azGuess = 0.0;
            var lastPt = input.FlightPoints[^1];
            var gLast = input.RepresentativeCamera.UnprojectToPlaneZ(lastPt.X, lastPt.Y, 0.0);
            if (gLast is { } gl)
            {
                var lc = ToCanonical(gl, isFar);
                if (lc.X > x0 + 4.0)
                    azGuess = Math.Clamp(Math.Atan2(lc.Y - y0, lc.X - x0) * PhysicsConstants.RadToDeg, -22.0, 22.0);
            }

            var tEarly = input.Timing.AudioContactAccepted ? t0 : Math.Max(ctx.T0Min, t0 - 0.06);
            seeds.Add([36.0, -1.5, azGuess, 900.0, 0.0, x0, y0, h0, t0, readout]);
            seeds.Add([48.0, -3.5, azGuess, 400.0, 0.0, x0, y0, h0, tEarly, readout]);
            seeds.Add([26.0,  3.5, azGuess, 1600.0, 0.0, x0, y0, h0, t0, readout]);
            if (h0 < UnderarmContactHeightM)
            {
                // Underarm serve: slower, launched upward to clear the net from a low contact.
                seeds.Add([22.0, 8.0, azGuess, 600.0, 0.0, x0, y0, h0, t0, readout]);
                seeds.Add([28.0, 5.0, azGuess, 600.0, 0.0, x0, y0, h0, tEarly, readout]);
                seeds.Add([17.0, 13.0, azGuess, 300.0, 0.0, x0, y0, h0, t0, readout]);
            }
        }

        return seeds;
    }

    private static (double[] BestP, double BestCost, int Iterations, bool Converged) RunLevenbergMarquardt(
        double[] initial,
        FitContext ctx,
        double dt,
        double tMax,
        Vec3[] scratchPath,
        int maxIterations)
    {
        var p = (double[])initial.Clone();
        ClampParams(p, ctx);

        var r = EvaluateResiduals(p, ctx, dt, tMax, scratchPath, applyHuber: true);
        var m = r.Length;
        var cost = SumSq(r);
        var lambda = 1e-2;
        var converged = false;
        var iter = 0;

        var jac = new double[m, ParamCount];
        var jtj = new double[ParamCount, ParamCount];
        var jtr = new double[ParamCount];
        var pProbe = new double[ParamCount];
        var pCand = new double[ParamCount];

        for (iter = 0; iter < maxIterations; iter++)
        {
            // Forward finite-difference Jacobian.
            for (var k = 0; k < ParamCount; k++)
            {
                Array.Copy(p, pProbe, ParamCount);
                var h = DiffStep[k];
                pProbe[k] = p[k] + h;
                if (pProbe[k] > GetUpperBound(k, ctx))
                {
                    h = -h;
                    pProbe[k] = p[k] + h;
                }

                var rPlus = EvaluateResiduals(pProbe, ctx, dt, tMax, scratchPath, applyHuber: true);
                var invH = 1.0 / h;
                for (var i = 0; i < m; i++)
                    jac[i, k] = (rPlus[i] - r[i]) * invH;
            }

            // Build normal equations (J^T J + lambda * diag(J^T J)) dp = -J^T r.
            Array.Clear(jtj);
            Array.Clear(jtr);
            for (var i = 0; i < m; i++)
            {
                var ri = r[i];
                for (var a = 0; a < ParamCount; a++)
                {
                    var jia = jac[i, a];
                    jtr[a] -= jia * ri;
                    for (var b = a; b < ParamCount; b++)
                        jtj[a, b] += jia * jac[i, b];
                }
            }

            for (var a = 0; a < ParamCount; a++)
                for (var b = 0; b < a; b++)
                    jtj[a, b] = jtj[b, a];

            var accepted = false;
            for (var trial = 0; trial < 6; trial++)
            {
                var mat = (double[,])jtj.Clone();
                for (var a = 0; a < ParamCount; a++)
                    mat[a, a] += lambda * Math.Max(jtj[a, a], 1e-4) + 1e-6;

                var step = HomographySolver.SolveLinearSystem(mat, jtr);
                if (step is null)
                {
                    lambda *= 10.0;
                    continue;
                }

                var maxRelStep = 0.0;
                for (var k = 0; k < ParamCount; k++)
                {
                    pCand[k] = p[k] + step[k];
                    var rel = Math.Abs(step[k]) / Math.Max(DiffStep[k], 1e-6);
                    if (rel > maxRelStep) maxRelStep = rel;
                }
                ClampParams(pCand, ctx);

                var rCand = EvaluateResiduals(pCand, ctx, dt, tMax, scratchPath, applyHuber: true);
                var candCost = SumSq(rCand);

                if (candCost < cost)
                {
                    var relImprovement = (cost - candCost) / Math.Max(cost, 1e-9);
                    Array.Copy(pCand, p, ParamCount);
                    r = rCand;
                    cost = candCost;
                    lambda = Math.Max(1e-6, lambda * 0.35);
                    accepted = true;

                    if (relImprovement < 1e-5 || maxRelStep < 0.05)
                        converged = true;
                    break;
                }

                lambda = Math.Min(1e6, lambda * 5.0);
            }

            if (converged || !accepted)
                break;
        }

        return (p, cost, iter + 1, converged);
    }

    private static (double SpeedSigKmh, double ElevSigDeg, double SpinSigRpm, double HeightSigM, double RmsPx, int Inliers, double[,]? Covariance, double SpinDataFraction)
        EstimateUncertaintyAndRms(
            double[] p,
            FitContext ctx,
            double dt,
            double tMax,
            Vec3[] buf)
    {
        var r = EvaluateResiduals(p, ctx, dt, tMax, buf, applyHuber: true);
        var m = r.Length;
        var jac = new double[m, ParamCount];
        var pProbe = new double[ParamCount];

        for (var k = 0; k < ParamCount; k++)
        {
            Array.Copy(p, pProbe, ParamCount);
            var h = DiffStep[k];
            pProbe[k] = p[k] + h;
            if (pProbe[k] > GetUpperBound(k, ctx))
            {
                h = -h;
                pProbe[k] = p[k] + h;
            }
            var rPlus = EvaluateResiduals(pProbe, ctx, dt, tMax, buf, applyHuber: true);
            var invH = 1.0 / h;
            for (var i = 0; i < m; i++)
                jac[i, k] = (rPlus[i] - r[i]) * invH;
        }

        var fisher = new double[ParamCount, ParamCount];
        for (var i = 0; i < m; i++)
        {
            for (var a = 0; a < ParamCount; a++)
            {
                var jia = jac[i, a];
                for (var b = a; b < ParamCount; b++)
                    fisher[a, b] += jia * jac[i, b];
            }
        }
        for (var a = 0; a < ParamCount; a++)
        {
            for (var b = 0; b < a; b++)
                fisher[a, b] = fisher[b, a];
            fisher[a, a] += 1e-9;
        }

        // Compute flight pixel RMS and count Huber inliers.
        var sim = SimulateCanonical(p, ctx.Surface, ctx.LiftScale, dt, tMax, ctx.NeedBounceInSim, buf);
        double sumPxSq = 0.0;
        var flightCount = 0;
        var inliers = 0;
        var inlierThresh = HuberDelta * 2.8 * (ctx.BounceCam.ImageHeight / 720.0);

        foreach (var obs in ctx.Obs)
        {
            if (obs.IsPostBounce) continue;
            var tEval = (obs.T + p[9] * (obs.V / obs.Cam.ImageHeight - 0.5)) - p[8];
            var posCanon = SampleBuffer(buf, sim.StepCount, dt, tEval);
            var px = obs.Cam.TryProject(FromCanonical(posCanon, ctx.IsFar));
            if (px is not { } proj) continue;
            var err = double.Hypot(proj.U - obs.U, proj.V - obs.V);
            sumPxSq += err * err;
            flightCount++;
            if (err <= inlierThresh)
                inliers++;
        }
        var rmsPx = flightCount > 0 ? Math.Sqrt(sumPxSq / flightCount) : double.NaN;

        // Scale covariance by reduced chi2 >= 1.0 so poorly-fitting tracks never report overconfident bars.
        var dof = Math.Max(1, m - ParamCount);
        var chi2Scale = Math.Clamp(SumSq(r) / dof, 1.0, 16.0);

        var diagVar = InvertDiagonal(fisher);
        var sdV = Math.Sqrt(Math.Max(0.0, diagVar[0] * chi2Scale));
        var sdEl = Math.Sqrt(Math.Max(0.0, diagVar[1] * chi2Scale));
        var unscaled = InvertFull(fisher);
        var (sdSpin, spinDataFraction) = TotalSpinSigma(p[3], p[4], unscaled, diagVar, chi2Scale);
        var sdH = Math.Sqrt(Math.Max(0.0, diagVar[7] * chi2Scale));

        // Add aerodynamic model uncertainty (HANDOFF.md step 9: Cl +-15% dominates spin error, ~3% speed drag floor).
        var speedKmh = p[0] * 3.6;
        var speedSigKmh = Math.Clamp(double.Hypot(sdV * 3.6, 0.03 * speedKmh), 1.0, 35.0);
        var elevSigDeg = Math.Clamp(double.Hypot(sdEl, 0.15), 0.15, 6.0);
        var spinSigRpm = Math.Clamp(double.Hypot(sdSpin, Math.Max(160.0, 0.15 * double.Hypot(p[3], p[4]))), 160.0, 2000.0);
        var heightSigM = Math.Clamp(sdH, 0.04, 0.50);

        double[,]? covariance = null;
        if (unscaled is not null)
        {
            covariance = new double[ParamCount, ParamCount];
            for (var a = 0; a < ParamCount; a++)
                for (var b = 0; b < ParamCount; b++)
                    covariance[a, b] = unscaled[a, b] * chi2Scale;
        }

        return (speedSigKmh, elevSigDeg, spinSigRpm, heightSigM, rmsPx, inliers, covariance, spinDataFraction);
    }

    /// <summary>
    /// Sigma of total spin |(topspin, sidespin)| from both component variances and their covariance (chi2-scaled),
    /// and the share of its information that comes from the video: 1 - unscaled posterior variance / prior variance,
    /// both along the direction of the fitted spin. Near zero spin the direction is undefined: the larger
    /// component variance is used. No full covariance: sigma from the topspin diagonal and a data share of 0.
    /// </summary>
    public static (double SigmaRpm, double DataFraction) TotalSpinSigma(
        double topspinRpm, double sidespinRpm, double[,]? unscaledCovariance, double[] diagVar, double chi2Scale)
    {
        if (unscaledCovariance is null)
            return (Math.Sqrt(Math.Max(0.0, diagVar[3] * chi2Scale)), 0.0);

        var total = double.Hypot(topspinRpm, sidespinRpm);
        double gT, gS;
        if (total > 1.0)
        {
            gT = topspinRpm / total;
            gS = sidespinRpm / total;
        }
        else if (unscaledCovariance[3, 3] / (TopspinPriorSigmaRpm * TopspinPriorSigmaRpm) >=
                 unscaledCovariance[4, 4] / (SidespinPriorSigmaRpm * SidespinPriorSigmaRpm))
        {
            (gT, gS) = (1.0, 0.0);
        }
        else
        {
            (gT, gS) = (0.0, 1.0);
        }

        var post = gT * gT * unscaledCovariance[3, 3] + 2.0 * gT * gS * unscaledCovariance[3, 4] + gS * gS * unscaledCovariance[4, 4];
        post = Math.Max(0.0, post);
        var prior = gT * gT * TopspinPriorSigmaRpm * TopspinPriorSigmaRpm + gS * gS * SidespinPriorSigmaRpm * SidespinPriorSigmaRpm;
        var dataFraction = Math.Clamp(1.0 - post / prior, 0.0, 1.0);
        return (Math.Sqrt(post * chi2Scale), dataFraction);
    }

    private static bool AtBound(double[] p, int k, FitContext ctx)
    {
        var slack = BoundSlackSteps * DiffStep[k];
        return p[k] <= GetLowerBound(k, ctx) + slack || p[k] >= GetUpperBound(k, ctx) - slack;
    }

    private static double[] EvaluateResiduals(
        double[] p,
        FitContext ctx,
        double dt,
        double tMax,
        Vec3[] buf,
        bool applyHuber)
    {
        var sim = SimulateCanonical(p, ctx.Surface, ctx.LiftScale, dt, tMax, ctx.NeedBounceInSim, buf);

        var extraRows = (ctx.UseBouncePixel ? 2 : 0) + (ctx.UseBounceTime ? 1 : 0)
            + (ctx.ObservedBounceBeyondNet ? 1 : 0) + (ctx.NetFaultHint ? 1 : 0) + 7;
        var res = new double[ctx.Obs.Count * 2 + extraRows];
        var idx = 0;

        // 1. Per-frame 2D reprojection residuals with rolling shutter row readout time p[9].
        foreach (var obs in ctx.Obs)
        {
            var rowFrac = obs.V / obs.Cam.ImageHeight - 0.5;
            var tEval = (obs.T + p[9] * rowFrac) - p[8];
            var posCanon = SampleBuffer(buf, sim.StepCount, dt, tEval);
            var px = obs.Cam.TryProject(FromCanonical(posCanon, ctx.IsFar));
            double ru, rv;
            if (px is { } proj)
            {
                ru = (proj.U - obs.U) / obs.SigmaPx;
                rv = (proj.V - obs.V) / obs.SigmaPx;
            }
            else
            {
                ru = 40.0;
                rv = 40.0;
            }

            if (applyHuber)
            {
                var norm = double.Hypot(ru, rv);
                if (norm > HuberDelta)
                {
                    var scale = Math.Sqrt(HuberDelta / norm);
                    ru *= scale;
                    rv *= scale;
                }
            }

            res[idx++] = ru;
            res[idx++] = rv;
        }

        // 2. Bounce pixel anchor (ground-plane landing projection).
        if (ctx.UseBouncePixel)
        {
            double ru = 25.0, rv = 25.0;
            if (sim.HasLand)
            {
                var landWorld = FromCanonical(new Vec3(sim.XLand, sim.YLand, PhysicsConstants.Radius), ctx.IsFar);
                if (ctx.BounceCam.TryProject(landWorld) is { } bp)
                {
                    ru = (bp.U - ctx.BouncePixel.U) / ctx.BouncePixelSigma;
                    rv = (bp.V - ctx.BouncePixel.V) / ctx.BouncePixelSigma;
                }
            }
            if (applyHuber)
            {
                var norm = double.Hypot(ru, rv);
                if (norm > HuberDelta)
                {
                    var scale = Math.Sqrt(HuberDelta / norm);
                    ru *= scale;
                    rv *= scale;
                }
            }
            res[idx++] = ru;
            res[idx++] = rv;
        }

        // 3. Bounce timestamp anchor (gated audio or visual bounce).
        if (ctx.UseBounceTime)
        {
            var rt = sim.HasLand
                ? ((p[8] + sim.TLand) - ctx.BounceTimeSec) / ctx.BounceTimeSigma
                : 20.0;
            if (applyHuber && Math.Abs(rt) > HuberDelta)
                rt = Math.Sign(rt) * Math.Sqrt(HuberDelta * Math.Abs(rt));
            res[idx++] = rt;
        }

        // A tracked bounce on the receiving side supports a first flight through the net plane.
        // Penalize a modeled collision even when the simulated path would match observations after it.
        if (ctx.ObservedBounceBeyondNet)
        {
            const double clearanceSigmaM = 0.006;
            var shortfall = sim.HasNet
                ? (CourtGeometry.NetHeightAtY(sim.YNet) + PhysicsConstants.Radius) - sim.ZNet
                : sim.HasLand ? CourtGeometry.XNet - sim.XLand : 1.0;
            res[idx++] = Math.Max(0.0, shortfall) / clearanceSigmaM;
        }

        // Mirror of ObservedBounceBeyondNet: when the tracker directly saw a rebound/drop at the net plane,
        // penalize trajectories that hallucinate clearing the net at high speed.
        if (ctx.NetFaultHint)
        {
            const double netHitSigmaM = 0.008;
            var excess = sim.HasNet ? sim.ZNet - (CourtGeometry.NetHeightAtY(sim.YNet) - PhysicsConstants.Radius) : 0.0;
            res[idx++] = Math.Max(0.0, excess) / netHitSigmaM;
        }

        // 4. Physical & pose priors (un-Huberized Gaussian priors matching reference/camera_views.py).
        res[idx++] = (p[5] - ctx.PriorX0) / ctx.SigX0;
        res[idx++] = (p[6] - ctx.PriorY0) / ctx.SigY0;
        res[idx++] = (p[7] - ctx.PriorH0) / ctx.SigH0;
        res[idx++] = (p[8] - ctx.PriorT0) / ctx.SigT0;
        res[idx++] = (p[3] - TopspinPriorRpm) / TopspinPriorSigmaRpm; // physical serve topspin prior (regularizes behind-baseline depth-spin degeneracy)
        res[idx++] = p[4] / SidespinPriorSigmaRpm;                    // gentle sidespin prior
        res[idx++] = (p[9] - ctx.PriorReadout) / ctx.SigReadout;

        return res;
    }

    private readonly record struct FastSimSummary(
        int StepCount,
        bool HasNet,
        double ZNet,
        double YNet,
        double TNet,
        double SpeedAtNetMs,
        bool HasLand,
        double XLand,
        double YLand,
        double TLand,
        double SpeedAtLandingMs);

    /// <summary>
    /// Allocation-free canonical (+X) RK4 serve integrator reusing exact ServePhysics aerodynamics & bounce.
    /// </summary>
    private static FastSimSummary SimulateCanonical(
        double[] p,
        CourtSurface surface,
        double liftScale,
        double dt,
        double tMax,
        bool doBounce,
        Vec3[] pathBuf)
    {
        var v0 = p[0];
        var el = p[1] * PhysicsConstants.DegToRad;
        var az = p[2] * PhysicsConstants.DegToRad;
        var vel = new Vec3(
            v0 * Math.Cos(el) * Math.Cos(az),
            v0 * Math.Cos(el) * Math.Sin(az),
            v0 * Math.Sin(el));
        var omg = new Vec3(
            0.0,
            p[3] * PhysicsConstants.RpmToRadPerSec,
            p[4] * PhysicsConstants.RpmToRadPerSec);
        var pos = new Vec3(p[5], p[6], p[7]);

        var hasNet = false;
        double zNet = 0, yNet = 0, tNet = 0, speedAtNetMs = 0;
        var hasLand = false;
        double xLand = 0, yLand = 0, tLand = 0, speedAtLandingMs = 0;

        var maxSteps = Math.Min(pathBuf.Length - 1, (int)(tMax / dt));
        pathBuf[0] = pos;
        var step = 0;
        var t = 0.0;

        while (step < maxSteps)
        {
            var k1p = vel;
            var k1v = AccelScaled(vel, omg, liftScale);

            var v2 = vel + 0.5 * dt * k1v;
            var k2p = v2;
            var k2v = AccelScaled(v2, omg, liftScale);

            var v3 = vel + 0.5 * dt * k2v;
            var k3p = v3;
            var k3v = AccelScaled(v3, omg, liftScale);

            var v4 = vel + dt * k3v;
            var k4p = v4;
            var k4v = AccelScaled(v4, omg, liftScale);

            var npos = pos + (dt / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p);
            var nvel = vel + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v);
            var nt = t + dt;

            if (!hasNet && !hasLand && pos.X < CourtGeometry.XNet && npos.X >= CourtGeometry.XNet)
            {
                var f = (CourtGeometry.XNet - pos.X) / (npos.X - pos.X);
                var height = pos.Z + f * (npos.Z - pos.Z);
                // A first bounce earlier in this step takes precedence over crossing the net plane.
                if (height > PhysicsConstants.Radius)
                {
                    zNet = height;
                    yNet = pos.Y + f * (npos.Y - pos.Y);
                    tNet = t + f * dt;
                    speedAtNetMs = (vel + f * (nvel - vel)).Length();
                    hasNet = true;
                }
            }

            if (!hasLand && npos.Z <= PhysicsConstants.Radius && pos.Z > npos.Z)
            {
                var f = (pos.Z - PhysicsConstants.Radius) / (pos.Z - npos.Z);
                var pHit = pos + f * (npos - pos);
                var vHit = vel + f * (nvel - vel);
                xLand = pHit.X;
                yLand = pHit.Y;
                tLand = t + f * dt;
                speedAtLandingMs = vHit.Length();
                hasLand = true;

                if (doBounce)
                {
                    var (vOut, wOut) = ServePhysics.Bounce(vHit, omg, surface.RestitutionE, surface.FrictionMu);
                    var remDt = (1.0 - f) * dt;
                    npos = new Vec3(pHit.X, pHit.Y, PhysicsConstants.Radius + 1e-6) + vOut * remDt;
                    nvel = vOut;
                    omg = wOut;
                }
                else
                {
                    step++;
                    pathBuf[step] = new Vec3(pHit.X, pHit.Y, PhysicsConstants.Radius);
                    break;
                }
            }

            pos = npos;
            vel = nvel;
            t = nt;
            step++;
            pathBuf[step] = pos;

            if (hasLand && t > tLand + 0.55)
                break;
            if (pos.X > 36.0)
                break;
        }

        return new FastSimSummary(step + 1, hasNet, zNet, yNet, tNet, speedAtNetMs,
            hasLand, xLand, yLand, tLand, speedAtLandingMs);
    }

    private static double? ComputeFlightAverageSpeed(FastSimSummary simulation, Vec3[] path)
    {
        if (!simulation.HasLand || simulation.TLand <= 0.0)
            return null;

        // Sum the path up to the last complete sample before impact, then add the exact final segment.
        var lastPreBounceSample = Math.Min(simulation.StepCount - 1, (int)Math.Ceiling(simulation.TLand / FinalDt) - 1);
        var distance = 0.0;
        for (var i = 1; i <= lastPreBounceSample; i++)
            distance += (path[i] - path[i - 1]).Length();

        var landing = new Vec3(simulation.XLand, simulation.YLand, PhysicsConstants.Radius);
        distance += (landing - path[lastPreBounceSample]).Length();
        return 3.6 * distance / simulation.TLand;
    }

    private static Vec3 AccelScaled(Vec3 vel, Vec3 omg, double liftScale)
    {
        if (Math.Abs(liftScale - 1.0) < 1e-9)
            return ServePhysics.Acceleration(vel, omg);

        var v = vel.Length();
        var invV = 1.0 / Math.Max(v, 1e-9);
        var vhat = vel * invV;
        var wxv = Vec3.Cross(omg, vhat);
        var wPerp = wxv.Length();
        var (cd, cl) = ServePhysics.AeroCoeffs(v, wPerp);
        var drag = -PhysicsConstants.KAero * cd * v;
        var ax = drag * vel.X;
        var ay = drag * vel.Y;
        var az = -PhysicsConstants.G + drag * vel.Z;
        if (wPerp > 1e-9)
        {
            var mag = PhysicsConstants.KAero * (cl * liftScale) * v * v / wPerp;
            ax += mag * wxv.X;
            ay += mag * wxv.Y;
            az += mag * wxv.Z;
        }
        return new Vec3(ax, ay, az);
    }

    private static Vec3 SampleBuffer(Vec3[] buf, int count, double dt, double tEval)
    {
        if (count <= 1) return buf[0];
        if (tEval <= 0.0)
        {
            // Linear backward extrapolation if frame precedes fitted t0 by a few ms.
            var v0 = (buf[1] - buf[0]) / dt;
            return buf[0] + v0 * tEval;
        }
        var fIdx = tEval / dt;
        var i0 = (int)fIdx;
        if (i0 >= count - 1)
        {
            var vEnd = (buf[count - 1] - buf[count - 2]) / dt;
            return buf[count - 1] + vEnd * (tEval - (count - 1) * dt);
        }
        var frac = fIdx - i0;
        return buf[i0] * (1.0 - frac) + buf[i0 + 1] * frac;
    }

    private static double ComputeFlightRmsPx(double[] p, FitContext ctx, double dt, double tMax, Vec3[] buf)
    {
        var sim = SimulateCanonical(p, ctx.Surface, ctx.LiftScale, dt, tMax, ctx.NeedBounceInSim, buf);
        double sumSq = 0.0;
        var n = 0;
        foreach (var obs in ctx.Obs)
        {
            if (obs.IsPostBounce) continue;
            var tEval = (obs.T + p[9] * (obs.V / obs.Cam.ImageHeight - 0.5)) - p[8];
            var px = obs.Cam.TryProject(FromCanonical(SampleBuffer(buf, sim.StepCount, dt, tEval), ctx.IsFar));
            if (px is not { } proj) continue;
            var d = double.Hypot(proj.U - obs.U, proj.V - obs.V);
            sumSq += d * d;
            n++;
        }
        return n > 0 ? Math.Sqrt(sumSq / n) : double.PositiveInfinity;
    }

    private static double[,]? InvertFull(double[,] symPosDef)
    {
        var n = symPosDef.GetLength(0);
        var inv = new double[n, n];
        var rhs = new double[n];
        for (var i = 0; i < n; i++)
        {
            Array.Clear(rhs);
            rhs[i] = 1.0;
            var col = HomographySolver.SolveLinearSystem(symPosDef, rhs);
            if (col is null) return null;
            for (var j = 0; j < n; j++)
            {
                if (!double.IsFinite(col[j])) return null;
                inv[j, i] = col[j];
            }
        }
        return inv;
    }

    /// <summary>
    /// Bounce position sigma (along the court, across the court) by linear propagation of the parameter covariance
    /// through the simulated landing point: sigma^2 = g C g^T with g from forward differences of the landing.
    /// Contact time and readout (indices 8, 9) do not move the landing and are skipped.
    /// </summary>
    private static (double NetM, double CentreM)? EstimateBounceSigma(
        double[] p,
        FitContext ctx,
        FastSimSummary baseSim,
        double[,] covariance,
        double tMax)
    {
        const int landingParams = 8;
        var gx = new double[landingParams];
        var gy = new double[landingParams];
        var probe = new double[ParamCount];
        var buf = new Vec3[(int)Math.Ceiling(tMax / FinalDt) + 4];

        for (var k = 0; k < landingParams; k++)
        {
            Array.Copy(p, probe, ParamCount);
            var h = DiffStep[k];
            if (p[k] + h > GetUpperBound(k, ctx))
                h = -h;
            probe[k] = p[k] + h;
            var sim = SimulateCanonical(probe, ctx.Surface, ctx.LiftScale, FinalDt, tMax, doBounce: true, buf);
            if (!sim.HasLand)
                return null;
            gx[k] = (sim.XLand - baseSim.XLand) / h;
            gy[k] = (sim.YLand - baseSim.YLand) / h;
        }

        double varX = 0.0, varY = 0.0;
        for (var a = 0; a < landingParams; a++)
        {
            for (var b = 0; b < landingParams; b++)
            {
                varX += gx[a] * covariance[a, b] * gx[b];
                varY += gy[a] * covariance[a, b] * gy[b];
            }
        }

        if (!double.IsFinite(varX) || !double.IsFinite(varY))
            return null;
        return (Math.Sqrt(Math.Max(0.0, varX)), Math.Sqrt(Math.Max(0.0, varY)));
    }

    /// <summary>True when moving the landing by up to the given margins along and across the court changes the in/fault call.</summary>
    public static bool IsCloseLanding(
        double bounceFromNetM,
        double bounceWorldY,
        double contactWorldY,
        bool isFar,
        bool isIn,
        double marginNetM,
        double marginCentreM)
    {
        const int steps = 4;
        for (var i = -steps; i <= steps; i++)
        {
            for (var j = -steps; j <= steps; j++)
            {
                var x = bounceFromNetM + marginNetM * i / steps;
                var y = bounceWorldY + marginCentreM * j / steps;
                if (ClassifyLanding(x, y, contactWorldY, isFar).IsIn != isIn)
                    return true;
            }
        }
        return false;
    }

    private static double[] InvertDiagonal(double[,] symPosDef)
    {
        var n = symPosDef.GetLength(0);
        var diag = new double[n];
        var rhs = new double[n];
        for (var i = 0; i < n; i++)
        {
            Array.Clear(rhs);
            rhs[i] = 1.0;
            var col = HomographySolver.SolveLinearSystem(symPosDef, rhs);
            diag[i] = col is not null && double.IsFinite(col[i]) ? Math.Max(0.0, col[i]) : 1e6;
        }
        return diag;
    }

    private static void ClampParams(double[] p, FitContext ctx)
    {
        for (var i = 0; i < ParamCount; i++)
            p[i] = Math.Clamp(p[i], GetLowerBound(i, ctx), GetUpperBound(i, ctx));
    }

    private static double GetLowerBound(int k, FitContext ctx) => k == 8 ? ctx.T0Min : ParamMin[k];
    private static double GetUpperBound(int k, FitContext ctx) => k == 8 ? ctx.T0Max : ParamMax[k];

    private static double SumSq(double[] r)
    {
        var s = 0.0;
        for (var i = 0; i < r.Length; i++)
            s += r[i] * r[i];
        return s;
    }

    private static Vec3 ToCanonical(Vec3 world, bool isFar) =>
        isFar ? new Vec3(CourtGeometry.XFarBaseline - world.X, -world.Y, world.Z) : world;

    private static Vec3 FromCanonical(Vec3 canon, bool isFar) =>
        isFar ? new Vec3(CourtGeometry.XFarBaseline - canon.X, -canon.Y, canon.Z) : canon;

    private static CameraModel? LookupCamera(
        IReadOnlyList<(int FrameIndex, double TimestampSeconds, CameraModel? Camera)> frameCameras,
        double t)
    {
        CameraModel? best = null;
        var bestDt = double.PositiveInfinity;
        foreach (var (_, ts, cam) in frameCameras)
        {
            if (cam is null) continue;
            var dt = Math.Abs(ts - t);
            if (dt < bestDt) { bestDt = dt; best = cam; }
        }
        return best;
    }

    private static ServeFitResult Invalid() => new(
        IsValid: false, Converged: false,
        SpeedKmh: 0, SpeedSigmaKmh: 0,
        LaunchAngleDeg: 0, LaunchAngleSigmaDeg: 0, AzimuthDeg: 0,
        TopspinRpm: 0, SidespinRpm: 0, TotalSpinRpm: 0, SpinSigmaRpm: 0,
        ContactHeightM: 0, ContactHeightSigmaM: 0,
        ContactWorld: default, ContactTimeSeconds: 0, ReadoutTimeSeconds: DefaultReadoutSeconds,
        BounceTimeSeconds: null, BounceWorld: null, BounceFromNetM: null, BounceFromCentreM: null,
        NetClearanceM: null, IsNetFault: false, IsIn: false, CallDetail: "failed",
        ReprojectionRmsPx: double.NaN, InlierCount: 0, Iterations: 0, FittedPathWorld: []);

    private readonly record struct Obs2D(double T, double U, double V, double SigmaPx, CameraModel Cam, bool IsPostBounce);

    private sealed record FitContext(
        List<Obs2D> Obs,
        bool IsFar,
        CourtSurface Surface,
        double LiftScale,
        bool UseBouncePixel,
        PixelPoint BouncePixel,
        double BouncePixelSigma,
        CameraModel BounceCam,
        bool UseBounceTime,
        double BounceTimeSec,
        double BounceTimeSigma,
        bool ObservedBounceBeyondNet,
        bool NetFaultHint,
        double PriorX0, double SigX0,
        double PriorY0, double SigY0,
        double PriorH0, double SigH0,
        double PriorT0, double SigT0,
        double T0Min, double T0Max,
        double PriorReadout, double SigReadout,
        bool NeedBounceInSim);
}
