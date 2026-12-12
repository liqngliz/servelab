namespace ServeLab.Core.Physics;

public sealed record ServeLabPreset(
    string Name,
    double ContactHeightM,
    double SpeedKmh,
    double SpinRpm,
    double BehindBaselineM);

public sealed record ServeLabState(
    double ContactHeightM,
    double BehindBaselineM,
    double SpeedKmh,
    double SpinRpm,
    double DepthInsideServiceLineM,
    double AimScatterDeg,
    double ReceiverBehindBaselineM,
    string SurfaceKey,
    bool EnableGravity,
    bool EnableDrag,
    bool EnableMagnus,
    bool ShowScatterZone = true,
    double SpinTiltDeg = 0.0,
    ServeSide Side = ServeSide.Centre,
    ServeTarget Target = ServeTarget.T,
    bool LeftHanded = false)
{
    public static readonly ServeLabState Default = new(
        ContactHeightM: 2.35,
        BehindBaselineM: 0.0,
        SpeedKmh: 100.0,
        SpinRpm: 1800.0,
        DepthInsideServiceLineM: 1.0,
        AimScatterDeg: 1.5,
        ReceiverBehindBaselineM: 1.5,
        SurfaceKey: "hard",
        EnableGravity: true,
        EnableDrag: true,
        EnableMagnus: true);
}

public sealed record SafeTargetResult(double DepthInsideServiceLineM, double InRate);

public sealed record StandingBackPoint(double BehindM, double BestInRate, double? ReceiverTimeSeconds);

public sealed record ServeLabSolution(
    ServeWindowResult Window,
    double AimDeg,
    SimulationResult Main,
    SimulationResult? LowEdge,
    SimulationResult? HighEdge,
    FaultProbabilities Odds,
    SafeTargetResult? SafeTarget,
    bool HitsNet,
    bool CanReachTarget,
    double NetClearanceM,
    IReadOnlyList<Vec3> DisplayPath,
    double? TravelSpeedKmh = null,
    double? BounceSpeedKmh = null,
    ServeScatterZone? Zone = null,
    ServeLandingZone? Landing = null);

public static class ServeLabSolver
{
    public static readonly IReadOnlyList<ServeLabPreset> Presets =
    [
        new("Rec flat", 2.35, 120, 0, 0),
        new("Rec kick", 2.35, 100, 1800, 0),
        new("Pro flat", 2.8, 200, 800, -0.5),
        new("Pro kick", 2.8, 160, 3500, -0.3)
    ];

    public static ServeLabSolution Solve(ServeLabState state)
    {
        var surface = CourtSurface.FromKey(state.SurfaceKey);
        var speedMs = state.SpeedKmh / 3.6;
        var rx = PhysicsConstants.XFarBaseline + state.ReceiverBehindBaselineM;
        var pos0 = new Vec3(-state.BehindBaselineM, 0.0, state.ContactHeightM);
        var omega = ServePhysics.SpinVector(state.SpinRpm, state.SpinTiltDeg);

        var window = ServePhysics.ServeWindow(
            contactHeightM: state.ContactHeightM,
            speedMs: speedMs,
            rpm: state.SpinRpm,
            tiltDeg: state.SpinTiltDeg,
            behindM: state.BehindBaselineM,
            iterations: 26,
            dt: 2e-3,
            tMax: 8.0,
            enableGravity: state.EnableGravity,
            enableDrag: state.EnableDrag,
            enableMagnus: state.EnableMagnus);

        var maxRange = new MaxRangeResult(window.MaxRangeAngleDeg, window.MaxCarryXM);
        var targetX = PhysicsConstants.XServiceLine - state.DepthInsideServiceLineM;
        var aimDeg = ServePhysics.AimForTargetX(
            contactHeightM: state.ContactHeightM,
            speedMs: speedMs,
            targetXM: targetX,
            rpm: state.SpinRpm,
            tiltDeg: state.SpinTiltDeg,
            behindM: state.BehindBaselineM,
            iterations: 26,
            dt: 2e-3,
            tMax: 8.0,
            precomputedMaxRange: maxRange,
            enableGravity: state.EnableGravity,
            enableDrag: state.EnableDrag,
            enableMagnus: state.EnableMagnus);

        var mainOpts = new SimulationOptions(
            Dt: 1e-3,
            TMax: 8.0,
            XReceiver: rx,
            DoBounce: true,
            RecordPath: true,
            BounceE: surface.RestitutionE,
            BounceMu: surface.FrictionMu,
            EnableGravity: state.EnableGravity,
            EnableDrag: state.EnableDrag,
            EnableMagnus: state.EnableMagnus,
            StopAtReceiver: false);

        // Deuce/ad: aim in elevation and azimuth onto the target in the diagonal box; centre keeps the classic
        // depth-only serve down the T.
        var cross = state.Side != ServeSide.Centre;
        var (landEl, landAz) = cross ? ServeLabLanding.SolveAim(state, aimDeg) : (aimDeg, 0.0);
        var main = cross
            ? ServePhysics.Simulate(ServeLabLanding.ContactPoint(state), ServePhysics.LaunchVelocity(speedMs, landEl, landAz), ServeLabLanding.SpinFor(state, landAz), mainOpts)
            : ServePhysics.Simulate(pos0, ServePhysics.LaunchVelocity(speedMs, aimDeg), omega, mainOpts);
        var landing = ServeLabLanding.Compute(state, landEl, landAz);

        var edgeOpts = mainOpts with { DoBounce = false, XReceiver = null };
        var lowEdge = window.IsFeasible
            ? ServePhysics.Simulate(pos0, ServePhysics.LaunchVelocity(speedMs, window.LowDeg), omega, edgeOpts)
            : null;
        var highEdge = window.IsFeasible
            ? ServePhysics.Simulate(pos0, ServePhysics.LaunchVelocity(speedMs, window.HighDeg), omega, edgeOpts)
            : null;

        var odds = cross
            ? new FaultProbabilities(landing.PNet, landing.PIn, landing.PLong, landing.PNet, landing.PLong + landing.PWide, landing.PWide)
            : FaultModel.Compute(window, aimDeg, state.AimScatterDeg);

        SafeTargetResult? safe = null;
        if (window.IsFeasible)
        {
            var midOpts = mainOpts with { DoBounce = false, RecordPath = false, XReceiver = null };
            var safeSim = ServePhysics.Simulate(pos0, ServePhysics.LaunchVelocity(speedMs, window.SafestAimDeg), omega, midOpts);
            if (safeSim.XLand.HasValue)
            {
                safe = new SafeTargetResult(
                    DepthInsideServiceLineM: PhysicsConstants.XServiceLine - safeSim.XLand.Value,
                    InRate: FaultModel.BestAimInRate(window, state.AimScatterDeg));
            }
        }

        // V-shaped net: the height where this serve crosses (0.914 m at the centre strap, 1.07 m at the posts).
        var zNeed = (cross ? Calibration.CourtGeometry.NetHeightAtY(main.YNet ?? 0.0) : PhysicsConstants.NetHeightCentre) + PhysicsConstants.Radius;
        var hitsNet = !(main.ZNet.HasValue && main.ZNet.Value >= zNeed);
        var target = ServeLabLanding.TargetPoint(state);
        var canReach = main.XLand.HasValue && Math.Abs(main.XLand.Value - targetX) < 0.15 &&
                       (!cross || (main.YLand is { } yl && Math.Abs(yl - target.Y) < 0.15));
        var clearance = (main.ZNet ?? 0.0) - zNeed;

        var displayPath = BuildDisplayPath(main.Path, hitsNet, main.ZNet);
        var endsAtNet = hitsNet && main.TNet is { } netTime && (main.TLand is null || netTime < main.TLand.Value);
        var travelSpeedKmh = endsAtNet ? null : ComputeTravelSpeedKmh(main, mainOpts.Dt);
        var bounceSpeedKmh = endsAtNet ? null : main.VLandMs * 3.6;

        return new ServeLabSolution(
            Window: window,
            AimDeg: aimDeg,
            Main: main,
            LowEdge: lowEdge,
            HighEdge: highEdge,
            Odds: odds,
            SafeTarget: safe,
            HitsNet: hitsNet,
            CanReachTarget: canReach,
            NetClearanceM: clearance,
            DisplayPath: displayPath,
            TravelSpeedKmh: travelSpeedKmh,
            BounceSpeedKmh: bounceSpeedKmh,
            Zone: state.ShowScatterZone && !cross ? ServeLabScatter.Compute(state, window, aimDeg) : null,
            Landing: landing);
    }

    private static double? ComputeTravelSpeedKmh(SimulationResult simulation, double dt)
    {
        if (simulation.Path is not { Count: > 0 } path || simulation.TLand is not > 0.0 ||
            simulation.XLand is not { } landingX || simulation.YLand is not { } landingY)
            return null;

        var flightTime = simulation.TLand.Value;
        var lastPreBounce = Math.Min(path.Count - 1, (int)Math.Ceiling(flightTime / dt) - 1);
        var distance = 0.0;
        for (var i = 1; i <= lastPreBounce; i++)
            distance += (path[i] - path[i - 1]).Length();

        var landing = new Vec3(landingX, landingY, PhysicsConstants.Radius);
        distance += (landing - path[lastPreBounce]).Length();
        return 3.6 * distance / flightTime;
    }

    public static ServeLabState ApplyPreset(ServeLabState current, ServeLabPreset preset)
    {
        var updated = current with
        {
            ContactHeightM = preset.ContactHeightM,
            SpeedKmh = preset.SpeedKmh,
            SpinRpm = preset.SpinRpm,
            BehindBaselineM = preset.BehindBaselineM
        };

        var sol = Solve(updated);
        if (sol.SafeTarget is not null)
        {
            var clamped = Math.Clamp(Math.Round(sol.SafeTarget.DepthInsideServiceLineM, 2, MidpointRounding.AwayFromZero), 0.0, 6.0);
            updated = updated with { DepthInsideServiceLineM = clamped };
        }

        return updated;
    }

    public static IReadOnlyList<StandingBackPoint> ComputeStandingBackSweep(ServeLabState state, ServeWindowResult? currentWindow = null)
    {
        var surface = CourtSurface.FromKey(state.SurfaceKey);
        var speedMs = state.SpeedKmh / 3.6;
        var rx = PhysicsConstants.XFarBaseline + state.ReceiverBehindBaselineM;
        var omega = ServePhysics.SpinVector(state.SpinRpm, state.SpinTiltDeg);

        // Flight is translation-invariant in x: xLand(d, th) = xLand(0, th) - d, so thMax is identical for every behindM.
        MaxRangeResult mrAtBaseline;
        if (currentWindow is { } cw && double.IsFinite(cw.MaxRangeAngleDeg) && double.IsFinite(cw.MaxCarryXM))
        {
            mrAtBaseline = new MaxRangeResult(cw.MaxRangeAngleDeg, cw.MaxCarryXM + state.BehindBaselineM);
        }
        else
        {
            mrAtBaseline = ServePhysics.MaxRange(
                contactHeightM: state.ContactHeightM,
                speedMs: speedMs,
                rpm: state.SpinRpm,
                tiltDeg: state.SpinTiltDeg,
                behindM: 0.0,
                dt: 2e-3,
                tMax: 8.0,
                enableGravity: state.EnableGravity,
                enableDrag: state.EnableDrag,
                enableMagnus: state.EnableMagnus);
        }

        var points = new List<StandingBackPoint>(15);

        for (var step = -2; step <= 12; step++)
        {
            var d = step * 0.5;
            var shiftedMr = new MaxRangeResult(mrAtBaseline.AngleDeg, mrAtBaseline.CarryXM - d);
            var w = ServePhysics.ServeWindow(
                contactHeightM: state.ContactHeightM,
                speedMs: speedMs,
                rpm: state.SpinRpm,
                tiltDeg: state.SpinTiltDeg,
                behindM: d,
                iterations: 20,
                dt: 2e-3,
                tMax: 8.0,
                precomputedMaxRange: shiftedMr,
                enableGravity: state.EnableGravity,
                enableDrag: state.EnableDrag,
                enableMagnus: state.EnableMagnus);

            double? tRec = null;
            if (w.IsFeasible)
            {
                var sim = ServePhysics.Simulate(
                    new Vec3(-d, 0.0, state.ContactHeightM),
                    ServePhysics.LaunchVelocity(speedMs, w.SafestAimDeg),
                    omega,
                    new SimulationOptions(
                        Dt: 2e-3,
                        TMax: 8.0,
                        XReceiver: rx,
                        DoBounce: true,
                        RecordPath: false,
                        BounceE: surface.RestitutionE,
                        BounceMu: surface.FrictionMu,
                        EnableGravity: state.EnableGravity,
                        EnableDrag: state.EnableDrag,
                        EnableMagnus: state.EnableMagnus,
                        StopAtReceiver: true));
                tRec = sim.TReceiver;
            }

            points.Add(new StandingBackPoint(
                BehindM: d,
                BestInRate: FaultModel.BestAimInRate(w, state.AimScatterDeg),
                ReceiverTimeSeconds: tRec));
        }

        return points;
    }

    private static IReadOnlyList<Vec3> BuildDisplayPath(IReadOnlyList<Vec3>? rawPath, bool hitsNet, double? zNet)
    {
        if (rawPath is null || rawPath.Count == 0)
            return [];

        if (hitsNet)
        {
            var clipped = new List<Vec3>();
            for (var i = 0; i < rawPath.Count; i++)
            {
                if (rawPath[i].X >= PhysicsConstants.XNet)
                {
                    if (i > 0)
                        clipped.Add(new Vec3(PhysicsConstants.XNet, rawPath[i].Y, Math.Max(zNet ?? PhysicsConstants.Radius, PhysicsConstants.Radius)));
                    break;
                }

                if (i % 4 == 0 || i == rawPath.Count - 1)
                    clipped.Add(rawPath[i]);
            }

            return clipped;
        }

        return DownsamplePath(rawPath, stride: 4);
    }

    public static IReadOnlyList<Vec3> DownsamplePath(IReadOnlyList<Vec3>? rawPath, int stride = 4)
    {
        if (rawPath is null || rawPath.Count == 0)
            return [];

        var outList = new List<Vec3>(rawPath.Count / stride + 4);
        for (var i = 0; i < rawPath.Count; i++)
        {
            var isBouncePoint = i > 0 && rawPath[i].Z <= PhysicsConstants.Radius + 1e-4;
            if (i % stride == 0 || i == rawPath.Count - 1 || isBouncePoint)
                outList.Add(rawPath[i]);
        }

        return outList;
    }
}
