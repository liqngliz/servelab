namespace ServeLab.Core.Physics;

public enum UpperFaultKind
{
    Long,
    Net
}

public readonly record struct MaxRangeResult(double AngleDeg, double CarryXM);

/// <summary>
/// Direction of a serve for the elevation-only searches: contact point offset from the centre mark (y, m),
/// launch azimuth (deg, + = server's left) with the spin axis turned to match, and whether the net check uses
/// the height where the ball crosses (V-shaped net) instead of the centre strap. Default = classic serve from
/// the centre mark straight down the T.
/// </summary>
public readonly record struct ServeFrame(double ContactY = 0.0, double AzimuthDeg = 0.0, bool VNet = false)
{
    public bool IsClassic => ContactY == 0.0 && AzimuthDeg == 0.0 && !VNet;

    public Vec3 Contact(double behindM, double contactHeightM) => new(-behindM, ContactY, contactHeightM);

    public Vec3 Launch(double speedMs, double elevationDeg) => ServePhysics.LaunchVelocity(speedMs, elevationDeg, AzimuthDeg);

    /// <summary>(topspin, sidespin) axis turned with the serve direction, so topspin stays perpendicular to it.</summary>
    public Vec3 Spin(double rpm, double tiltDeg)
    {
        var w = ServePhysics.SpinVector(rpm, tiltDeg);
        if (AzimuthDeg == 0.0)
            return w;
        var a = AzimuthDeg * PhysicsConstants.DegToRad;
        return new Vec3(-w.Y * Math.Sin(a), w.Y * Math.Cos(a), w.Z);
    }

    /// <summary>Net top plus one ball radius where this serve crosses.</summary>
    public double NetNeed(SimulationResult sim, double classicNetHeightM = PhysicsConstants.NetHeightCentre) =>
        (VNet ? Calibration.CourtGeometry.NetHeightAtY(sim.YNet ?? 0.0) : classicNetHeightM) + PhysicsConstants.Radius;
}

public readonly record struct SimulationOptions(
    double Dt = 1e-3,
    double TMax = 2.0,
    double XNet = PhysicsConstants.XNet,
    double? XReceiver = null,
    bool DoBounce = true,
    bool RecordPath = false,
    double SpinDecayTau = double.PositiveInfinity,
    double BounceE = PhysicsConstants.BounceE,
    double BounceMu = PhysicsConstants.BounceMu,
    bool EnableGravity = true,
    bool EnableDrag = true,
    bool EnableMagnus = true,
    bool StopAtReceiver = true,
    double StopPastReceiverMarginM = 8.0);

public sealed record SimulationResult(
    double? ZNet,
    double? TNet,
    double? VNetMs,
    double? XLand,
    double? YLand,
    double? TLand,
    double? VLandMs,
    double? AngleInDeg,
    double? VAfterMs,
    double? AngleOutDeg,
    double? RpmAfter,
    double? BouncePeakX,
    double? BouncePeakZ,
    double? ZBaseline,
    double? ZReceiver,
    double? TReceiver,
    double? VReceiverMs,
    double? XSecondBounce,
    IReadOnlyList<Vec3>? Path,
    double? YNet = null);

public readonly record struct ServeWindowResult(
    double LowDeg,
    double HighDeg,
    UpperFaultKind UpperFaultKind = UpperFaultKind.Long,
    double MaxRangeAngleDeg = double.NaN,
    double MaxCarryXM = double.NaN)
{
    public bool IsFeasible => HighDeg > LowDeg;
    public double WidthDeg => HighDeg - LowDeg;
    public double MidDeg => 0.5 * (LowDeg + HighDeg);
    public double SafestAimDeg => double.IsFinite(MaxRangeAngleDeg)
        ? Math.Min(MidDeg, MaxRangeAngleDeg)
        : MidDeg;
}

/// <summary>
/// 3D tennis serve flight and bounce physics ported from reference/serve_sim.py
/// with corrected golden-section max-range and two-regime launch-window search.
/// Coordinates: +x down court, +y server's left, +z up; +y spin = topspin.
/// </summary>
public static class ServePhysics
{
    private const double GoldenRatioConj = 0.6180339887498949;
    private const double GoldenRatioComp = 1.0 - GoldenRatioConj;

    public static (double Cd, double Cl) AeroCoeffs(double speedMs, double omegaPerpRadS)
    {
        var s = speedMs > 0.0 ? PhysicsConstants.Radius * omegaPerpRadS / Math.Max(speedMs, 1e-9) : 0.0;
        if (s < 1e-9) s = 1e-9;
        var cl = 1.0 / (2.022 + 0.981 / s);
        var cd = 0.508 + Math.Pow(22.053 + 4.196 * Math.Pow(s, -2.5), -0.4);
        return (cd, cl);
    }

    public static Vec3 Acceleration(
        Vec3 vel,
        Vec3 omega,
        bool enableGravity = true,
        bool enableDrag = true,
        bool enableMagnus = true)
    {
        var v = vel.Length();
        var invV = 1.0 / Math.Max(v, 1e-9);
        var vhat = vel * invV;
        var wxv = Vec3.Cross(omega, vhat);
        var wPerp = wxv.Length();
        var (cd, cl) = AeroCoeffs(v, wPerp);

        var ax = 0.0;
        var ay = 0.0;
        var az = enableGravity ? -PhysicsConstants.G : 0.0;

        if (enableDrag)
        {
            var dragFactor = -PhysicsConstants.KAero * cd * v;
            ax += dragFactor * vel.X;
            ay += dragFactor * vel.Y;
            az += dragFactor * vel.Z;
        }

        if (enableMagnus && wPerp > 0.0)
        {
            var liftScale = PhysicsConstants.KAero * cl * v * v / Math.Max(wPerp, 1e-12);
            ax += liftScale * wxv.X;
            ay += liftScale * wxv.Y;
            az += liftScale * wxv.Z;
        }

        return new Vec3(ax, ay, az);
    }

    public static Vec3 SpinVector(double rpm, double tiltDeg = 0.0)
    {
        var t = tiltDeg * PhysicsConstants.DegToRad;
        var w = rpm * PhysicsConstants.RpmToRadPerSec;
        return new Vec3(0.0, w * Math.Cos(t), w * Math.Sin(t));
    }

    public static Vec3 LaunchVelocity(double speedMs, double elevDeg, double azimDeg = 0.0)
    {
        var e = elevDeg * PhysicsConstants.DegToRad;
        var a = azimDeg * PhysicsConstants.DegToRad;
        var cosE = Math.Cos(e);
        return new Vec3(speedMs * cosE * Math.Cos(a), speedMs * cosE * Math.Sin(a), speedMs * Math.Sin(e));
    }

    public static double ContactHeight(double bodyHeightM, double factor = 1.5) => factor * bodyHeightM;

    public static (double SpeedMs, double SpinRpm) RacketToBall(
        double vRacketMs,
        double brushDeg,
        double ratio = 1.40,
        double grip = 0.45)
    {
        var b = brushDeg * PhysicsConstants.DegToRad;
        var vn = ratio * vRacketMs * Math.Cos(b);
        var vt = grip * vRacketMs * Math.Sin(b);
        var speed = Math.Sqrt(vn * vn + vt * vt);
        var rpm = (vt / PhysicsConstants.Radius) / PhysicsConstants.RpmToRadPerSec;
        return (speed, rpm);
    }

    public static (Vec3 Velocity, Vec3 Omega) Bounce(
        Vec3 vel,
        Vec3 omega,
        double e = PhysicsConstants.BounceE,
        double mu = PhysicsConstants.BounceMu,
        double iFactor = PhysicsConstants.IFactor)
    {
        var vzIn = vel.Z;
        var rc = new Vec3(0.0, 0.0, -PhysicsConstants.Radius);
        var slipRaw = vel + Vec3.Cross(omega, rc);
        var slip = new Vec3(slipRaw.X, slipRaw.Y, 0.0);
        var s = slip.Length();
        var shat = slip / Math.Max(s, 1e-12);

        var jSlide = mu * (1.0 + e) * PhysicsConstants.Mass * Math.Abs(vzIn);
        var jGrip = PhysicsConstants.Mass * s / (1.0 + 1.0 / iFactor);
        var j = Math.Min(jSlide, jGrip);
        var impulse = (-j) * shat;

        var vAfter = vel + impulse / PhysicsConstants.Mass;
        var vOut = new Vec3(vAfter.X, vAfter.Y, -e * vzIn);
        var inertia = iFactor * PhysicsConstants.Mass * PhysicsConstants.Radius * PhysicsConstants.Radius;
        var wOut = omega + Vec3.Cross(rc, impulse) / inertia;
        return (vOut, wOut);
    }

    public static SimulationResult Simulate(Vec3 pos0, Vec3 vel0, Vec3 omega0, SimulationOptions? options = null)
    {
        var opt = options ?? new SimulationOptions();
        var dt = opt.Dt;
        var tMax = opt.TMax;
        var xNet = opt.XNet;
        var xReceiver = opt.XReceiver;
        var decay = double.IsPositiveInfinity(opt.SpinDecayTau) ? 1.0 : Math.Exp(-dt / opt.SpinDecayTau);

        var pos = pos0;
        var vel = vel0;
        var omg = omega0;

        double? zNet = null, tNet = null, vNet = null, yNet = null;
        double? xLand = null, yLand = null, tLand = null, vLand = null, angleIn = null;
        double? vAfter = null, angleOut = null, rpmAfter = null;
        double? xPeak2 = null, zBaseline = null, zRec = null, tRec = null, vRec = null, xSecondBounce = null;
        var zPeak2 = double.NegativeInfinity;

        var bounced = false;
        var done = false;
        var path = opt.RecordPath ? new List<Vec3>(2048) { pos } : null;

        var t = 0.0;
        while (t < tMax && !done)
        {
            var k1p = vel;
            var k1v = Acceleration(vel, omg, opt.EnableGravity, opt.EnableDrag, opt.EnableMagnus);

            var v2 = vel + 0.5 * dt * k1v;
            var k2p = v2;
            var k2v = Acceleration(v2, omg, opt.EnableGravity, opt.EnableDrag, opt.EnableMagnus);

            var v3 = vel + 0.5 * dt * k2v;
            var k3p = v3;
            var k3v = Acceleration(v3, omg, opt.EnableGravity, opt.EnableDrag, opt.EnableMagnus);

            var v4 = vel + dt * k3v;
            var k4p = v4;
            var k4v = Acceleration(v4, omg, opt.EnableGravity, opt.EnableDrag, opt.EnableMagnus);

            var npos = pos + (dt / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p);
            var nvel = vel + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v);
            var nt = t + dt;

            // Net crossing (before bounce)
            if (!bounced && pos.X < xNet && npos.X >= xNet)
            {
                var f = (xNet - pos.X) / (npos.X - pos.X);
                zNet = pos.Z + f * (npos.Z - pos.Z);
                yNet = pos.Y + f * (npos.Y - pos.Y);
                tNet = t + f * dt;
                vNet = (vel + f * (nvel - vel)).Length();
            }

            // First bounce
            if (!bounced && npos.Z <= PhysicsConstants.Radius)
            {
                var f = (pos.Z - PhysicsConstants.Radius) / (pos.Z - npos.Z);
                var pHit = pos + f * (npos - pos);
                var vHit = vel + f * (nvel - vel);
                xLand = pHit.X;
                yLand = pHit.Y;
                tLand = t + f * dt;
                vLand = vHit.Length();
                angleIn = Math.Atan2(-vHit.Z, Math.Sqrt(vHit.X * vHit.X + vHit.Y * vHit.Y)) * PhysicsConstants.RadToDeg;

                if (opt.DoBounce && xReceiver.HasValue)
                {
                    var (vOut, wOut) = Bounce(vHit, omg, opt.BounceE, opt.BounceMu);
                    vAfter = vOut.Length();
                    angleOut = Math.Atan2(vOut.Z, Math.Sqrt(vOut.X * vOut.X + vOut.Y * vOut.Y)) * PhysicsConstants.RadToDeg;
                    rpmAfter = wOut.Length() / PhysicsConstants.RpmToRadPerSec;

                    // Matches serve_sim.py restart at contact point with next step timestamp nt
                    npos = new Vec3(pHit.X, pHit.Y, PhysicsConstants.Radius + 1e-6);
                    nvel = vOut;
                    omg = wOut;
                    bounced = true;
                }
                else
                {
                    done = true;
                    if (path is not null)
                        path.Add(new Vec3(pHit.X, pHit.Y, PhysicsConstants.Radius));
                }
            }

            // After bounce: peak, far baseline, receiver plane, second bounce
            if (!done && bounced && xReceiver.HasValue)
            {
                var rx = xReceiver.Value;
                if (npos.Z > zPeak2)
                {
                    zPeak2 = npos.Z;
                    xPeak2 = npos.X;
                }

                if (!zBaseline.HasValue && pos.X < PhysicsConstants.XFarBaseline && npos.X >= PhysicsConstants.XFarBaseline)
                {
                    var fBl = (PhysicsConstants.XFarBaseline - pos.X) / (npos.X - pos.X);
                    zBaseline = pos.Z + fBl * (npos.Z - pos.Z);
                }

                if (!zRec.HasValue && pos.X < rx && npos.X >= rx)
                {
                    var fRec = (rx - pos.X) / (npos.X - pos.X);
                    zRec = pos.Z + fRec * (npos.Z - pos.Z);
                    tRec = t + fRec * dt;
                    vRec = (vel + fRec * (nvel - vel)).Length();
                    if (opt.StopAtReceiver)
                        done = true;
                }

                if (!done && npos.Z < PhysicsConstants.Radius && nvel.Z < 0.0)
                {
                    var f2 = (pos.Z - PhysicsConstants.Radius) / (pos.Z - npos.Z);
                    xSecondBounce = pos.X + f2 * (npos.X - pos.X);
                    if (path is not null)
                        path.Add(new Vec3(xSecondBounce.Value, pos.Y + f2 * (npos.Y - pos.Y), PhysicsConstants.Radius));
                    done = true;
                }

                if (!done && !opt.StopAtReceiver && npos.X > rx + opt.StopPastReceiverMarginM)
                    done = true;
            }

            if (!done)
            {
                pos = npos;
                vel = nvel;
                if (path is not null)
                    path.Add(pos);
            }

            if (decay != 1.0)
                omg *= decay;

            t = nt;
        }

        double? peakZOut = double.IsFinite(zPeak2) ? zPeak2 : null;
        return new SimulationResult(
            ZNet: zNet,
            TNet: tNet,
            VNetMs: vNet,
            XLand: xLand,
            YLand: yLand,
            TLand: tLand,
            VLandMs: vLand,
            AngleInDeg: angleIn,
            VAfterMs: vAfter,
            AngleOutDeg: angleOut,
            RpmAfter: rpmAfter,
            BouncePeakX: peakZOut.HasValue ? xPeak2 : null,
            BouncePeakZ: peakZOut,
            ZBaseline: zBaseline,
            ZReceiver: zRec,
            TReceiver: tRec,
            VReceiverMs: vRec,
            XSecondBounce: xSecondBounce,
            Path: path,
            YNet: yNet);
    }

    /// <summary>
    /// Finds the launch angle that maximizes carry distance via golden-section search on [-30, +70] deg.
    /// A missing landing (flew past tMax) is treated as 1000 m (very long), never short.
    /// </summary>
    public static MaxRangeResult MaxRange(
        double contactHeightM,
        double speedMs,
        double rpm = 0.0,
        double tiltDeg = 0.0,
        double behindM = 0.0,
        double dt = 1e-3,
        double tMax = 8.0,
        bool enableGravity = true,
        bool enableDrag = true,
        bool enableMagnus = true,
        ServeFrame frame = default)
    {
        var pos0 = frame.Contact(behindM, contactHeightM);
        var omega = frame.Spin(rpm, tiltDeg);
        var opts = new SimulationOptions(
            Dt: dt,
            TMax: tMax,
            XReceiver: null,
            DoBounce: false,
            RecordPath: false,
            EnableGravity: enableGravity,
            EnableDrag: enableDrag,
            EnableMagnus: enableMagnus);

        double EvalCarry(double thetaDeg)
        {
            var r = Simulate(pos0, frame.Launch(speedMs, thetaDeg), omega, opts);
            return r.XLand ?? 1e3;
        }

        double a = -30.0, b = 70.0;
        var m1 = a + (b - a) * GoldenRatioComp;
        var m2 = a + (b - a) * GoldenRatioConj;
        var f1 = EvalCarry(m1);
        var f2 = EvalCarry(m2);

        for (var i = 0; i < 40; i++)
        {
            if (f1 < f2)
            {
                a = m1;
                m1 = m2;
                f1 = f2;
                m2 = a + (b - a) * GoldenRatioConj;
                f2 = EvalCarry(m2);
            }
            else
            {
                b = m2;
                m2 = m1;
                f2 = f1;
                m1 = a + (b - a) * GoldenRatioComp;
                f1 = EvalCarry(m1);
            }
        }

        var th = 0.5 * (a + b);
        return new MaxRangeResult(th, EvalCarry(th));
    }

    /// <summary>
    /// Computes the launch-angle window [LowDeg, HighDeg] that clears the net and lands in the service box.
    /// Below the max-range angle, carry and net clearance both increase with angle.
    /// If max carry cannot reach xLim, the upper edge is a steep lob falling back into the net (UpperFaultKind.Net).
    /// </summary>
    public static ServeWindowResult ServeWindow(
        double contactHeightM,
        double speedMs,
        double rpm = 0.0,
        double tiltDeg = 0.0,
        double behindM = 0.0,
        double netMarginM = 0.0,
        double depthMarginM = 0.0,
        double netHeightM = PhysicsConstants.NetHeightCentre,
        int iterations = 26,
        double dt = 1e-3,
        double tMax = 8.0,
        MaxRangeResult? precomputedMaxRange = null,
        bool enableGravity = true,
        bool enableDrag = true,
        bool enableMagnus = true,
        ServeFrame frame = default)
    {
        var pos0 = frame.Contact(behindM, contactHeightM);
        var omega = frame.Spin(rpm, tiltDeg);
        var xLim = PhysicsConstants.XServiceLine - depthMarginM;
        var opts = new SimulationOptions(
            Dt: dt,
            TMax: tMax,
            XReceiver: null,
            DoBounce: false,
            RecordPath: false,
            EnableGravity: enableGravity,
            EnableDrag: enableDrag,
            EnableMagnus: enableMagnus);

        SimulationResult FlyAt(double thetaDeg) => Simulate(pos0, frame.Launch(speedMs, thetaDeg), omega, opts);
        bool Clears(double thetaDeg)
        {
            var r = FlyAt(thetaDeg);
            return (r.ZNet ?? -1.0) >= frame.NetNeed(r, netHeightM) + netMarginM;
        }

        var mr = precomputedMaxRange ?? MaxRange(contactHeightM, speedMs, rpm, tiltDeg, behindM, dt, tMax, enableGravity, enableDrag, enableMagnus, frame);
        double a0 = -30.0, a1 = mr.AngleDeg;
        if (!Clears(a1))
            return new ServeWindowResult(a1, a1, UpperFaultKind.Long, mr.AngleDeg, mr.CarryXM);

        for (var i = 0; i < iterations; i++)
        {
            var m = 0.5 * (a0 + a1);
            if (Clears(m)) a1 = m;
            else a0 = m;
        }

        var lo = a1;
        double hi;
        UpperFaultKind hiKind;
        if (mr.CarryXM > xLim)
        {
            double b0 = lo, b1 = mr.AngleDeg;
            for (var i = 0; i < iterations; i++)
            {
                var m = 0.5 * (b0 + b1);
                var r = FlyAt(m);
                if (r.XLand.HasValue && r.XLand.Value <= xLim) b0 = m;
                else b1 = m;
            }
            hi = b0;
            hiKind = UpperFaultKind.Long;
        }
        else
        {
            double b0 = mr.AngleDeg, b1 = 89.0;
            for (var i = 0; i < iterations; i++)
            {
                var m = 0.5 * (b0 + b1);
                if (Clears(m)) b0 = m;
                else b1 = m;
            }
            hi = b0;
            hiKind = UpperFaultKind.Net;
        }

        return new ServeWindowResult(lo, hi, hiKind, mr.AngleDeg, mr.CarryXM);
    }

    /// <summary>
    /// Finds the launch angle on the rising side of the carry curve [-30, thMax] that lands at targetXM,
    /// or returns thMax when targetXM exceeds max carry.
    /// </summary>
    public static double AimForTargetX(
        double contactHeightM,
        double speedMs,
        double targetXM,
        double rpm = 0.0,
        double tiltDeg = 0.0,
        double behindM = 0.0,
        int iterations = 26,
        double dt = 1e-3,
        double tMax = 8.0,
        MaxRangeResult? precomputedMaxRange = null,
        bool enableGravity = true,
        bool enableDrag = true,
        bool enableMagnus = true,
        ServeFrame frame = default)
    {
        var mr = precomputedMaxRange ?? MaxRange(contactHeightM, speedMs, rpm, tiltDeg, behindM, dt, tMax, enableGravity, enableDrag, enableMagnus, frame);
        if (targetXM >= mr.CarryXM)
            return mr.AngleDeg;

        var pos0 = frame.Contact(behindM, contactHeightM);
        var omega = frame.Spin(rpm, tiltDeg);
        var opts = new SimulationOptions(
            Dt: dt,
            TMax: tMax,
            XReceiver: null,
            DoBounce: false,
            RecordPath: false,
            EnableGravity: enableGravity,
            EnableDrag: enableDrag,
            EnableMagnus: enableMagnus);

        double a0 = -30.0, a1 = mr.AngleDeg;
        for (var i = 0; i < iterations; i++)
        {
            var m = 0.5 * (a0 + a1);
            var r = Simulate(pos0, frame.Launch(speedMs, m), omega, opts);
            if (r.XLand.HasValue && r.XLand.Value < targetXM) a0 = m;
            else a1 = m;
        }

        return 0.5 * (a0 + a1);
    }

    public static double MaxSpeedMs(
        double contactHeightM,
        double rpm = 0.0,
        double tiltDeg = 0.0,
        double behindM = 0.0,
        double minWindowDeg = 0.0,
        double netMarginM = 0.0,
        double depthMarginM = 0.0)
    {
        const double vMin = 20.0;
        const int count = 76; // 20..95 step 1 m/s
        var margins = new double[count];
        var lastGood = -1;

        for (var i = 0; i < count; i++)
        {
            var v = vMin + i;
            var w = ServeWindow(contactHeightM, v, rpm, tiltDeg, behindM, netMarginM, depthMarginM);
            margins[i] = w.WidthDeg - minWindowDeg;
            if (margins[i] >= 0.0)
                lastGood = i;
        }

        if (lastGood < 0)
            return double.NaN;
        if (lastGood == count - 1)
            return double.PositiveInfinity;

        var vGood = vMin + lastGood;
        return vGood + margins[lastGood] / (margins[lastGood] - margins[lastGood + 1]);
    }
}
