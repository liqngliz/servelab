using ServeLab.Core.Calibration;

namespace ServeLab.Core.Physics;

/// <summary>Where the server stands: on the centre mark serving down the T (classic), or on the deuce or ad side.</summary>
public enum ServeSide
{
    Centre,
    Deuce,
    Ad
}

/// <summary>Aim point across the diagonal service box.</summary>
public enum ServeTarget
{
    T,
    Body,
    Wide
}

/// <summary>Landing point of one aim, in court metres (+x down court, +y server's left).</summary>
public readonly record struct LandingPoint(double X, double Y);

/// <summary>
/// Landing area of a serve in plan view: the aim that lands on the target, the 2D Gaussian of landings from
/// aim scatter in both elevation and azimuth (mean, covariance), and the chance of each outcome against the
/// V-shaped net and the target box lines.
/// </summary>
public sealed record ServeLandingZone(
    Vec3 Contact,
    LandingPoint Target,
    double ElevationDeg,
    double AzimuthDeg,
    LandingPoint Mean,
    double VarX,
    double VarY,
    double CovXY,
    double PIn,
    double PNet,
    double PLong,
    double PWide,
    double BoxYMin,
    double BoxYMax)
{
    /// <summary>Ellipse of the landing Gaussian at <paramref name="sigmas"/>: semi-axes (m) and rotation of the first axis from +x (deg).</summary>
    public (double A, double B, double AngleDeg) Ellipse(double sigmas)
    {
        var tr = VarX + VarY;
        var det = VarX * VarY - CovXY * CovXY;
        var disc = Math.Sqrt(Math.Max(0.0, tr * tr / 4.0 - det));
        var l1 = Math.Max(0.0, tr / 2.0 + disc);
        var l2 = Math.Max(0.0, tr / 2.0 - disc);
        var angle = 0.5 * Math.Atan2(2.0 * CovXY, VarX - VarY) * PhysicsConstants.RadToDeg;
        return (sigmas * Math.Sqrt(l1), sigmas * Math.Sqrt(l2), angle);
    }
}

public static class ServeLabLanding
{
    /// <summary>Server's distance from the centre mark when serving from the deuce or ad side.</summary>
    public const double StandOffsetM = 0.8;

    /// <summary>Distance of the T and wide targets inside the box lines.</summary>
    public const double TargetInsetM = 0.4;

    private const double Dt = 2e-3;
    private const int GridHalf = 4;        // 9 x 9 simulated aims over +-3 sigma
    private const double GridSigmas = 3.0;
    private const int FineHalf = 30;       // 61 x 61 interpolated aims for the probabilities

    /// <summary>Server position (contact point) for the state.</summary>
    public static Vec3 ContactPoint(ServeLabState state) => new(
        -state.BehindBaselineM,
        state.Side switch { ServeSide.Deuce => -StandOffsetM, ServeSide.Ad => StandOffsetM, _ => 0.0 },
        state.ContactHeightM);

    /// <summary>Sign of the target box's y side: deuce serves land on the server's left (+y), ad serves on the right.</summary>
    public static int BoxSign(ServeSide side) => side == ServeSide.Ad ? -1 : 1;

    public static LandingPoint TargetPoint(ServeLabState state)
    {
        var x = PhysicsConstants.XServiceLine - state.DepthInsideServiceLineM;
        if (state.Side == ServeSide.Centre)
            return new LandingPoint(x, 0.0);
        var lateral = Math.Clamp(state.AimFromCentreLineM, 0.0, CourtGeometry.HalfSinglesWidth);
        return new LandingPoint(x, BoxSign(state.Side) * lateral);
    }

    /// <summary>Aim distances from the centre line for the T, body and wide shortcuts.</summary>
    public static double AimFromCentreLine(ServeTarget target) => target switch
    {
        ServeTarget.T => TargetInsetM,
        ServeTarget.Body => CourtGeometry.HalfSinglesWidth / 2.0,
        _ => CourtGeometry.HalfSinglesWidth - TargetInsetM
    };

    /// <summary>Spin vector for a serve launched at <paramref name="azimuthDeg"/>: the state's (topspin, sidespin) axis turned with the serve direction.</summary>
    public static Vec3 SpinFor(ServeLabState state, double azimuthDeg) =>
        new ServeFrame(0.0, azimuthDeg).Spin(state.SpinRpm, state.SpinTiltDeg);

    public static SimulationResult Fly(ServeLabState state, double elevationDeg, double azimuthDeg, SimulationOptions? options = null) =>
        ServePhysics.Simulate(
            ContactPoint(state),
            ServePhysics.LaunchVelocity(state.SpeedKmh / 3.6, elevationDeg, azimuthDeg),
            SpinFor(state, azimuthDeg),
            options ?? FlightOptions(state));

    private static SimulationOptions FlightOptions(ServeLabState state) => new(
        Dt: Dt,
        TMax: 6.0,
        DoBounce: false,
        RecordPath: false,
        EnableGravity: state.EnableGravity,
        EnableDrag: state.EnableDrag,
        EnableMagnus: state.EnableMagnus);

    /// <summary>
    /// Elevation and azimuth that land on the target, by Newton steps on (xLand, yLand) from the straight-line
    /// azimuth and the depth-only aim; sidespin curve and the longer cross-court distance are in the flight.
    /// </summary>
    public static (double ElevationDeg, double AzimuthDeg) SolveAim(ServeLabState state, double depthOnlyAimDeg)
    {
        var p0 = ContactPoint(state);
        var target = TargetPoint(state);
        var el = depthOnlyAimDeg;
        var az = Math.Atan2(target.Y - p0.Y, target.X - p0.X) * PhysicsConstants.RadToDeg;
        var opts = FlightOptions(state);

        (double X, double Y)? Land(double e, double a)
        {
            var r = Fly(state, e, a, opts);
            return r.XLand is { } x && r.YLand is { } y ? (x, y) : null;
        }

        const double h = 0.05;
        for (var it = 0; it < 8; it++)
        {
            if (Land(el, az) is not { } f)
                break;
            var ex = f.X - target.X;
            var ey = f.Y - target.Y;
            if (Math.Abs(ex) < 0.01 && Math.Abs(ey) < 0.01)
                break;
            if (Land(el + h, az) is not { } fe || Land(el, az + h) is not { } fa)
                break;
            var j11 = (fe.X - f.X) / h; var j12 = (fa.X - f.X) / h;
            var j21 = (fe.Y - f.Y) / h; var j22 = (fa.Y - f.Y) / h;
            var det = j11 * j22 - j12 * j21;
            if (Math.Abs(det) < 1e-9)
                break;
            var de = (j22 * ex - j12 * ey) / det;
            var da = (-j21 * ex + j11 * ey) / det;
            // Past the maximum carry the depth no longer rises with elevation: keep steps small.
            el -= Math.Clamp(de, -2.0, 2.0);
            az -= Math.Clamp(da, -2.0, 2.0);
        }

        return (el, az);
    }

    /// <summary>
    /// Landing area and outcome odds for aim scatter <c>state.AimScatterDeg</c> (one sigma, in elevation and in
    /// azimuth): 81 simulated aims over +-3 sigma, bilinearly interpolated to a 61 x 61 Gaussian-weighted grid.
    /// Net: the ball's centre crosses below the net top at its crossing point plus one ball radius (V-shaped net).
    /// In: lands at or before the service line, past the net, between the centre line and the singles sideline of
    /// the target box (classic centre serves: either box).
    /// </summary>
    public static ServeLandingZone Compute(ServeLabState state, double elevationDeg, double azimuthDeg)
    {
        var sigma = Math.Max(1e-3, state.AimScatterDeg);
        var opts = FlightOptions(state);
        var n = 2 * GridHalf + 1;
        var step = GridSigmas / GridHalf;
        var lx = new double[n, n];
        var ly = new double[n, n];
        var margin = new double[n, n];
        for (var i = 0; i < n; i++)
        {
            for (var j = 0; j < n; j++)
            {
                var r = Fly(state, elevationDeg + (i - GridHalf) * step * sigma, azimuthDeg + (j - GridHalf) * step * sigma, opts);
                lx[i, j] = r.XLand ?? double.NaN;
                ly[i, j] = r.YLand ?? double.NaN;
                margin[i, j] = r.ZNet is { } z
                    ? z - (CourtGeometry.NetHeightAtY(r.YNet ?? 0.0) + PhysicsConstants.Radius)
                    : -1.0;
            }
        }

        double Interp(double[,] g, double u, double v)
        {
            var i0 = Math.Clamp((int)Math.Floor(u), 0, n - 2);
            var j0 = Math.Clamp((int)Math.Floor(v), 0, n - 2);
            var fu = u - i0;
            var fv = v - j0;
            return g[i0, j0] * (1 - fu) * (1 - fv) + g[i0 + 1, j0] * fu * (1 - fv)
                 + g[i0, j0 + 1] * (1 - fu) * fv + g[i0 + 1, j0 + 1] * fu * fv;
        }

        var sign = BoxSign(state.Side);
        var (yMin, yMax) = state.Side == ServeSide.Centre
            ? (-CourtGeometry.HalfSinglesWidth, CourtGeometry.HalfSinglesWidth)
            : sign > 0 ? (0.0, CourtGeometry.HalfSinglesWidth) : (-CourtGeometry.HalfSinglesWidth, 0.0);

        double wSum = 0, pIn = 0, pNet = 0, pLong = 0, pWide = 0;
        double mx = 0, my = 0, sxx = 0, syy = 0, sxy = 0, wLand = 0;
        var fineStep = GridSigmas / FineHalf;
        for (var a = -FineHalf; a <= FineHalf; a++)
        {
            for (var b = -FineHalf; b <= FineHalf; b++)
            {
                var za = a * fineStep;
                var zb = b * fineStep;
                var w = Math.Exp(-0.5 * (za * za + zb * zb));
                wSum += w;
                var u = (za / step) + GridHalf;
                var v = (zb / step) + GridHalf;
                var x = Interp(lx, u, v);
                var y = Interp(ly, u, v);
                var m = Interp(margin, u, v);
                if (!double.IsFinite(x) || !double.IsFinite(y) || m < 0.0)
                {
                    pNet += w;
                    continue;
                }

                wLand += w;
                mx += w * x;
                my += w * y;
                sxx += w * x * x;
                syy += w * y * y;
                sxy += w * x * y;
                if (x > PhysicsConstants.XServiceLine)
                    pLong += w;
                else if (x < PhysicsConstants.XNet || y < yMin || y > yMax)
                    pWide += w;
                else
                    pIn += w;
            }
        }

        if (wLand > 0)
        {
            mx /= wLand; my /= wLand;
            sxx = sxx / wLand - mx * mx;
            syy = syy / wLand - my * my;
            sxy = sxy / wLand - mx * my;
        }

        return new ServeLandingZone(
            Contact: ContactPoint(state),
            Target: TargetPoint(state),
            ElevationDeg: elevationDeg,
            AzimuthDeg: azimuthDeg,
            Mean: new LandingPoint(mx, my),
            VarX: Math.Max(0.0, sxx),
            VarY: Math.Max(0.0, syy),
            CovXY: sxy,
            PIn: pIn / wSum,
            PNet: pNet / wSum,
            PLong: pLong / wSum,
            PWide: pWide / wSum,
            BoxYMin: yMin,
            BoxYMax: yMax);
    }
}
