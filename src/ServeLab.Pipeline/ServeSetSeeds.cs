using ServeLab.Core.Detection;
using ServeLab.Core.Analysis;
using ServeLab.Core.Physics;

namespace ServeLab.Pipeline;

/// <summary>
/// Serve Lab starting values from one serve type of an upload (HANDOFF.md section 4, "After an upload").
/// Null values keep the Serve Lab default.
/// </summary>
public sealed record ServeSetSeed(
    string Label,
    int ServeCount,
    int DroppedCount,
    double SpeedKmh,
    double? TopspinRpm,
    double? ContactHeightM,
    double? DepthInsideServiceLineM,
    double? AimScatterDeg,
    bool ScatterUncertain,
    bool SpinRough,
    IReadOnlyList<ServeMeasurement> Serves,
    double? TravelAverageKmh = null,
    double? BounceSpeedKmh = null,
    int InCount = 0,
    int FaultCount = 0,
    int CloseCount = 0,
    double? SidespinRpm = null,
    int UnreliableHeightCount = 0)
{
    /// <summary>Spin rate of the median topspin and sidespin together (rpm), or null without a topspin value.</summary>
    public double? TotalSpinRpm => TopspinRpm is { } top ? double.Hypot(top, SidespinRpm ?? 0.0) : null;

    /// <summary>
    /// Lab spin (signed rpm) and axis tilt (degrees, 0 = pure topspin, +-90 = pure sidespin) for the vector
    /// (topspin, sidespin): SpinVector(rpm, tilt) = (0, rpm cos tilt, rpm sin tilt).
    /// </summary>
    public static (double Rpm, double TiltDeg) SpinAxis(double topspinRpm, double sidespinRpm)
    {
        var total = double.Hypot(topspinRpm, sidespinRpm);
        if (total < 1e-9)
            return (0.0, 0.0);
        return topspinRpm >= 0
            ? (total, Math.Atan2(sidespinRpm, topspinRpm) * 180.0 / Math.PI)
            : (-total, Math.Atan2(-sidespinRpm, -topspinRpm) * 180.0 / Math.PI);
    }

    /// <summary>Measured values on <paramref name="state"/>; the speed slider starts at <paramref name="speedFraction"/> x the median impact speed.</summary>
    public ServeLabState ApplyTo(ServeLabState state, double speedFraction = 1.0)
    {
        static double Fit(double? value, double current, double min, double max) =>
            value is { } v && double.IsFinite(v) ? Math.Clamp(v, min, max) : current;

        // Side and aim from where the measured serves landed (court y = -BounceFromCentreM, +y = server's left):
        // deuce serves land on the server's left, ad serves on the right.
        var landedY = Serves.Where(m => !m.IsNetFault && m.BounceFromCentreM.HasValue).Select(m => -m.BounceFromCentreM!.Value).ToList();
        var seedSide = state.Side;
        var aimFromCentre = state.AimFromCentreLineM;
        if (landedY.Count > 0)
        {
            seedSide = landedY.Count(y => y >= 0) * 2 >= landedY.Count ? ServeSide.Deuce : ServeSide.Ad;
            aimFromCentre = Math.Clamp(ServeSetSeeds.Median(landedY.Select(Math.Abs))!.Value, 0.0, ServeLab.Core.Calibration.CourtGeometry.HalfSinglesWidth);
        }
        var (spinRpm, tiltDeg) = TopspinRpm is { } top && double.IsFinite(top)
            ? SpinAxis(top, SidespinRpm is { } side && double.IsFinite(side) ? side : 0.0)
            : (state.SpinRpm, state.SpinTiltDeg);
        return state with
        {
            SpeedKmh = Fit(SpeedKmh * speedFraction, state.SpeedKmh, 40, 250),
            SpinRpm = Math.Clamp(spinRpm, -6000, 15000),
            SpinTiltDeg = Math.Clamp(tiltDeg, -90, 90),
            Side = seedSide,
            AimFromCentreLineM = aimFromCentre,
            ContactHeightM = Fit(ContactHeightM, state.ContactHeightM, PhysicsConstants.MinContactHeightM, PhysicsConstants.MaxLabContactHeightM),
            DepthInsideServiceLineM = Fit(DepthInsideServiceLineM, state.DepthInsideServiceLineM, 0, 6),
            AimScatterDeg = Fit(AimScatterDeg, state.AimScatterDeg, 0.25, 3)
        };
    }
}

public static class ServeSetSeeds
{
    /// <summary>Serves whose speed is more than this fraction from the median of the others are dropped.</summary>
    public const double MaxSpeedDeviation = 0.30;

    private const double ServiceBoxLengthM = PhysicsConstants.XServiceLine - PhysicsConstants.XNet;

    /// <summary>
    /// One seed for the whole upload, with no 1st/2nd split: a practice video gives no way to tell them apart
    /// (owner decision 12 Dec 2026). Uses near-end serves with a fitted speed, minus the ones in
    /// <paramref name="removed"/> (indices into result.Measurements, from serve review).
    /// </summary>
    public static IReadOnlyList<ServeSetSeed> FromResult(VideoAnalysisResult result, IReadOnlySet<int>? removed = null)
    {
        var usable = result.Measurements
            .Where((m, i) => removed?.Contains(i) != true && m.Serve.ServerEnd == CourtEnd.Near && IsMeasured(m))
            .ToList();
        var spinRough = result.Quality?.ShowSpinAsCategoryOnly == true;
        return Seed("Your serves", usable, spinRough) is { } seed ? [seed] : [];
    }

    public static ServeSetSeed? Seed(string label, IReadOnlyList<ServeMeasurement> serves, bool spinRough = false, bool dropOutliers = true)
    {
        if (serves.Count == 0)
            return null;

        // Drop serves more than 30% from the median speed of the others.
        var kept = !dropOutliers ? serves.ToList() : serves.Where((m, i) =>
        {
            var others = serves.Where((_, j) => j != i).Select(o => o.SpeedKmh!.Value).ToList();
            if (others.Count == 0) return true;
            var med = Median(others)!.Value;
            return Math.Abs(m.SpeedKmh!.Value - med) <= MaxSpeedDeviation * med;
        }).ToList();
        if (kept.Count == 0)
            kept = serves.ToList();

        var cleared = kept.Where(m => !m.IsNetFault && m.BounceFromNetM is > 0.05).ToList();
        var samples = kept.Select(ToSample).ToList();
        var stats = samples.Count >= 2 ? SessionAnalyzer.Compute(samples).AllServes : null;

        return new ServeSetSeed(
            Label: label,
            ServeCount: kept.Count,
            DroppedCount: serves.Count - kept.Count,
            SpeedKmh: Median(kept.Select(m => m.SpeedKmh!.Value))!.Value,
            // Median of the serves whose own fit measured spin (each serve already withholds spin it cannot pin
            // down). Low video quality marks it approximate (SpinRough) instead of hiding it (owner, 2026-12-17).
            TopspinRpm: Median(kept.Where(m => m.TopspinRpm.HasValue).Select(m => m.TopspinRpm!.Value)),
            // Heights the fit could not pin down (ServeMeasurement.ContactHeightUnreliable) stay out of the median.
            ContactHeightM: Median(kept.Where(m => m.ContactHeightM.HasValue && !m.ContactHeightUnreliable).Select(m => m.ContactHeightM!.Value)),
            DepthInsideServiceLineM: Median(cleared.Select(m => ServiceBoxLengthM - m.BounceFromNetM!.Value)),
            AimScatterDeg: stats is { TrueScatterDeg: > 0 } ? stats.TrueScatterDeg : null,
            ScatterUncertain: stats?.IsScatterUncertain ?? true,
            SpinRough: spinRough,
            Serves: kept,
            TravelAverageKmh: Median(cleared.Where(m => m.FlightAverageSpeedKmh.HasValue).Select(m => m.FlightAverageSpeedKmh!.Value)),
            BounceSpeedKmh: Median(cleared.Where(m => m.FlightEndSpeedKmh.HasValue).Select(m => m.FlightEndSpeedKmh!.Value)),
            InCount: kept.Count(m => !m.IsCloseCall && m.Result == ServeResult.In),
            FaultCount: kept.Count(m => !m.IsCloseCall && m.Result == ServeResult.Fault),
            CloseCount: kept.Count(m => m.IsCloseCall),
            SidespinRpm: Median(kept.Where(m => m.SidespinRpm.HasValue).Select(m => m.SidespinRpm!.Value)),
            UnreliableHeightCount: kept.Count(m => m.ContactHeightM.HasValue && m.ContactHeightUnreliable));
    }

    /// <summary>
    /// A serve counts when the fit gave a speed strictly between its bounds and a landing or net impact. A fit at
    /// either bound or with no landing ("unknown") did not find the serve's flight. A serve whose court camera disagrees
    /// with a better-calibrated serve of the session (CameraDisputed) does not count either.
    /// </summary>
    public static bool IsMeasured(ServeMeasurement m) =>
        !m.CameraDisputed &&
        m.NotMeasuredReason is null &&
        m.SpeedKmh is > 0 and var kmh && kmh > ServePhysicsFitter.MinLaunchSpeedKmh + 0.5 && kmh < ServePhysicsFitter.MaxLaunchSpeedKmh - 0.5 &&
        m.Result != ServeResult.Unknown &&
        !string.Equals(m.CallDetail, "unknown", StringComparison.OrdinalIgnoreCase);

    public static double? Median(IEnumerable<double> values)
    {
        var v = values.Where(double.IsFinite).Order().ToArray();
        if (v.Length == 0) return null;
        return v.Length % 2 == 1 ? v[v.Length / 2] : 0.5 * (v[v.Length / 2 - 1] + v[v.Length / 2]);
    }

    private static AnalyzedServeSample ToSample(ServeMeasurement m) => new(
        ServeNumber: m.Serve.ServeNumber switch
        {
            ServeNumber.First => DetectedServeNumber.First,
            ServeNumber.Second => DetectedServeNumber.Second,
            _ => DetectedServeNumber.Unknown
        },
        SpeedKmh: m.SpeedKmh ?? 0,
        SpeedSigmaKmh: m.SpeedErrorBarKmh ?? 0,
        LaunchAngleDeg: m.LaunchAngleDeg ?? 0,
        LaunchAngleSigmaDeg: m.LaunchAngleErrorBarDeg ?? 0,
        TopspinRpm: m.TopspinRpm ?? 0,
        SidespinRpm: m.SidespinRpm ?? 0,
        SpinSigmaRpm: m.SpinErrorBarRpm ?? 0,
        ContactHeightM: m.ContactHeightM ?? 0,
        BounceFromNetM: m.BounceFromNetM,
        BounceFromCentreM: m.BounceFromCentreM,
        IsIn: m.Result == ServeResult.In,
        IsNetFault: m.IsNetFault,
        CallDetail: m.CallDetail ?? string.Empty,
        ClearedNet: !m.IsNetFault && m.BounceFromNetM is > 0.05,
        SpinMeasured: m.TopspinRpm.HasValue);
}
