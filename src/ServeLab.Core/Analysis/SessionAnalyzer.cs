using ServeLab.Core.Calibration;
using ServeLab.Core.Detection;
using ServeLab.Core.Physics;

namespace ServeLab.Core.Analysis;

public sealed record AnalyzedServeSample(
    DetectedServeNumber ServeNumber,
    double SpeedKmh,
    double SpeedSigmaKmh,
    double LaunchAngleDeg,
    double LaunchAngleSigmaDeg,
    double TopspinRpm,
    double SidespinRpm,
    double SpinSigmaRpm,
    double ContactHeightM,
    double? BounceFromNetM,
    double? BounceFromCentreM,
    bool IsIn,
    bool IsNetFault,
    string CallDetail,
    bool ClearedNet,
    bool SpinMeasured = true);

public sealed record ServeTypeSummary(
    string Label,
    int Count,
    int InCount,
    int NetFaultCount,
    int LongFaultCount,
    int WideFaultCount,
    double InRate,
    double MeanSpeedKmh,
    double SdSpeedKmh,
    double MeanTopspinRpm,
    double SdTopspinRpm,
    double MaxObservedTopspinRpm,
    double MeanLaunchAngleDeg,
    double ObservedScatterDeg,
    double MeanMeasurementScatterDeg,
    double TrueScatterDeg,
    double TrueScatterCiLowDeg,
    double TrueScatterCiHighDeg,
    bool IsScatterUncertain,
    double MeanContactHeightM,
    double MeanTargetDepthInsideServiceLineM,
    double MedianSpinSigmaRpm)
{
    /// <summary>
    /// Converts measured session summary directly into Serve Lab pre-filled starting values
    /// (HANDOFF.md section 4 table).
    /// </summary>
    public ServeLabState ToServeLabState() => ServeLabState.Default with
    {
        SpeedKmh = Math.Clamp(MeanSpeedKmh, 40.0, 230.0),
        SpinRpm = Math.Clamp(MeanTopspinRpm, 0.0, 4500.0),
        ContactHeightM = Math.Clamp(MeanContactHeightM, PhysicsConstants.MinContactHeightM, 3.20),
        DepthInsideServiceLineM = Math.Clamp(MeanTargetDepthInsideServiceLineM, 0.15, 5.0),
        AimScatterDeg = Math.Clamp(TrueScatterDeg, 0.3, 4.0)
    };
}

public sealed record ServeMixRecommendation(
    double FirstServeSpeedKmh,
    double FirstServeTopspinRpm,
    double FirstServeExpectedInRate,
    double SecondServeSpeedKmh,
    double SecondServeTopspinRpm,
    double SecondServeExpectedInRate,
    double UsedTrueScatterDeg,
    double ObservedMaxTopspinRpm,
    string SummaryText);

public sealed record SessionStats(
    ServeTypeSummary AllServes,
    IReadOnlyList<ServeTypeSummary> ByServeType,
    ServeMixRecommendation? Recommendation,
    int TotalServes,
    double? SessionAvOffsetSeconds,
    double? SessionReadoutSeconds);

/// <summary>
/// Pure C# session statistics, true launch-angle scatter deconvolution (sigma_true^2 = sigma_obs^2 - mean(sigma_meas^2)),
/// serve-type grouping/clustering, and FaultModel mix recommendation (HANDOFF.md section 3 step 11).
/// </summary>
public static class SessionAnalyzer
{
    private const double ServiceBoxLengthM = CourtGeometry.XFarServiceLine - CourtGeometry.XNet; // 6.40 m

    public static SessionStats Compute(
        IReadOnlyList<AnalyzedServeSample> serves,
        double? sessionAvOffsetSeconds = null,
        double? sessionReadoutSeconds = null)
    {
        var all = Summarize("All serves", serves);
        if (serves.Count == 0)
            return new SessionStats(all, [all], null, 0, sessionAvOffsetSeconds, sessionReadoutSeconds);

        var groups = new List<ServeTypeSummary>();
        var firstLabeled = serves.Where(s => s.ServeNumber == DetectedServeNumber.First).ToList();
        var secondLabeled = serves.Where(s => s.ServeNumber == DetectedServeNumber.Second).ToList();

        if (firstLabeled.Count >= 2 && secondLabeled.Count >= 2)
        {
            groups.Add(Summarize("1st serve", firstLabeled));
            groups.Add(Summarize("2nd serve", secondLabeled));
        }
        else if (serves.Count >= 6)
        {
            // No explicit 1st/2nd labels (e.g. practice basket): cluster by speed & topspin if bimodal.
            var (fast, spin) = TryClusterBySpeedAndSpin(serves);
            if (fast.Count >= 2 && spin.Count >= 2)
            {
                groups.Add(Summarize("Fast / 1st-style", fast));
                groups.Add(Summarize("Spin / 2nd-style", spin));
            }
            else
            {
                groups.Add(all);
            }
        }
        else
        {
            groups.Add(all);
        }

        var rec = BuildRecommendation(serves, all, groups);
        return new SessionStats(all, groups, rec, serves.Count, sessionAvOffsetSeconds, sessionReadoutSeconds);
    }

    public static ServeTypeSummary Summarize(string label, IReadOnlyList<AnalyzedServeSample> list)
    {
        if (list.Count == 0)
        {
            return new ServeTypeSummary(
                label, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, true, 2.35, 1.0, 0);
        }

        var n = list.Count;
        var inCount = list.Count(s => s.IsIn);
        var netCount = list.Count(s => s.IsNetFault || string.Equals(s.CallDetail, "net", StringComparison.OrdinalIgnoreCase));
        var longCount = list.Count(s => !s.IsIn && string.Equals(s.CallDetail, "long", StringComparison.OrdinalIgnoreCase));
        var wideCount = list.Count(s => !s.IsIn && string.Equals(s.CallDetail, "wide", StringComparison.OrdinalIgnoreCase));

        var speeds = list.Select(s => s.SpeedKmh).ToArray();
        // Spin statistics only from serves whose spin the video pinned down; none: no spin information (sigma 2000 rpm).
        var spinList = list.Where(s => s.SpinMeasured).ToList();
        var topspins = spinList.Count > 0 ? spinList.Select(s => s.TopspinRpm).ToArray() : [0.0];
        var angles = list.Select(s => s.LaunchAngleDeg).ToArray();
        var heights = list.Select(s => s.ContactHeightM).ToArray();
        var spinSigmas = spinList.Count > 0 ? spinList.Select(s => s.SpinSigmaRpm).OrderBy(v => v).ToArray() : [2000.0];

        var meanSpeed = Mean(speeds);
        var sdSpeed = SampleSd(speeds, meanSpeed);
        var meanTopspin = Mean(topspins);
        var sdTopspin = SampleSd(topspins, meanTopspin);
        var maxTopspin = topspins.Max();
        var meanAngle = Mean(angles);
        var obsScatter = SampleSd(angles, meanAngle);

        // True launch-angle scatter: sigma_true^2 = sigma_observed^2 - mean(sigma_measurement^2).
        var meanMeasVar = list.Average(s => s.LaunchAngleSigmaDeg * s.LaunchAngleSigmaDeg);
        var meanMeasSd = Math.Sqrt(meanMeasVar);
        var trueVar = Math.Max(0.10 * 0.10, obsScatter * obsScatter - meanMeasVar);
        var trueScatter = Math.Sqrt(trueVar);

        // 95% approximate CI on true scatter via SE(sigma_obs) ~= sigma_obs / sqrt(2*(n-1)).
        double ciLo, ciHi;
        if (n >= 3)
        {
            var seObs = obsScatter / Math.Sqrt(2.0 * (n - 1));
            var obsLo = Math.Max(0.0, obsScatter - 1.96 * seObs);
            var obsHi = obsScatter + 1.96 * seObs;
            ciLo = Math.Sqrt(Math.Max(0.05 * 0.05, obsLo * obsLo - meanMeasVar));
            ciHi = Math.Sqrt(Math.Max(trueVar, obsHi * obsHi - meanMeasVar));
        }
        else
        {
            ciLo = Math.Max(0.1, trueScatter * 0.5);
            ciHi = Math.Min(5.0, trueScatter * 2.0);
        }

        // Target landing depth inside service line: mean over serves that cleared the net (HANDOFF.md section 4).
        var clearedDepths = list
            .Where(s => s.ClearedNet && s.BounceFromNetM.HasValue)
            .Select(s => Math.Clamp(ServiceBoxLengthM - s.BounceFromNetM!.Value, -3.0, ServiceBoxLengthM))
            .ToArray();
        var meanDepth = clearedDepths.Length > 0 ? Math.Clamp(Mean(clearedDepths), 0.15, 5.0) : 1.0;

        return new ServeTypeSummary(
            Label: label,
            Count: n,
            InCount: inCount,
            NetFaultCount: netCount,
            LongFaultCount: longCount,
            WideFaultCount: wideCount,
            InRate: (double)inCount / n,
            MeanSpeedKmh: meanSpeed,
            SdSpeedKmh: sdSpeed,
            MeanTopspinRpm: meanTopspin,
            SdTopspinRpm: sdTopspin,
            MaxObservedTopspinRpm: Math.Max(0.0, maxTopspin),
            MeanLaunchAngleDeg: meanAngle,
            ObservedScatterDeg: obsScatter,
            MeanMeasurementScatterDeg: meanMeasSd,
            TrueScatterDeg: trueScatter,
            TrueScatterCiLowDeg: ciLo,
            TrueScatterCiHighDeg: ciHi,
            IsScatterUncertain: n < 25,
            MeanContactHeightM: Mean(heights),
            MeanTargetDepthInsideServiceLineM: meanDepth,
            MedianSpinSigmaRpm: spinSigmas[spinSigmas.Length / 2]);
    }

    private static (List<AnalyzedServeSample> Fast, List<AnalyzedServeSample> Spin) TryClusterBySpeedAndSpin(
        IReadOnlyList<AnalyzedServeSample> serves)
    {
        var speeds = serves.Select(s => s.SpeedKmh).OrderBy(v => v).ToArray();
        var mean = Mean(speeds);
        var sd = SampleSd(speeds, mean);
        if (sd < 10.0)
            return ([], []);

        // 1D 2-means clustering on speed (with spin tie-breaker).
        var cLow = speeds[speeds.Length / 4];
        var cHigh = speeds[(3 * speeds.Length) / 4];
        for (var iter = 0; iter < 10; iter++)
        {
            double sLo = 0, sHi = 0;
            int nLo = 0, nHi = 0;
            foreach (var v in speeds)
            {
                if (Math.Abs(v - cLow) <= Math.Abs(v - cHigh)) { sLo += v; nLo++; }
                else { sHi += v; nHi++; }
            }
            if (nLo == 0 || nHi == 0) break;
            cLow = sLo / nLo;
            cHigh = sHi / nHi;
        }

        if (cHigh - cLow < 16.0)
            return ([], []);

        var cut = 0.5 * (cLow + cHigh);
        var fast = serves.Where(s => s.SpeedKmh >= cut).ToList();
        var spin = serves.Where(s => s.SpeedKmh < cut).ToList();
        return (fast, spin);
    }

    private static ServeMixRecommendation BuildRecommendation(
        IReadOnlyList<AnalyzedServeSample> serves,
        ServeTypeSummary all,
        IReadOnlyList<ServeTypeSummary> groups)
    {
        // Use within-serve-type true scatter when multiple serve types exist so deliberate aim difference
        // between flat 1st serves and high kick 2nd serves isn't mistaken for aim scatter!
        double rawSigma;
        if (groups.Count >= 2 && groups.All(g => g.Count >= 2))
        {
            var dofSum = groups.Sum(g => g.Count - 1);
            var pooledTrueVar = groups.Sum(g => (g.Count - 1) * g.TrueScatterDeg * g.TrueScatterDeg) / Math.Max(1, dofSum);
            rawSigma = Math.Sqrt(pooledTrueVar);
        }
        else
        {
            rawSigma = all.TrueScatterDeg;
        }

        var sigma = Math.Clamp(rawSigma, 0.4, 3.0);
        var h = Math.Clamp(all.MeanContactHeightM, PhysicsConstants.MinContactHeightM, 3.10);
        // Respect player's observed maximum topspin (90th percentile capped cleanly so 1 outlier doesn't invent impossible spin).
        // Measured spins when there are any; otherwise the fitted values as before (prior-led, but the search needs a range).
        var spinServes = serves.Where(s => s.SpinMeasured).ToList();
        var sortedSpin = (spinServes.Count > 0 ? spinServes : serves).Select(s => Math.Max(0.0, s.TopspinRpm)).OrderBy(v => v).ToArray();
        var maxSpin = Math.Clamp(sortedSpin[(int)Math.Min(sortedSpin.Length - 1, sortedSpin.Length * 0.90)], 300.0, 3800.0);
        var sortedSpeed = serves.Select(s => s.SpeedKmh).OrderBy(v => v).ToArray();
        var maxSpeed = Math.Clamp(sortedSpeed[(int)Math.Min(sortedSpeed.Length - 1, sortedSpeed.Length * 0.90)] * 1.03, 70.0, 215.0);

        // Evaluate (speed, spin) grid on the shared ServePhysics + FaultModel engine.
        double best1Speed = 0.0, best1Spin = 0.0, best1In = 0.0;
        double best2Speed = 0.0, best2Spin = 0.0, best2In = 0.0;
        double fallbackSpeed = 65.0, fallbackSpin = maxSpin, fallbackIn = 0.0;

        for (var spd = 65.0; spd <= maxSpeed + 1e-6; spd += 8.0)
        {
            for (var frac = 0.0; frac <= 1.001; frac += 0.25)
            {
                var rpm = Math.Round((maxSpin * frac) / 50.0) * 50.0;
                var win = ServePhysics.ServeWindow(h, spd / 3.6, rpm, behindM: 0.0, iterations: 18, dt: 4e-3, tMax: 6.0);
                var pIn = FaultModel.BestAimInRate(win, sigma);

                if (pIn > fallbackIn)
                {
                    fallbackIn = pIn;
                    fallbackSpeed = spd;
                    fallbackSpin = rpm;
                }

                // 1st serve: fastest mix maintaining >= 62% expected in-rate.
                if (pIn >= 0.62 && (spd > best1Speed || (Math.Abs(spd - best1Speed) < 1e-6 && pIn > best1In)))
                {
                    best1Speed = spd;
                    best1Spin = rpm;
                    best1In = pIn;
                }

                // 2nd serve: fastest mix maintaining >= 86% expected in-rate.
                if (pIn >= 0.86 && (spd > best2Speed || (Math.Abs(spd - best2Speed) < 1e-6 && pIn > best2In)))
                {
                    best2Speed = spd;
                    best2Spin = rpm;
                    best2In = pIn;
                }
            }
        }

        if (best1In <= 0.0) { best1Speed = fallbackSpeed; best1Spin = fallbackSpin; best1In = fallbackIn; }
        if (best2In <= 0.0) { best2Speed = fallbackSpeed; best2Spin = fallbackSpin; best2In = fallbackIn; }

        var summary =
            $"With true scatter ±{sigma:F2}° and max topspin {maxSpin:F0} rpm: " +
            $"1st serve ~{best1Speed:F0} km/h @ {best1Spin:F0} rpm ({best1In:P0} in), " +
            $"2nd serve ~{best2Speed:F0} km/h @ {best2Spin:F0} rpm ({best2In:P0} in).";

        return new ServeMixRecommendation(
            FirstServeSpeedKmh: best1Speed,
            FirstServeTopspinRpm: best1Spin,
            FirstServeExpectedInRate: best1In,
            SecondServeSpeedKmh: best2Speed,
            SecondServeTopspinRpm: best2Spin,
            SecondServeExpectedInRate: best2In,
            UsedTrueScatterDeg: sigma,
            ObservedMaxTopspinRpm: maxSpin,
            SummaryText: summary);
    }

    private static double Mean(double[] arr) => arr.Length == 0 ? 0.0 : arr.Average();

    private static double SampleSd(double[] arr, double mean)
    {
        if (arr.Length < 2) return 0.0;
        var sumSq = 0.0;
        for (var i = 0; i < arr.Length; i++)
        {
            var d = arr[i] - mean;
            sumSq += d * d;
        }
        return Math.Sqrt(sumSq / (arr.Length - 1));
    }
}
