namespace ServeLab.Core.Physics;

public enum ZoneClass
{
    In,
    Net,
    Long
}

/// <summary>One sampled serve: launch angle, class and its display path (trimmed for faults).</summary>
public sealed record ZoneSample(double AngleDeg, ZoneClass Class, IReadOnlyList<Vec3> Path, SimulationResult Sim);

/// <summary>
/// A launch-window edge between two classes. <see cref="LowerPath"/> belongs to the class below the edge,
/// <see cref="UpperPath"/> to the class above.
/// </summary>
public sealed record ZoneEdge(double AngleDeg, ZoneClass Lower, ZoneClass Upper, IReadOnlyList<Vec3> LowerPath, IReadOnlyList<Vec3> UpperPath);

public readonly record struct Spread(double P10, double P50, double P90);

/// <summary>
/// Aim-scatter zone: N launch angles at normal quantiles around the aim, flown through the bounce to the receiver,
/// plus the two window edges, and 10/50/90% statistics over the serves that go in.
/// </summary>
public sealed record ServeScatterZone(
    IReadOnlyList<ZoneSample> Samples,
    IReadOnlyList<ZoneEdge> Edges,
    int InCount,
    Spread? LandingDepthInsideM,
    Spread? PeakZ,
    Spread? PeakX,
    Spread? ReceiverZ,
    Spread? ReceiverT,
    int DoubleBounceCount,
    double MaxInPathZ)
{
    /// <summary>Samples and edges in angle order; a sample connects with the same path on both sides.</summary>
    public IReadOnlyList<(double AngleDeg, ZoneClass LowerClass, IReadOnlyList<Vec3> LowerPath, ZoneClass UpperClass, IReadOnlyList<Vec3> UpperPath)> Chain()
    {
        var nodes = new List<(double, ZoneClass, IReadOnlyList<Vec3>, ZoneClass, IReadOnlyList<Vec3>)>(Samples.Count + Edges.Count);
        nodes.AddRange(Samples.Select(s => (s.AngleDeg, s.Class, s.Path, s.Class, s.Path)));
        nodes.AddRange(Edges.Select(e => (e.AngleDeg, e.Lower, e.LowerPath, e.Upper, e.UpperPath)));
        nodes.Sort((a, b) => a.Item1.CompareTo(b.Item1));
        return nodes;
    }
}

public static class ServeLabScatter
{
    public const int SampleCount = 31;
    private const double Dt = 2e-3;
    private const int Stride = 3;

    /// <summary>Normal quantiles Phi^-1((k + 0.5) / N), k = 0..N-1.</summary>
    public static readonly IReadOnlyList<double> ZValues = BuildZValues(SampleCount);

    public static ServeScatterZone Compute(ServeLabState state, ServeWindowResult window, double aimDeg)
    {
        var surface = CourtSurface.FromKey(state.SurfaceKey);
        var speedMs = state.SpeedKmh / 3.6;
        var pos0 = new Vec3(-state.BehindBaselineM, 0.0, state.ContactHeightM);
        var omega = ServePhysics.SpinVector(state.SpinRpm, state.SpinTiltDeg);
        var opts = new SimulationOptions(
            Dt: Dt,
            TMax: 8.0,
            XReceiver: PhysicsConstants.XFarBaseline + state.ReceiverBehindBaselineM,
            DoBounce: true,
            RecordPath: true,
            BounceE: surface.RestitutionE,
            BounceMu: surface.FrictionMu,
            EnableGravity: state.EnableGravity,
            EnableDrag: state.EnableDrag,
            EnableMagnus: state.EnableMagnus,
            StopAtReceiver: true);

        SimulationResult Fly(double angleDeg) => ServePhysics.Simulate(pos0, ServePhysics.LaunchVelocity(speedMs, angleDeg), omega, opts);

        var samples = new List<ZoneSample>(SampleCount);
        foreach (var z in ZValues)
        {
            var angle = aimDeg + state.AimScatterDeg * z;
            var sim = Fly(angle);
            var cls = Classify(sim);
            samples.Add(new ZoneSample(angle, cls, Trim(Thin(sim.Path), sim, cls), sim));
        }

        var edges = new List<ZoneEdge>(2);
        if (window.IsFeasible)
        {
            var spanLo = samples[0].AngleDeg;
            var spanHi = samples[^1].AngleDeg;
            if (window.LowDeg >= spanLo && window.LowDeg <= spanHi)
            {
                var sim = Fly(window.LowDeg);
                var path = Thin(sim.Path);
                edges.Add(new ZoneEdge(window.LowDeg, ZoneClass.Net, ZoneClass.In, Trim(path, sim, ZoneClass.Net), path));
            }
            if (window.HighDeg >= spanLo && window.HighDeg <= spanHi)
            {
                var sim = Fly(window.HighDeg);
                var path = Thin(sim.Path);
                var upper = window.UpperFaultKind == UpperFaultKind.Net ? ZoneClass.Net : ZoneClass.Long;
                edges.Add(new ZoneEdge(window.HighDeg, ZoneClass.In, upper, path, Trim(path, sim, upper)));
            }
        }

        var ins = samples.Where(s => s.Class == ZoneClass.In).ToList();
        var receiving = ins.Where(s => s.Sim.ZReceiver.HasValue).ToList();
        return new ServeScatterZone(
            Samples: samples,
            Edges: edges,
            InCount: ins.Count,
            LandingDepthInsideM: Percentiles(ins.Select(s => PhysicsConstants.XServiceLine - s.Sim.XLand!.Value)),
            PeakZ: Percentiles(ins.Where(s => s.Sim.BouncePeakZ.HasValue).Select(s => s.Sim.BouncePeakZ!.Value)),
            PeakX: Percentiles(ins.Where(s => s.Sim.BouncePeakX.HasValue).Select(s => s.Sim.BouncePeakX!.Value)),
            ReceiverZ: Percentiles(receiving.Select(s => s.Sim.ZReceiver!.Value)),
            ReceiverT: Percentiles(receiving.Select(s => s.Sim.TReceiver!.Value)),
            DoubleBounceCount: ins.Count - receiving.Count,
            MaxInPathZ: ins.Count == 0 ? 0.0 : ins.Max(s => s.Path.Count == 0 ? 0.0 : s.Path.Max(p => p.Z)));
    }

    public static ZoneClass Classify(SimulationResult sim)
    {
        var zNeed = PhysicsConstants.NetHeightCentre + PhysicsConstants.Radius;
        if (!(sim.ZNet is { } zNet && zNet >= zNeed))
            return ZoneClass.Net;
        return sim.XLand is { } x && x <= PhysicsConstants.XServiceLine ? ZoneClass.In : ZoneClass.Long;
    }

    /// <summary>Every 3rd point, plus the last point, the bounce point (z &lt;= R) and local minima of z.</summary>
    public static IReadOnlyList<Vec3> Thin(IReadOnlyList<Vec3>? path)
    {
        if (path is null || path.Count == 0)
            return [];
        var keep = new List<Vec3>(path.Count / Stride + 8);
        for (var i = 0; i < path.Count; i++)
        {
            var z = path[i].Z;
            var isGround = z <= PhysicsConstants.Radius + 1e-4;
            var isMin = i > 0 && i < path.Count - 1 && z < path[i - 1].Z && z <= path[i + 1].Z;
            if (i % Stride == 0 || i == path.Count - 1 || isGround || isMin)
                keep.Add(path[i]);
        }
        return keep;
    }

    /// <summary>Net serves end at the net plane at the height they meet it; long serves end at the landing.</summary>
    public static IReadOnlyList<Vec3> Trim(IReadOnlyList<Vec3> path, SimulationResult sim, ZoneClass cls)
    {
        switch (cls)
        {
            case ZoneClass.Net when sim.ZNet is { } zNet:
            {
                var outList = path.TakeWhile(p => p.X < PhysicsConstants.XNet).ToList();
                var y = outList.Count > 0 ? outList[^1].Y : 0.0;
                outList.Add(new Vec3(PhysicsConstants.XNet, y, Math.Max(zNet, PhysicsConstants.Radius)));
                return outList;
            }
            case ZoneClass.Net:
            case ZoneClass.Long:
            {
                if (sim.XLand is not { } xLand)
                    return path;
                var outList = path.TakeWhile(p => p.X < xLand).ToList();
                outList.Add(new Vec3(xLand, sim.YLand ?? 0.0, PhysicsConstants.Radius));
                return outList;
            }
            default:
                return path;
        }
    }

    /// <summary>10th, 50th and 90th percentiles with linear interpolation between order statistics.</summary>
    public static Spread? Percentiles(IEnumerable<double> values)
    {
        var v = values.Where(double.IsFinite).Order().ToArray();
        if (v.Length == 0)
            return null;
        double Q(double q)
        {
            var pos = q * (v.Length - 1);
            var lo = (int)Math.Floor(pos);
            var hi = Math.Min(lo + 1, v.Length - 1);
            return v[lo] + (pos - lo) * (v[hi] - v[lo]);
        }
        return new Spread(Q(0.1), Q(0.5), Q(0.9));
    }

    private static double[] BuildZValues(int n)
    {
        var z = new double[n];
        for (var k = 0; k < n; k++)
            z[k] = InverseNormal((k + 0.5) / n);
        return z;
    }

    /// <summary>Phi^-1(p) by bisection on <see cref="FaultModel.NormalCdf"/>.</summary>
    public static double InverseNormal(double p)
    {
        double a = -8.0, b = 8.0;
        for (var i = 0; i < 80; i++)
        {
            var m = 0.5 * (a + b);
            if (FaultModel.NormalCdf(m) < p) a = m;
            else b = m;
        }
        return 0.5 * (a + b);
    }
}
