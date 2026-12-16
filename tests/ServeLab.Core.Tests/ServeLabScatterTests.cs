using ServeLab.Core.Physics;

namespace ServeLab.Core.Tests;

public sealed class ServeLabScatterTests
{
    [Fact]
    public void DefaultServe_ZoneStatisticsMatchTheReference()
    {
        var sol = ServeLabSolver.Solve(ServeLabState.Default);
        var zone = sol.Zone!;

        Assert.Equal(0.80, Math.Round(sol.Odds.PIn, 2));
        Assert.Equal(0.01, Math.Round(sol.Odds.PNet, 2));
        Assert.Equal(0.19, Math.Round(sol.Odds.PLong, 2));
        Assert.Equal(ServeLabScatter.SampleCount, zone.Samples.Count);
        Assert.Equal((1.05, 1.12), (Math.Round(zone.PeakZ!.Value.P10, 2), Math.Round(zone.PeakZ.Value.P90, 2)));
        Assert.Equal((0.6, 2.7), (Math.Round(PhysicsConstants.XFarBaseline - zone.PeakX!.Value.P90, 1), Math.Round(PhysicsConstants.XFarBaseline - zone.PeakX.Value.P10, 1)));
        Assert.Equal((0.38, 0.93), (Math.Round(zone.ReceiverZ!.Value.P10, 2), Math.Round(zone.ReceiverZ.Value.P90, 2)));
        Assert.Equal((1.41, 1.45), (Math.Round(zone.ReceiverT!.Value.P10, 2), Math.Round(zone.ReceiverT.Value.P90, 2)));
        Assert.Equal(0.04, Math.Round((double)zone.DoubleBounceCount / zone.InCount, 2));
        Assert.Equal((0.36, 2.49), (Math.Round(zone.LandingDepthInsideM!.Value.P10, 2), Math.Round(zone.LandingDepthInsideM.Value.P90, 2)));
    }

    [Theory]
    [InlineData(120.0, 0.0, 1.0, 0.40, 0.28, 0.33)]
    [InlineData(45.0, 0.0, 4.5, 0.99, 0.01, 0.00)]
    public void AcceptanceServes_InNetLongSplit(double kmh, double rpm, double depth, double pIn, double pNet, double pLong)
    {
        var sol = ServeLabSolver.Solve(ServeLabState.Default with { SpeedKmh = kmh, SpinRpm = rpm, DepthInsideServiceLineM = depth, AimScatterDeg = 1.8 });

        Assert.Equal(pIn, Math.Round(sol.Odds.PIn, 2));
        Assert.Equal(pNet, Math.Round(sol.Odds.PNet, 2));
        Assert.Equal(pLong, Math.Round(sol.Odds.PLong, 2));
        Assert.NotNull(sol.Zone);
    }

    [Theory]
    [InlineData(-6000.0)]
    [InlineData(-3000.0)]
    public void Backspin_DownToMinus6000_Solves(double rpm)
    {
        var sol = ServeLabSolver.Solve(ServeLabState.Default with { SpeedKmh = 120.0, SpinRpm = rpm });

        Assert.True(double.IsFinite(sol.Odds.PIn));
        Assert.NotNull(sol.Zone);
    }

    [Fact]
    public void Zone_SamplesAreClassifiedTrimmedAndEdgesSplitClassChanges()
    {
        var state = ServeLabState.Default with { SpeedKmh = 120, SpinRpm = 0, AimScatterDeg = 1.8 };
        var sol = ServeLabSolver.Solve(state);
        var zone = sol.Zone!;

        // Quantile angles are symmetric around the aim.
        Assert.Equal(sol.AimDeg, zone.Samples[15].AngleDeg, 9);
        Assert.Equal(zone.Samples[15].AngleDeg - zone.Samples[0].AngleDeg, zone.Samples[30].AngleDeg - zone.Samples[15].AngleDeg, 9);

        foreach (var s in zone.Samples)
        {
            var end = s.Path[^1];
            switch (s.Class)
            {
                case ZoneClass.Net:
                    Assert.True(end.X <= PhysicsConstants.XNet + 1e-9);
                    break;
                case ZoneClass.Long:
                    Assert.True(end.X > PhysicsConstants.XServiceLine && end.Z <= PhysicsConstants.Radius + 1e-6);
                    break;
                default:
                    Assert.Contains(s.Path, p => p.Z <= PhysicsConstants.Radius + 1e-4);
                    break;
            }
        }

        Assert.Equal(2, zone.Edges.Count);
        var chain = zone.Chain();
        for (var i = 0; i + 1 < chain.Count; i++)
            Assert.Equal(chain[i].UpperClass, chain[i + 1].LowerClass);
    }

    [Fact]
    public void ZoneOff_SkipsTheScatterSimulation()
    {
        Assert.Null(ServeLabSolver.Solve(ServeLabState.Default with { ShowScatterZone = false }).Zone);
    }

    [Fact]
    public void InverseNormal_MatchesKnownQuantiles()
    {
        Assert.Equal(0.0, ServeLabScatter.InverseNormal(0.5), 6);
        Assert.Equal(1.2815516, ServeLabScatter.InverseNormal(0.9), 5);
        Assert.Equal(-1.2815516, ServeLabScatter.InverseNormal(0.1), 5);
        Assert.Equal(31, ServeLabScatter.ZValues.Count);
    }
}
