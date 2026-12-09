using ServeLab.Core.Physics;

namespace ServeLab.Core.Tests;

public sealed class LaunchWindowRegressionTests
{
    [Theory]
    [InlineData(120, 0, 0, -3.24, -1.36, UpperFaultKind.Long)]
    [InlineData(120, 0, 3, -0.82, 0.93, UpperFaultKind.Long)]
    [InlineData(90, 0, 0, -0.52, 3.26, UpperFaultKind.Long)]
    [InlineData(90, 0, 3, 2.76, 6.65, UpperFaultKind.Long)]
    [InlineData(100, 1800, 0, 0.66, 5.37, UpperFaultKind.Long)]
    [InlineData(65, 1800, 0, 9.01, 22.40, UpperFaultKind.Long)]
    [InlineData(64, 3450, 0, 10.91, 27.38, UpperFaultKind.Long)]
    [InlineData(45, 0, 0, 21.00, 59.47, UpperFaultKind.Net)]
    public void ServeWindow_MatchesRegressionTableWithin005Deg(
        double speedKmh,
        double spinRpm,
        double behindM,
        double expectedLo,
        double expectedHi,
        UpperFaultKind expectedKind)
    {
        const double toleranceDeg = 0.05;

        var w = ServePhysics.ServeWindow(
            contactHeightM: 2.35,
            speedMs: speedKmh / 3.6,
            rpm: spinRpm,
            behindM: behindM,
            dt: 2e-3,
            tMax: 8.0);

        Assert.Equal(expectedKind, w.UpperFaultKind);
        Assert.InRange(w.LowDeg, expectedLo - toleranceDeg, expectedLo + toleranceDeg);
        Assert.InRange(w.HighDeg, expectedHi - toleranceDeg, expectedHi + toleranceDeg);

        if (expectedKind == UpperFaultKind.Net)
        {
            Assert.InRange(w.MaxCarryXM, 14.80, 15.00);
            Assert.True(w.MaxCarryXM < PhysicsConstants.XServiceLine);
        }
    }

    [Fact]
    public void SlowServe45Kmh_AimForAndFaultSplit_MatchExpectedValues()
    {
        const double contactH = 2.35;
        const double speedMs = 45.0 / 3.6;
        const double targetX = PhysicsConstants.XServiceLine - 4.5;

        var w = ServePhysics.ServeWindow(contactH, speedMs, rpm: 0.0, behindM: 0.0, dt: 2e-3, tMax: 8.0);
        var mr = new MaxRangeResult(w.MaxRangeAngleDeg, w.MaxCarryXM);
        var aim = ServePhysics.AimForTargetX(contactH, speedMs, targetX, rpm: 0.0, behindM: 0.0, dt: 2e-3, tMax: 8.0, precomputedMaxRange: mr);
        var odds = FaultModel.Compute(w, aim, sigmaDeg: 1.8);

        Assert.Equal(UpperFaultKind.Net, w.UpperFaultKind);
        Assert.InRange(aim, 25.1, 25.3); // ~25.2 deg
        Assert.Equal(0.0, odds.PLong, precision: 6);
        Assert.InRange(odds.PNet, 0.005, 0.02); // ~1% net
        Assert.InRange(odds.PIn, 0.98, 0.995);  // ~99% in
    }

    [Fact]
    public void SlowServe45Kmh_SafestAimClampsToMaxRangeAndUsesAsymmetricPhi()
    {
        var w = ServePhysics.ServeWindow(2.35, 45.0 / 3.6, rpm: 0.0, behindM: 0.0, dt: 2e-3, tMax: 8.0);

        Assert.True(w.MidDeg > w.MaxRangeAngleDeg, $"Expected midpoint {w.MidDeg:F2} > thMax {w.MaxRangeAngleDeg:F2} for 45 km/h lob.");
        Assert.Equal(w.MaxRangeAngleDeg, w.SafestAimDeg);

        const double sigma = 8.0; // wide enough to distinguish clamped vs symmetric formula
        var expected = FaultModel.NormalCdf((w.HighDeg - w.SafestAimDeg) / sigma) -
                       FaultModel.NormalCdf((w.LowDeg - w.SafestAimDeg) / sigma);
        var symmetric = 2.0 * FaultModel.NormalCdf(0.5 * w.WidthDeg / sigma) - 1.0;

        Assert.Equal(expected, FaultModel.BestAimInRate(w, sigma), precision: 10);
        Assert.True(Math.Abs(expected - symmetric) > 1e-4);
    }

    [Fact]
    public void SlowServe45Kmh_ServeLabSolver_ProducesValidTrajectoryAndZeroLongOdds()
    {
        var state = ServeLabState.Default with
        {
            ContactHeightM = 2.35,
            SpeedKmh = 45.0,
            SpinRpm = 0.0,
            BehindBaselineM = 0.0,
            DepthInsideServiceLineM = 4.5,
            AimScatterDeg = 1.8
        };

        var sol = ServeLabSolver.Solve(state);

        Assert.Equal(UpperFaultKind.Net, sol.Window.UpperFaultKind);
        Assert.False(sol.HitsNet);
        Assert.True(sol.CanReachTarget);
        Assert.InRange(sol.AimDeg, 25.1, 25.3);
        Assert.Equal(0.0, sol.Odds.PLong, precision: 6);
        Assert.InRange(sol.Odds.PIn, 0.98, 0.995);
    }
}
