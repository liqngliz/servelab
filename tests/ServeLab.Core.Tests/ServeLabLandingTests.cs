using ServeLab.Core.Physics;

namespace ServeLab.Core.Tests;

public sealed class ServeLabLandingTests
{
    private static readonly ServeLabState Base = ServeLabState.Default with { SpeedKmh = 150, SpinRpm = 2000, AimScatterDeg = 1.0, DepthInsideServiceLineM = 1.0 };

    [Theory]
    [InlineData(ServeSide.Deuce, ServeTarget.T)]
    [InlineData(ServeSide.Deuce, ServeTarget.Wide)]
    [InlineData(ServeSide.Ad, ServeTarget.Body)]
    [InlineData(ServeSide.Ad, ServeTarget.Wide)]
    public void CrossCourtAim_LandsOnTheTargetInTheDiagonalBox(ServeSide side, ServeTarget target)
    {
        var state = Base with { Side = side, AimFromCentreLineM = ServeLabLanding.AimFromCentreLine(target) };
        var sol = ServeLabSolver.Solve(state);
        var t = ServeLabLanding.TargetPoint(state);
        Assert.True(sol.CanReachTarget, $"landed ({sol.Main.XLand},{sol.Main.YLand}) target ({t.X},{t.Y})");
        Assert.Equal(side == ServeSide.Ad ? -1 : 1, Math.Sign(t.Y));
        var l = sol.Landing!;
        Assert.Equal(1.0, l.PIn + l.PNet + l.PLong + l.PWide, 3);
        Assert.Equal(l.PIn, sol.Odds.PIn, 6);
        Assert.InRange(l.Mean.X, t.X - 0.6, t.X + 0.6);
    }

    [Fact]
    public void Sidespin_IsAimedAgainst()
    {
        var straight = ServeLabSolver.Solve(Base with { Side = ServeSide.Deuce, AimFromCentreLineM = 2.0 });
        var curving = ServeLabSolver.Solve(Base with { Side = ServeSide.Deuce, AimFromCentreLineM = 2.0, SpinTiltDeg = 60 });
        Assert.True(curving.CanReachTarget);
        // Positive tilt curves left (+y), so the aim turns right to land on the same point.
        Assert.True(curving.Landing!.AzimuthDeg < straight.Landing!.AzimuthDeg - 0.5,
            $"azimuth straight {straight.Landing.AzimuthDeg:F2} curving {curving.Landing.AzimuthDeg:F2}");
    }

    [Fact]
    public void Net_IsHigherAwayFromTheCentre()
    {
        Assert.Equal(0.914, ServeLab.Core.Calibration.CourtGeometry.NetHeightAtY(0), 3);
        Assert.True(ServeLab.Core.Calibration.CourtGeometry.NetHeightAtY(3.0) > 0.98);
        var wide = ServeLabSolver.Solve(Base with { Side = ServeSide.Deuce, AimFromCentreLineM = 3.7 });
        Assert.True(wide.Main.YNet is > 0.5, $"crosses at y={wide.Main.YNet}");
    }

    [Fact]
    public void ClassicCentreServe_KeepsDepthOnlyOdds()
    {
        var sol = ServeLabSolver.Solve(Base);
        var expected = FaultModel.Compute(sol.Window, sol.AimDeg, Base.AimScatterDeg);
        Assert.Equal(expected.PIn, sol.Odds.PIn, 9);
        Assert.NotNull(sol.Landing);
        Assert.Equal(0.0, sol.Landing!.Target.Y);
    }

    [Fact]
    public void Ellipse_FollowsTheCovariance()
    {
        var z = new ServeLandingZone(new Vec3(0, 0, 2.5), new(17, 1), 5, 2, new(17, 1), VarX: 0.25, VarY: 0.04, CovXY: 0, 0.9, 0.05, 0.03, 0.02, 0, 4.115);
        var (a, b, angle) = z.Ellipse(2);
        Assert.Equal(1.0, a, 6);
        Assert.Equal(0.4, b, 6);
        Assert.Equal(0.0, angle, 6);
    }

    [Fact]
    public void SideView_FollowsStandPointAndAim()
    {
        var classic = ServeLabSolver.Solve(Base);
        var t = ServeLabSolver.Solve(Base with { Side = ServeSide.Deuce, AimFromCentreLineM = 0.4 });
        var wide = ServeLabSolver.Solve(Base with { Side = ServeSide.Deuce, AimFromCentreLineM = 3.7 });
        Assert.True(classic.Frame.IsClassic);
        Assert.True(wide.Frame.VNet);
        // Wide crosses a higher net further from the centre: the lowest clearing angle rises.
        Assert.True(wide.Window.LowDeg > t.Window.LowDeg, $"low T {t.Window.LowDeg:F3} wide {wide.Window.LowDeg:F3}");
        Assert.NotNull(wide.Zone);
        Assert.All(wide.Zone!.Samples, s => Assert.Equal(ServeLabScatter.Classify(s.Sim, wide.Frame), s.Class));
        Assert.NotEqual(classic.Zone!.ReceiverZ!.Value.P50, wide.Zone.ReceiverZ!.Value.P50);
        var sweepClassic = ServeLabSolver.ComputeStandingBackSweep(Base, classic.Window, classic.Frame);
        var sweepWide = ServeLabSolver.ComputeStandingBackSweep(Base with { Side = ServeSide.Deuce, AimFromCentreLineM = 3.7 }, wide.Window, wide.Frame);
        Assert.NotEqual(sweepClassic[4].BestInRate, sweepWide[4].BestInRate);
    }

    [Fact]
    public void AimSlider_MovesTheLandingZoneSideways()
    {
        var near = ServeLabSolver.Solve(Base with { Side = ServeSide.Ad, AimFromCentreLineM = 1.0 }).Landing!;
        var far = ServeLabSolver.Solve(Base with { Side = ServeSide.Ad, AimFromCentreLineM = 3.0 }).Landing!;
        Assert.InRange(near.Mean.Y, -1.4, -0.6);
        Assert.InRange(far.Mean.Y, -3.4, -2.6);
        // Zone size follows aim scatter.
        var tight = ServeLabSolver.Solve(Base with { Side = ServeSide.Ad, AimFromCentreLineM = 2.0, AimScatterDeg = 0.5 }).Landing!;
        var loose = ServeLabSolver.Solve(Base with { Side = ServeSide.Ad, AimFromCentreLineM = 2.0, AimScatterDeg = 2.0 }).Landing!;
        Assert.True(loose.Ellipse(1).A > 3 * tight.Ellipse(1).A);
    }
}
