using ServeLab.Core.Physics;

namespace ServeLab.Core.Tests;

public sealed class PhysicsModelTests
{
    [Fact]
    public void SidespinAndKick_CurveInExpectedLateralDirections()
    {
        var pos0 = new Vec3(0.0, 0.0, 2.5);
        var vel0 = ServePhysics.LaunchVelocity(150.0 / 3.6, -3.0);

        // +90 deg tilt = right-hander's slice -> curves towards server's left (+y)
        var slice = ServePhysics.Simulate(pos0, vel0, ServePhysics.SpinVector(2000, tiltDeg: 90.0), new SimulationOptions(DoBounce: false));
        // -45 deg tilt = right-hander's kick -> curves towards server's right (-y)
        var kick = ServePhysics.Simulate(pos0, vel0, ServePhysics.SpinVector(2000, tiltDeg: -45.0), new SimulationOptions(DoBounce: false));

        Assert.True(slice.YLand > 0.25, $"Expected slice to curve +y, got {slice.YLand}");
        Assert.True(kick.YLand < -0.15, $"Expected kick to curve -y, got {kick.YLand}");
    }

    [Fact]
    public void Bounce_ClaySlowsHorizontalMoreAndBouncesHigherThanGrass()
    {
        var vIn = new Vec3(26.0, 0.0, -7.0);
        var wIn = ServePhysics.SpinVector(1800);

        var (vClay, _) = ServePhysics.Bounce(vIn, wIn, CourtSurface.Clay.RestitutionE, CourtSurface.Clay.FrictionMu);
        var (vGrass, _) = ServePhysics.Bounce(vIn, wIn, CourtSurface.Grass.RestitutionE, CourtSurface.Grass.FrictionMu);

        Assert.True(vClay.Z > vGrass.Z, $"Clay vz {vClay.Z} should exceed grass vz {vGrass.Z}");
        Assert.True(vClay.X < vGrass.X, $"Clay vx {vClay.X} should be slower than grass vx {vGrass.X}");
    }

    [Fact]
    public void SpinDecayTau_ReducesTopspinDipWhenFinite()
    {
        var pos0 = new Vec3(0.0, 0.0, 2.4);
        var vel0 = ServePhysics.LaunchVelocity(120.0 / 3.6, 0.0);
        var omg0 = ServePhysics.SpinVector(2500);

        var noDecay = ServePhysics.Simulate(pos0, vel0, omg0, new SimulationOptions(DoBounce: false, SpinDecayTau: double.PositiveInfinity));
        var withDecay = ServePhysics.Simulate(pos0, vel0, omg0, new SimulationOptions(DoBounce: false, SpinDecayTau: 0.5));

        Assert.True(withDecay.XLand > noDecay.XLand, "Decaying topspin should carry further than constant topspin.");
    }

    [Fact]
    public void RacketToBall_ProducesExpectedFlatAndBrushedRanges()
    {
        var (flatSpeed, flatRpm) = ServePhysics.RacketToBall(40.0, brushDeg: 0.0);
        var (brushSpeed, brushRpm) = ServePhysics.RacketToBall(40.0, brushDeg: 35.0);

        Assert.InRange(flatSpeed * 3.6, 200.0, 203.0);
        Assert.Equal(0.0, flatRpm, precision: 6);
        Assert.True(brushSpeed < flatSpeed);
        Assert.InRange(brushRpm, 2500.0, 3500.0);
    }

    [Fact]
    public void FaultModel_NormalCdfAndProbabilities_AreConsistent()
    {
        Assert.Equal(0.5, FaultModel.NormalCdf(0.0), precision: 6);
        Assert.Equal(1.0, FaultModel.NormalCdf(1.25) + FaultModel.NormalCdf(-1.25), precision: 6);
        Assert.InRange(FaultModel.NormalCdf(1.96), 0.9749, 0.9751);

        var feasible = new ServeWindowResult(-3.0, -1.0);
        var mid = FaultModel.Compute(feasible, aimDeg: -2.0, sigmaDeg: 1.0);
        Assert.Equal(1.0, mid.PNet + mid.PIn + mid.PLong, precision: 6);
        Assert.Equal(mid.PNet, mid.PLong, precision: 6);
        Assert.Equal(FaultModel.BestAimInRate(feasible, 1.0), mid.PIn, precision: 6);

        var infeasible = new ServeWindowResult(-2.0, -2.5);
        var bad = FaultModel.Compute(infeasible, aimDeg: -2.25, sigmaDeg: 1.0);
        Assert.Equal(0.0, bad.PIn);
        Assert.Equal(1.0, bad.PNet + bad.PLong, precision: 6);
    }
}
