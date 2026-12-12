using ServeLab.Core.Physics;
using ServeLab.Pipeline;

namespace ServeLab.Core.Tests;

public sealed class ServeSetSeedsTests
{
    private static ServeMeasurement Serve(double speed, double spin, double height, double? bounceFromNet, ServeNumber number = ServeNumber.First,
        CourtEnd end = CourtEnd.Near, bool netFault = false) =>
        new(
            Serve: new DetectedServe(0, 1, 2, end, number, 0.9),
            SpeedKmh: speed,
            LaunchAngleDeg: -2.0,
            SpinRpm: spin,
            ContactHeightM: height,
            BounceFromNetM: bounceFromNet,
            BounceFromCentreM: 1.0,
            Result: ServeResult.In,
            TrackingCoverage: 0.9,
            CalibrationResidualPx: 1.0,
            SpeedErrorBarKmh: 3.0,
            LaunchAngleErrorBarDeg: 0.3,
            SpinErrorBarRpm: 300,
            TopspinRpm: spin,
            IsNetFault: netFault);

    [Fact]
    public void Seed_UsesMediansDropsSpeedOutliersAndIgnoresNetFaultsForDepth()
    {
        var serves = new[]
        {
            Serve(150, 1000, 2.6, 5.0),
            Serve(160, 1200, 2.7, 4.0),
            Serve(155, 1100, 2.65, 6.0),
            Serve(90, 3000, 2.2, 3.0),            // > 30% below the median of the others: left out
            Serve(158, 900, 2.68, 0.0, netFault: true)
        };

        var seed = ServeSetSeeds.Seed("All serves", serves)!;

        Assert.Equal(4, seed.ServeCount);
        Assert.Equal(1, seed.DroppedCount);
        Assert.Equal(156.5, seed.SpeedKmh, 6);
        Assert.Equal(1050, seed.TopspinRpm!.Value, 6);
        Assert.Equal(2.665, seed.ContactHeightM!.Value, 6);
        // Depth inside the service line = 6.40 m - bounce from net, median over the 3 serves that cleared the net.
        Assert.Equal(PhysicsConstants.XServiceLine - PhysicsConstants.XNet - 5.0, seed.DepthInsideServiceLineM!.Value, 6);
        Assert.True(seed.ScatterUncertain);

        var state = seed.ApplyTo(ServeLabState.Default);
        Assert.Equal(156.5, state.SpeedKmh, 6);
        Assert.Equal(ServeLabState.Default.SurfaceKey, state.SurfaceKey);
        Assert.Equal(ServeLabState.Default.BehindBaselineM, state.BehindBaselineM);
    }

    [Fact]
    public void FromResult_OneSeedForAllServes_SkipsFarEndAndRemoved()
    {
        var measurements = new[]
        {
            Serve(180, 800, 2.7, 5.0), Serve(185, 700, 2.7, 5.2),
            Serve(170, 2500, 2.6, 4.0, ServeNumber.Second), Serve(175, 2600, 2.6, 4.2, ServeNumber.Second),
            Serve(200, 500, 2.7, 5.0, end: CourtEnd.Far),
            Serve(120, 2400, 2.6, 4.0, ServeNumber.Second)
        };
        var meta = new VideoMetadata("v", 1920, 1080, 30, 60, "h264", 0, 48000, 1, true);
        var result = new VideoAnalysisResult(meta, measurements.Select(m => m.Serve).ToList(), measurements);

        var seeds = ServeSetSeeds.FromResult(result, removed: new HashSet<int> { 5 });

        var seed = Assert.Single(seeds);
        Assert.Equal("Your serves", seed.Label);
        Assert.Equal(4, seed.ServeCount);
        Assert.Equal(177.5, seed.SpeedKmh, 6);
        Assert.Equal(4, seed.InCount);
        Assert.Equal(0, seed.CloseCount);
    }

    [Fact]
    public void ApplyTo_StartsTheSpeedSliderAtTheChosenShareOfMeasuredImpact()
    {
        var seed = ServeSetSeeds.Seed("Your serves", [Serve(160, 1000, 2.6, 5.0), Serve(170, 1000, 2.6, 5.0)])!;

        Assert.Equal(165.0, seed.SpeedKmh, 6);
        Assert.Equal(148.5, seed.ApplyTo(ServeLabState.Default, 0.90).SpeedKmh, 6);
        Assert.Equal(165.0, seed.ApplyTo(ServeLabState.Default).SpeedKmh, 6);
    }

    [Fact]
    public void FromResult_LeavesOutFitsAtTheSpeedBoundAndWithoutALanding()
    {
        var measurements = new[]
        {
            Serve(150, 1000, 2.6, 5.0),
            Serve(160, 1000, 2.6, 5.0),
            Serve(ServePhysicsFitter.MaxLaunchSpeedKmh, 0, 2.6, null) with { Result = ServeResult.Fault, CallDetail = "unknown" },
            Serve(170, 1000, 2.6, null) with { Result = ServeResult.Fault, CallDetail = "unknown" },
            Serve(ServePhysicsFitter.MaxLaunchSpeedKmh - 0.1, 1000, 2.6, 5.0)
        };
        var meta = new VideoMetadata("v", 1920, 1080, 30, 60, "h264", 0, 48000, 1, true);
        var result = new VideoAnalysisResult(meta, measurements.Select(m => m.Serve).ToList(), measurements);

        var seed = Assert.Single(ServeSetSeeds.FromResult(result));

        Assert.Equal(2, seed.ServeCount);
        Assert.Equal(155.0, seed.SpeedKmh, 6);
    }
}

public sealed class SeedSideTests
{
    private static ServeMeasurement Landed(double fromCentre) => new(
        Serve: new DetectedServe(0, 1, 2, CourtEnd.Near, ServeNumber.First, 0.9),
        SpeedKmh: 150, LaunchAngleDeg: -2, SpinRpm: 1000, ContactHeightM: 2.6,
        BounceFromNetM: 5.0, BounceFromCentreM: fromCentre, Result: ServeResult.In,
        TrackingCoverage: 0.9, CalibrationResidualPx: 1.0, TopspinRpm: 1000);

    [Theory]
    [InlineData(-3.6, ServeLab.Core.Physics.ServeSide.Deuce, ServeLab.Core.Physics.ServeTarget.Wide)]   // lands on the server's left, near the sideline
    [InlineData(0.4, ServeLab.Core.Physics.ServeSide.Ad, ServeLab.Core.Physics.ServeTarget.T)]          // lands on the server's right, by the centre line
    [InlineData(-2.0, ServeLab.Core.Physics.ServeSide.Deuce, ServeLab.Core.Physics.ServeTarget.Body)]
    public void Seed_SetsSideAndAimFromLandings(double fromCentre, ServeLab.Core.Physics.ServeSide side, ServeLab.Core.Physics.ServeTarget target)
    {
        var seed = ServeSetSeeds.Seed("s", [Landed(fromCentre), Landed(fromCentre)])!;
        var state = seed.ApplyTo(ServeLab.Core.Physics.ServeLabState.Default);
        Assert.Equal(side, state.Side);
        Assert.Equal(target, state.Target);
    }
}

public sealed class SpinAxisTests
{
    [Theory]
    [InlineData(600, 0, 600, 0)]
    [InlineData(0, 1500, 1500, 90)]
    [InlineData(1000, 1000, 1414.2, 45)]
    [InlineData(1000, -1000, 1414.2, -45)]
    [InlineData(-1000, 0, -1000, 0)]
    public void SpinAxis_GivesTotalAndTilt(double top, double side, double rpm, double tilt)
    {
        var (r, t) = ServeLab.Pipeline.ServeSetSeed.SpinAxis(top, side);
        Assert.Equal(rpm, r, 1);
        Assert.Equal(tilt, t, 1);
        // Round trip through the physics spin vector: (0, top, side).
        var w = ServeLab.Core.Physics.ServePhysics.SpinVector(r, t);
        var toRpm = 1.0 / ServeLab.Core.Physics.PhysicsConstants.RpmToRadPerSec;
        Assert.Equal(top, w.Y * toRpm, 1);
        Assert.Equal(side, w.Z * toRpm, 1);
    }
}
