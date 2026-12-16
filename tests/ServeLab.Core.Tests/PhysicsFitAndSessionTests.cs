using System.Diagnostics;
using ServeLab.Core.Analysis;
using ServeLab.Core.Audio;
using ServeLab.Core.Calibration;
using ServeLab.Core.Detection;
using ServeLab.Core.Physics;
using ServeLab.Core.Tracking;

namespace ServeLab.Core.Tests;

public sealed class PhysicsFitAndSessionTests
{
    [Theory]
    // bounce from net, across, margin along, margin across, expected close (server at y = +1.0, box on y < 0)
    [InlineData(6.30, -2.0, 0.15, 0.15, false)]  // 0.17 m inside the 6.47 m limit, beyond the 0.15 m margin
    [InlineData(6.40, -2.0, 0.15, 0.15, true)]   // 0.07 m inside the limit
    [InlineData(6.60, -2.0, 0.15, 0.15, true)]   // 0.13 m long
    [InlineData(7.20, -2.0, 0.15, 0.15, false)]  // clearly long
    [InlineData(5.00, -2.0, 0.15, 0.15, false)]  // clearly in
    [InlineData(5.00, -4.10, 0.15, 0.15, true)]  // on the sideline (limit 4.185 m)
    [InlineData(5.00, 0.05, 0.15, 0.15, true)]   // 0.09 m from the centre-line limit (+0.14 m, server side)
    public void IsCloseLanding_FlagsCallsThatChangeWithinTheMargin(double fromNet, double y, double marginNet, double marginY, bool expected)
    {
        var isIn = fromNet <= 6.47 && Math.Abs(y) <= 4.185 && y <= 0.14;
        Assert.Equal(expected, ServePhysicsFitter.IsCloseLanding(fromNet, y, contactWorldY: 1.0, isFar: false, isIn, marginNet, marginY));
    }

    [Fact]
    public void ServePhysicsFitter_SyntheticUnderarmServe_RecoversLowContactAndSpeed()
    {
        // Underarm serve (owner decision 14 Dec 2026): contact 0.9 m, 90 km/h, launched 9 degrees up over the net.
        var cam = CameraModel.FromLookAt(1280, 720, 980.0, new Vec3(-5.8, -0.5, 1.6), new Vec3(12.0, 0.0, 0.5));
        const double trueSpeedKmh = 90.0;
        const double trueElevDeg = 9.0; // clears the net (6 degrees from 0.9 m clips it)
        const double trueAzimDeg = 5.0;
        const double trueT0 = 1.000;
        var pos0 = new Vec3(0.30, -0.90, 0.90);
        var (flight, post, sim, bouncePx) = SynthesizeProjectedServe(
            cam, isFar: false, pos0, trueSpeedKmh, trueElevDeg, trueAzimDeg, 600.0, 0.0, trueT0, 0.0, fps: 30.0, jitterPx: 1.0, seed: 11);

        var posePrior = new ServerContactPrior(
            new Vec3(0.0, -0.90, 0.0), pos0, pos0.Z, 0.16, 0.40, 0.25, null, null, 0.85, 5, true);
        var timing = new ServeTimingResult(
            ContactSeconds: trueT0, ContactSigmaSeconds: 0.010, AudioContactAccepted: false, null, null,
            BounceSeconds: trueT0 + sim.TLand!.Value + 0.01, BounceSigmaSeconds: 0.02, AudioBounceAccepted: false, null, null,
            FlightTimeSeconds: null, FlightTimeSigmaSeconds: null, 0.018, 0.065, 0.0, "visual", "visual");
        var fit = ServePhysicsFitter.Fit(new ServeFitInput(
            FlightPoints: flight, PostBouncePoints: post, RepresentativeCamera: cam, ServerEnd: DetectedCourtEnd.Near,
            PosePrior: posePrior, Timing: timing, BouncePixel: bouncePx,
            BounceWorldHint: new Vec3(sim.XLand!.Value, sim.YLand!.Value, PhysicsConstants.Radius), ObservedBounceBeyondNet: true));

        Assert.True(fit.IsValid, "Expected valid fit.");
        Assert.False(fit.SpeedAtLimit);
        Assert.True(fit.ContactHeightM is >= 0.70 and <= 1.10, $"h0={fit.ContactHeightM:F2} v={fit.SpeedKmh:F1} el={fit.LaunchAngleDeg:F1} t0={fit.ContactTimeSeconds:F3} rms={fit.ReprojectionRmsPx:F2} first={flight[0].TimestampSeconds:F3}");
        Assert.True(Math.Abs(fit.SpeedKmh - trueSpeedKmh) <= 6.0, $"v={fit.SpeedKmh:F1} h0={fit.ContactHeightM:F2} el={fit.LaunchAngleDeg:F1}");
    }

    [Fact]
    public void ServePhysicsFitter_SyntheticNearServeWithRollingShutterAndOutlier_RecoversPhysicsAndSpeed()
    {
        var cam = CameraModel.FromLookAt(1280, 720, 980.0, new Vec3(-5.8, -0.5, 2.0), new Vec3(12.0, 0.0, 0.5));
        const double trueSpeedKmh = 150.0;
        const double trueElevDeg = -1.8;
        const double trueAzimDeg = 6.2;
        const double trueTopspin = 1500.0;
        const double trueT0 = 1.000;
        const double trueReadout = 0.014;
        var pos0 = new Vec3(0.25, -1.10, 2.50);

        var (flight, post, sim, bouncePx) = SynthesizeProjectedServe(
            cam, isFar: false, pos0, trueSpeedKmh, trueElevDeg, trueAzimDeg, trueTopspin, 0.0, trueT0, trueReadout, fps: 30.0, jitterPx: 1.0, seed: 7);

        // Inject one gross 45 px detector outlier mid-flight to verify Huber robust loss!
        var mid = flight.Count / 2;
        flight[mid] = flight[mid] with { X = flight[mid].X + 45.0, Y = flight[mid].Y - 30.0 };

        var posePrior = new ServerContactPrior(
            new Vec3(0.0, -1.10, 0.0), pos0, pos0.Z, 0.14, 0.40, 0.25, null, null, 0.85, 5, true);
        var timing = new ServeTimingResult(
            ContactSeconds: trueT0 + 0.002, ContactSigmaSeconds: 0.006, AudioContactAccepted: true, trueT0, 14.0,
            BounceSeconds: trueT0 + sim.TLand!.Value - 0.002, BounceSigmaSeconds: 0.006, AudioBounceAccepted: true, trueT0 + sim.TLand.Value, 8.0,
            FlightTimeSeconds: sim.TLand.Value, FlightTimeSigmaSeconds: 0.006, 0.018, 0.065, 0.0, "accepted", "accepted");

        var sw = Stopwatch.StartNew();
        var fit = ServePhysicsFitter.Fit(new ServeFitInput(
            FlightPoints: flight,
            PostBouncePoints: post,
            RepresentativeCamera: cam,
            ServerEnd: DetectedCourtEnd.Near,
            PosePrior: posePrior,
            Timing: timing,
            BouncePixel: bouncePx,
            BounceWorldHint: new Vec3(sim.XLand!.Value, sim.YLand!.Value, PhysicsConstants.Radius),
            ObservedBounceBeyondNet: true));
        sw.Stop();

        Assert.True(fit.IsValid, "Expected valid fit.");
        Assert.True(fit.IsIn, $"Expected IN serve, got {fit.CallDetail}");
        Assert.False(fit.IsNetFault);
        Assert.InRange(Math.Abs(fit.SpeedKmh - trueSpeedKmh), 0.0, 3.5);
        Assert.NotNull(fit.FlightAverageSpeedKmh);
        var landing = new Vec3(sim.XLand!.Value, sim.YLand!.Value, PhysicsConstants.Radius);
        var chordAverage = 3.6 * (landing - pos0).Length() / sim.TLand!.Value;
        Assert.InRange(fit.FlightAverageSpeedKmh.Value, chordAverage - 5.0, Math.Min(fit.SpeedKmh, chordAverage + 5.0));
        Assert.NotNull(fit.FlightEndSpeedKmh);
        Assert.True(fit.FlightEndSpeedKmh.Value < fit.FlightAverageSpeedKmh.Value);
        Assert.InRange(Math.Abs(fit.FlightEndSpeedKmh.Value - sim.VLandMs!.Value * 3.6), 0.0, 6.0);
        Assert.InRange(Math.Abs(fit.LaunchAngleDeg - trueElevDeg), 0.0, 0.5);
        Assert.InRange(Math.Abs(fit.TopspinRpm - trueTopspin), 0.0, 400.0);
        Assert.InRange(Math.Abs(fit.ContactHeightM - pos0.Z), 0.0, 0.15);
        Assert.True(fit.BounceWorld.HasValue);
        var bncErr = double.Hypot(fit.BounceWorld!.Value.X - sim.XLand!.Value, fit.BounceWorld.Value.Y - sim.YLand!.Value);
        Assert.True(bncErr <= 0.18, $"Bounce error {bncErr:F3} m > 0.18 m");
        Assert.True(fit.SpeedSigmaKmh > 0.5 && fit.LaunchAngleSigmaDeg > 0.1 && fit.SpinSigmaRpm >= 160.0);
        Assert.InRange(fit.BounceSigmaNetM!.Value, 0.001, 1.0);
        Assert.InRange(fit.BounceSigmaCentreM!.Value, 0.001, 1.0);
        Assert.NotEmpty(fit.FittedPathWorld);
        _lastNearFitMs = sw.Elapsed.TotalMilliseconds;
    }

    private static double _lastNearFitMs;

    // Timing lives here, out of the numerical checks: filter Category=Benchmark. Median of 5 fits after a warm-up.
    [Fact]
    [Trait("Category", "Benchmark")]
    public void ServePhysicsFitter_SingleServeFit_Under250Ms()
    {
        var times = new List<double>();
        for (var i = 0; i < 6; i++)
        {
            ServePhysicsFitter_SyntheticNearServeWithRollingShutterAndOutlier_RecoversPhysicsAndSpeed();
            if (i > 0) times.Add(_lastNearFitMs);
        }
        times.Sort();
        Assert.True(times[2] < 250, $"Single serve fit median {times[2]:F0} ms (expected < 250 ms).");
    }

    [Fact]
    public void ServePhysicsFitter_SyntheticFarEndServeFramesOnlyWithLateContactHint_RecoversSpeedAndLanding()
    {
        var cam = CameraModel.FromLookAt(1280, 720, 900.0, new Vec3(-6.2, 0.2, 2.0), new Vec3(12.0, 0.0, 0.4));
        const double trueSpeedKmh = 136.0;
        const double trueElevDeg = -1.2;
        const double trueAzimDeg = -5.5;
        const double trueTopspin = 1100.0;
        const double trueT0 = 0.900;
        // Canonical coordinates (server starts at X=0.2, Y=0.9 -> world X=23.57, Y=-0.9)
        var canonPos0 = new Vec3(0.20, 0.90, 2.45);
        var worldPos0 = new Vec3(CourtGeometry.XFarBaseline - canonPos0.X, -canonPos0.Y, canonPos0.Z);

        var (flight, post, sim, bouncePx) = SynthesizeProjectedServe(
            cam, isFar: true, canonPos0, trueSpeedKmh, trueElevDeg, trueAzimDeg, trueTopspin, 0.0, trueT0, 0.010, fps: 30.0, jitterPx: 1.0, seed: 19);

        // Drop first 2 frames right after hit so visual contact hint is ~66 ms late (no audio, no toss)!
        flight.RemoveRange(0, 2);
        var lateVisT0 = flight[0].TimestampSeconds - 0.016;
        var worldLand = new Vec3(CourtGeometry.XFarBaseline - sim.XLand!.Value, -sim.YLand!.Value, PhysicsConstants.Radius);

        var posePrior = new ServerContactPrior(
            new Vec3(CourtGeometry.XFarBaseline, worldPos0.Y, 0.0), worldPos0, worldPos0.Z, 0.20, 0.50, 0.35, null, null, 0.35, 3, true);
        var timing = new ServeTimingResult(
            ContactSeconds: lateVisT0, ContactSigmaSeconds: 0.04, AudioContactAccepted: false, null, null,
            BounceSeconds: trueT0 + sim.TLand!.Value, BounceSigmaSeconds: 0.018, AudioBounceAccepted: false, null, null,
            FlightTimeSeconds: trueT0 + sim.TLand.Value - lateVisT0, FlightTimeSigmaSeconds: 0.04, 0.087, 0.040, 0.0, "none-in-bracket", "none-in-bracket");

        var fit = ServePhysicsFitter.Fit(new ServeFitInput(
            FlightPoints: flight,
            PostBouncePoints: post,
            RepresentativeCamera: cam,
            ServerEnd: DetectedCourtEnd.Far,
            PosePrior: posePrior,
            Timing: timing,
            BouncePixel: bouncePx,
            BounceWorldHint: worldLand));

        Assert.True(fit.IsValid);
        Assert.True(fit.IsIn, $"Expected Far IN serve, got {fit.CallDetail}");
        Assert.True(Math.Abs(fit.SpeedKmh - trueSpeedKmh) <= 6.0, $"v={fit.SpeedKmh:F1} h0={fit.ContactHeightM:F2} el={fit.LaunchAngleDeg:F1}");
        Assert.InRange(Math.Abs(fit.ContactTimeSeconds - trueT0), 0.0, 0.030);
        Assert.True(fit.BounceFromNetM.HasValue);
        var expectedFromNet = sim.XLand.Value - CourtGeometry.XNet;
        Assert.InRange(Math.Abs(fit.BounceFromNetM!.Value - expectedFromNet), 0.0, 0.30);
    }

    [Fact]
    public void ServePhysicsFitter_SyntheticNetFault_DetectsNetImpactAndSpeed()
    {
        var cam = CameraModel.FromLookAt(1280, 720, 1000.0, new Vec3(-6.0, -0.8, 1.6), new Vec3(12.0, 0.0, 0.5));
        const double trueSpeedKmh = 132.0;
        const double trueElevDeg = -5.6; // Drives straight into the net at Z ~ 0.65 m
        const double trueT0 = 1.500;
        var pos0 = new Vec3(0.10, -1.00, 2.40);

        var (flight, _, sim, _) = SynthesizeProjectedServe(
            cam, isFar: false, pos0, trueSpeedKmh, trueElevDeg, 5.0, 800.0, 0.0, trueT0, 0.010, fps: 59.0, jitterPx: 0.8, seed: 31);

        // Truncate observations at net impact tNet (real ball stops at the net!).
        var preNetFlight = flight.Where(p => p.TimestampSeconds <= trueT0 + sim.TNet!.Value).ToList();
        Assert.True(preNetFlight.Count >= 8);

        var posePrior = new ServerContactPrior(new Vec3(0, -1.0, 0), pos0, pos0.Z, 0.15, 0.40, 0.25, null, null, 0.8, 4, true);
        var timing = new ServeTimingResult(
            trueT0, 0.015, true, trueT0 + 0.018, 12.0,
            null, null, false, null, null,
            null, null, 0.018, 0.0, 0.0, "accepted", "no-visual-bounce");

        var fit = ServePhysicsFitter.Fit(new ServeFitInput(
            FlightPoints: preNetFlight,
            PostBouncePoints: [],
            RepresentativeCamera: cam,
            ServerEnd: DetectedCourtEnd.Near,
            PosePrior: posePrior,
            Timing: timing));

        Assert.True(fit.IsValid);
        Assert.True(fit.IsNetFault, $"Expected net fault (zNet clearance={fit.NetClearanceM:F2}m).");
        Assert.False(fit.IsIn);
        Assert.Equal("net", fit.CallDetail);
        Assert.Null(fit.FlightAverageSpeedKmh);
        Assert.NotNull(fit.FlightEndSpeedKmh);
        Assert.InRange(Math.Abs(fit.FlightEndSpeedKmh.Value - sim.VNetMs!.Value * 3.6), 0.0, 6.0);
        Assert.Equal(0.0, fit.BounceFromNetM!.Value, 3);
        Assert.True(Math.Abs(fit.SpeedKmh - trueSpeedKmh) <= 6.0, $"v={fit.SpeedKmh:F1} h0={fit.ContactHeightM:F2} el={fit.LaunchAngleDeg:F1}");
    }

    [Fact]
    public void ServePhysicsFitter_BallLandingShortKeepsItsFirstBounceInsteadOfReportingNetImpact()
    {
        var camera = CameraModel.FromLookAt(1280, 720, 1000, new Vec3(-6.0, -0.8, 1.6), new Vec3(12.0, 0.0, 0.5));
        var contact = new Vec3(0.1, -1.0, 2.4);
        const double contactSeconds = 1.5;
        var (flight, postBounce, simulation, bouncePixel) = SynthesizeProjectedServe(camera, false, contact,
            112.0, -7.0, 5.0, 800.0, 0.0, contactSeconds, 0.010, fps: 59, jitterPx: 0.0, seed: 31);
        Assert.Null(simulation.TNet);
        var expectedBounce = new Vec3(simulation.XLand!.Value, simulation.YLand!.Value, PhysicsConstants.Radius);
        Assert.True(expectedBounce.X < CourtGeometry.XNet);
        var pose = new ServerContactPrior(new Vec3(0, -1, 0), contact, contact.Z,
            0.12, 0.25, 0.20, null, null, 0.8, 4, true);
        var timing = new ServeTimingResult(contactSeconds, 0.006, true, null, null,
            contactSeconds + simulation.TLand!.Value, 0.006, true, null, null,
            simulation.TLand.Value, 0.006, 0.0, 0.0, 0.0, "accepted", "accepted");

        var fit = ServePhysicsFitter.Fit(new ServeFitInput(flight, postBounce, camera, DetectedCourtEnd.Near,
            pose, timing, BouncePixel: bouncePixel, BounceWorldHint: expectedBounce));

        Assert.True(fit.IsValid);
        Assert.False(fit.IsIn);
        Assert.False(fit.IsNetFault);
        Assert.Null(fit.NetClearanceM);
        Assert.Equal("short", fit.CallDetail);
        Assert.InRange(fit.BounceFromNetM!.Value, -0.9, -0.15);
        Assert.InRange(Math.Abs(fit.BounceTimeSeconds!.Value - timing.BounceSeconds!.Value), 0.0, 0.02);
    }

    [Fact]
    public void SessionAnalyzer_DeconvolvesTrueScatterClustersServeTypesAndRecommendsMix()
    {
        var rng = new Random(101);
        var samples = new List<AnalyzedServeSample>();
        const double trueScatter = 1.35;
        const double measSigma = 0.45;

        // 30 serves: 18 fast 1st-style (~145 km/h, 900 rpm) + 12 spin 2nd-style (~105 km/h, 2100 rpm)
        for (var i = 0; i < 30; i++)
        {
            var isFirst = i < 18;
            var angle = (isFirst ? -1.5 : 3.2) + NextGaussian(rng) * Math.Sqrt(trueScatter * trueScatter + measSigma * measSigma);
            var speed = (isFirst ? 145.0 : 105.0) + NextGaussian(rng) * 4.0;
            var spin = (isFirst ? 900.0 : 2100.0) + NextGaussian(rng) * 150.0;
            samples.Add(new AnalyzedServeSample(
                ServeNumber: DetectedServeNumber.Unknown, // tests automatic clustering!
                SpeedKmh: speed,
                SpeedSigmaKmh: 3.5,
                LaunchAngleDeg: angle,
                LaunchAngleSigmaDeg: measSigma,
                TopspinRpm: spin,
                SidespinRpm: 150.0,
                SpinSigmaRpm: 320.0,
                ContactHeightM: 2.42,
                BounceFromNetM: isFirst ? 5.3 : 4.6,
                BounceFromCentreM: 1.5,
                IsIn: i % 4 != 0,
                IsNetFault: i % 8 == 0,
                CallDetail: i % 8 == 0 ? "net" : (i % 4 == 0 ? "long" : "body"),
                ClearedNet: i % 8 != 0));
        }

        var stats = SessionAnalyzer.Compute(samples, sessionAvOffsetSeconds: 0.025, sessionReadoutSeconds: 0.012);
        Assert.Equal(30, stats.TotalServes);
        Assert.False(stats.AllServes.IsScatterUncertain);
        Assert.Equal(2, stats.ByServeType.Count); // Clustered into Fast / 1st-style and Spin / 2nd-style!
        Assert.True(stats.ByServeType[0].MeanSpeedKmh > stats.ByServeType[1].MeanSpeedKmh + 20.0);

        // True scatter on each cluster should deconvolve close to trueScatter (~1.35 deg).
        Assert.InRange(stats.ByServeType[0].TrueScatterDeg, 0.75, 2.05);
        Assert.True(stats.ByServeType[0].TrueScatterDeg < stats.ByServeType[0].ObservedScatterDeg);
        Assert.True(stats.ByServeType[0].TrueScatterCiLowDeg <= stats.ByServeType[0].TrueScatterDeg);
        Assert.True(stats.ByServeType[0].TrueScatterCiHighDeg >= stats.ByServeType[0].TrueScatterDeg);

        // Recommendation must respect observed max spin and give valid probabilities.
        Assert.NotNull(stats.Recommendation);
        Assert.True(stats.Recommendation!.FirstServeTopspinRpm <= stats.AllServes.MaxObservedTopspinRpm + 50.0);
        Assert.True(stats.Recommendation.SecondServeExpectedInRate >= 0.70);

        // Serve Lab pre-fill matches measured means.
        var prefill = stats.ByServeType[0].ToServeLabState();
        Assert.InRange(prefill.SpeedKmh, 130.0, 160.0);
        Assert.InRange(prefill.ContactHeightM, 2.35, 2.50);
    }

    [Fact]
    public void QualityScorer_ScoresHighAndLowQualityUploadsAndSpinCategories()
    {
        var goodCam = CameraModel.FromLookAt(1920, 1080, 1450.0, new Vec3(-3.0, -0.5, 2.0), new Vec3(12.0, 0.0, 0.5));
        var high = QualityScorer.Score(new UploadQualityInput(
            Width: 1920, Height: 1080, NominalFps: 60.0,
            RepresentativeCamera: goodCam, MedianCalibrationResidualPx: 1.2,
            IsStabilizedOrHandheld: false, MeanTrackingCoverage: 0.96,
            AudioContactAcceptedRate: 0.85, AudioBounceAcceptedRate: 0.70,
            MedianSpinSigmaRpm: 320.0));

        Assert.Equal(QualityTier.High, high.Tier);
        Assert.True(high.Score >= 85);
        Assert.False(high.ShowSpinAsCategoryOnly);
        Assert.True(high.EstimatedBallPixelsAtNet > 5.0);

        var low = QualityScorer.Score(new UploadQualityInput(
            Width: 640, Height: 480, NominalFps: 20.0,
            RepresentativeCamera: null, MedianCalibrationResidualPx: 4.5,
            IsStabilizedOrHandheld: true, MeanTrackingCoverage: 0.42,
            AudioContactAcceptedRate: 0.0, AudioBounceAcceptedRate: 0.0,
            MedianSpinSigmaRpm: 1100.0));

        Assert.Equal(QualityTier.Low, low.Tier);
        Assert.True(low.Score < 50);
        Assert.True(low.ShowSpinAsCategoryOnly);
        Assert.NotEmpty(low.Limitations);
        Assert.NotEmpty(low.FilmingTips);

        Assert.Equal("Flat", QualityScorer.SpinCategory(350));
        Assert.Equal("Medium", QualityScorer.SpinCategory(1100));
        Assert.Equal("Heavy", QualityScorer.SpinCategory(2200));
    }

    private static (List<TrackedBallPoint> Flight, List<TrackedBallPoint> Post, SimulationResult Sim, PixelPoint? BouncePx)
        SynthesizeProjectedServe(
            CameraModel cam,
            bool isFar,
            Vec3 canonPos0,
            double speedKmh,
            double elevDeg,
            double azimDeg,
            double topspinRpm,
            double sidespinRpm,
            double t0,
            double readoutSec,
            double fps,
            double jitterPx,
            int seed)
    {
        var v0 = speedKmh / 3.6;
        var el = elevDeg * PhysicsConstants.DegToRad;
        var az = azimDeg * PhysicsConstants.DegToRad;
        var vel0 = new Vec3(v0 * Math.Cos(el) * Math.Cos(az), v0 * Math.Cos(el) * Math.Sin(az), v0 * Math.Sin(el));
        var omg0 = new Vec3(0.0, topspinRpm * PhysicsConstants.RpmToRadPerSec, sidespinRpm * PhysicsConstants.RpmToRadPerSec);

        var sim = ServePhysics.Simulate(canonPos0, vel0, omg0, new SimulationOptions(
            Dt: 1e-3, TMax: 2.0, XReceiver: PhysicsConstants.ReceiverX, DoBounce: true, RecordPath: true));
        Assert.NotNull(sim.Path);
        Assert.True(sim.TLand.HasValue);

        var rng = new Random(seed);
        var flight = new List<TrackedBallPoint>();
        var post = new List<TrackedBallPoint>();
        var tLand = sim.TLand!.Value;

        var dtFrame = 1.0 / fps;
        var fi = 0;
        for (var tf = t0 + 0.015; tf <= t0 + tLand + 0.30; tf += dtFrame, fi++)
        {
            // Solve for rolling-shutter observation: row v depends on position at t_eval = tf + readout*(v/H - 0.5) - t0.
            var tEval = tf - t0;
            PixelPoint? proj = null;
            for (var iter = 0; iter < 3; iter++)
            {
                var idxMs = Math.Clamp((int)Math.Round(tEval * 1000.0), 0, sim.Path!.Count - 1);
                var cPos = sim.Path[idxMs];
                var wPos = isFar ? new Vec3(CourtGeometry.XFarBaseline - cPos.X, -cPos.Y, cPos.Z) : cPos;
                proj = cam.TryProject(wPos);
                if (proj is not { } pp) break;
                tEval = (tf + readoutSec * (pp.V / cam.ImageHeight - 0.5)) - t0;
            }

            if (proj is not { } p) continue;
            var u = p.U + NextGaussian(rng) * jitterPx;
            var v = p.V + NextGaussian(rng) * jitterPx;
            var pt = new TrackedBallPoint(fi, tf, u, v, 0.92, null, u, v);
            if (tEval < tLand) flight.Add(pt);
            else post.Add(pt);
        }

        var landWorld = isFar
            ? new Vec3(CourtGeometry.XFarBaseline - sim.XLand!.Value, -sim.YLand!.Value, PhysicsConstants.Radius)
            : new Vec3(sim.XLand!.Value, sim.YLand!.Value, PhysicsConstants.Radius);
        return (flight, post, sim, cam.TryProject(landWorld));
    }

    private static double NextGaussian(Random rng)
    {
        var u1 = Math.Max(1e-12, rng.NextDouble());
        var u2 = rng.NextDouble();
        return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
    }
}

public sealed class DisputedCameraTests
{
    private static readonly ServeLab.Core.Calibration.CameraModel Good =
        ServeLab.Core.Calibration.CameraModel.FromLookAt(1280, 720, 1188, new(-4.5, -0.6, 1.7), new(12, 0, 0));
    private static readonly ServeLab.Core.Calibration.CameraModel Wrong =
        ServeLab.Core.Calibration.CameraModel.FromLookAt(1280, 720, 870, new(-9.7, -0.75, 2.26), new(12, 0, 0));

    [Fact]
    public void WorseFitWithDifferentCamera_IsDisputed()
    {
        var d = ServeLab.Pipeline.ServeAnalysisPipeline.FindDisputedCameras([(Wrong, 2.6), (Good, 1.4), (Good, 1.35), (Wrong, 2.65)], 1280);
        Assert.Equal([0, 3], d.Order());
    }

    [Fact]
    public void AgreeingCamerasOrLowResidual_AreNotDisputed()
    {
        Assert.Empty(ServeLab.Pipeline.ServeAnalysisPipeline.FindDisputedCameras([(Good, 2.6), (Good, 1.4)], 1280));
        Assert.Empty(ServeLab.Pipeline.ServeAnalysisPipeline.FindDisputedCameras([(Wrong, 1.9), (Good, 1.0)], 1280));
        Assert.Empty(ServeLab.Pipeline.ServeAnalysisPipeline.FindDisputedCameras([(Wrong, 2.6), (Good, 2.0)], 1280));
        // 4K: 5 px at 3840 wide is 1.7 px at 720p.
        Assert.Empty(ServeLab.Pipeline.ServeAnalysisPipeline.FindDisputedCameras([(Wrong, 5.0), (Good, 1.0)], 3840));
    }
}
