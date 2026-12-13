using ServeLab.Core.Analysis;
using ServeLab.Core.Detection;
using ServeLab.Core.Physics;
using ServeLab.Pipeline;

namespace ServeLab.Core.Tests;

/// <summary>Fits on a solver bound and spin the video does not pin down (review of 13 Dec 2026, finding 1).</summary>
public sealed class FitLimitTests
{
    private static ServeMeasurement Serve(double speed, double? topspin = 1000, string? notMeasured = null) =>
        new(
            Serve: new DetectedServe(0, 1, 2, CourtEnd.Near, ServeNumber.First, 0.9),
            SpeedKmh: speed,
            LaunchAngleDeg: -2.0,
            SpinRpm: topspin,
            ContactHeightM: 2.6,
            BounceFromNetM: 5.0,
            BounceFromCentreM: 1.0,
            Result: ServeResult.In,
            TrackingCoverage: 0.9,
            CalibrationResidualPx: 1.0,
            SpeedErrorBarKmh: 3.0,
            LaunchAngleErrorBarDeg: 0.3,
            SpinErrorBarRpm: topspin.HasValue ? 300 : null,
            TopspinRpm: topspin,
            SidespinRpm: topspin.HasValue ? -200 : null,
            NotMeasuredReason: notMeasured);

    [Theory]
    [InlineData(ServePhysicsFitter.MinLaunchSpeedKmh)]
    [InlineData(ServePhysicsFitter.MaxLaunchSpeedKmh)]
    public void IsMeasured_RejectsBothSpeedBounds(double kmh) =>
        Assert.False(ServeSetSeeds.IsMeasured(Serve(kmh)));

    [Fact]
    public void IsMeasured_RejectsAStatedReason() =>
        Assert.False(ServeSetSeeds.IsMeasured(Serve(150, notMeasured: "fit stopped at the lowest speed it allows")));

    [Fact]
    public void SingleServeAtLowerBound_NeverSeedsTheLab()
    {
        var result = new VideoAnalysisResult(new VideoMetadata("test", 1280, 720, 59, 3, "h264", 0, 0, 0, true), [], [Serve(ServePhysicsFitter.MinLaunchSpeedKmh)]);
        Assert.Empty(ServeSetSeeds.FromResult(result));
    }

    [Fact]
    public void RoughSpin_IsNotAppliedAndKeepsTheUsersSpin()
    {
        var seed = ServeSetSeeds.Seed("Your serves", [Serve(150), Serve(155)], spinRough: true)!;
        Assert.Null(seed.TopspinRpm);
        Assert.Null(seed.TotalSpinRpm);

        var mine = ServeLabState.Default with { SpinRpm = 2400, SpinTiltDeg = 30 };
        var applied = seed.ApplyTo(mine);
        Assert.Equal(2400, applied.SpinRpm);
        Assert.Equal(30, applied.SpinTiltDeg);
        Assert.Equal(152.5, applied.SpeedKmh, 6);
    }

    [Fact]
    public void UnmeasuredSpin_KeepsSpeedAndLeavesSpinOut()
    {
        var seed = ServeSetSeeds.Seed("Your serves", [Serve(150, topspin: null), Serve(154, topspin: 1200)])!;
        Assert.Equal(2, seed.ServeCount);
        Assert.Equal(1200, seed.TopspinRpm);
        Assert.Equal(152, seed.SpeedKmh, 6);
    }

    [Fact]
    public void SessionSpinStats_UseOnlyMeasuredSpin()
    {
        static AnalyzedServeSample S(double top, bool measured) => new(
            DetectedServeNumber.Unknown, 150, 4, -3, 0.3, top, 0, 300, 2.6, 5, 0, true, false, "in", true, SpinMeasured: measured);

        var summary = SessionAnalyzer.Summarize("All", [S(1000, true), S(1400, true), S(4500, false)]);
        Assert.Equal(1200, summary.MeanTopspinRpm, 6);
        Assert.Equal(1400, summary.MaxObservedTopspinRpm, 6);
    }

    [Fact]
    public void TotalSpinSigma_PriorOnlyMeansNoDataAndTightMeansData()
    {
        var diag = new double[10];
        var priorOnly = new double[10, 10];
        priorOnly[3, 3] = 950.0 * 950.0;
        priorOnly[4, 4] = 1800.0 * 1800.0;
        var (sigPrior, fracPrior) = ServePhysicsFitter.TotalSpinSigma(900, 0, priorOnly, diag, 1.0);
        Assert.Equal(950.0, sigPrior, 6);
        Assert.Equal(0.0, fracPrior, 6);

        var tight = new double[10, 10];
        tight[3, 3] = 100.0 * 100.0;
        tight[4, 4] = 100.0 * 100.0;
        var (sigTight, fracTight) = ServePhysicsFitter.TotalSpinSigma(900, 0, tight, diag, 4.0);
        Assert.Equal(200.0, sigTight, 6);   // sqrt(chi2 scale 4) x 100
        Assert.True(fracTight > 0.98);
    }

    [Fact]
    public void TotalSpinSigma_UsesBothComponentsAndTheirCovariance()
    {
        var diag = new double[10];
        var cov = new double[10, 10];
        cov[3, 3] = 300.0 * 300.0;
        cov[4, 4] = 300.0 * 300.0;
        cov[3, 4] = cov[4, 3] = 0.9 * 300.0 * 300.0;
        // Spin direction (1, 1)/sqrt 2: variance = 0.5 (s^2 + s^2 + 2 rho s^2) = 1.9 s^2.
        var (sig, _) = ServePhysicsFitter.TotalSpinSigma(1000, 1000, cov, diag, 1.0);
        Assert.Equal(300.0 * Math.Sqrt(1.9), sig, 6);
    }

    [Fact]
    public void SpinMeasured_FalseOnALimitOrWithoutData()
    {
        var ok = Fit() with { SpinDataFraction = 0.8 };
        Assert.True(ok.SpinMeasured);
        Assert.False((ok with { SpinAtLimit = true }).SpinMeasured);
        Assert.False((ok with { SpeedAtLimit = true }).SpinMeasured);
        Assert.False((ok with { SpinDataFraction = 0.3 }).SpinMeasured);
    }

    private static ServeFitResult Fit() => new(
        IsValid: true, Converged: true, SpeedKmh: 150, SpeedSigmaKmh: 4, LaunchAngleDeg: -3, LaunchAngleSigmaDeg: 0.3, AzimuthDeg: 0,
        TopspinRpm: 1000, SidespinRpm: 0, TotalSpinRpm: 1000, SpinSigmaRpm: 300, ContactHeightM: 2.6, ContactHeightSigmaM: 0.1,
        ContactWorld: default, ContactTimeSeconds: 1, ReadoutTimeSeconds: 0.01, BounceTimeSeconds: 1.5, BounceWorld: null,
        BounceFromNetM: 5, BounceFromCentreM: 1, NetClearanceM: 0.3, IsNetFault: false, IsIn: true, CallDetail: "T",
        ReprojectionRmsPx: 1, InlierCount: 20, Iterations: 10, FittedPathWorld: []);
}

public sealed class CameraDistanceTests
{
    [Theory]
    [InlineData(-6.4, false)]
    [InlineData(-5.9, false)]
    [InlineData(-4.5, false)]
    [InlineData(-3.0, true)]
    [InlineData(-1.0, true)]
    public void IsCameraTooClose_UsesTheTestedMinimum(double cameraX, bool tooClose) =>
        Assert.Equal(tooClose, ServeLab.Core.Analysis.QualityScorer.IsCameraTooClose(cameraX));

    [Fact]
    public void QualityScore_FlagsACloseCamera()
    {
        var cam = ServeLab.Core.Calibration.CameraModel.FromLookAt(1920, 1080, 1700, new(-2.5, -0.5, 1.6), new(12, 0, 0));
        var q = ServeLab.Core.Analysis.QualityScorer.Score(new(1920, 1080, 60, cam, 1.0, false, 0.9, 0.5, 0.5, 300));
        Assert.Contains(q.Limitations, l => l.Contains("untested"));
        Assert.Contains(ServeLab.Core.Analysis.QualityScorer.CameraDistanceTip, q.FilmingTips);
    }

    [Theory]
    [InlineData(1.2, false)]
    [InlineData(1.52, false)]
    [InlineData(1.1, true)]
    public void QualityScore_SupportsCameraHeightFrom1Point2Metres(double heightM, bool flagged)
    {
        var cam = ServeLab.Core.Calibration.CameraModel.FromLookAt(1920, 1080, 1700, new(-6.0, -0.5, heightM), new(12, 0, 0));
        var q = ServeLab.Core.Analysis.QualityScorer.Score(new(1920, 1080, 60, cam, 1.0, false, 0.9, 0.5, 0.5, 300));
        Assert.Equal(flagged, q.FilmingTips.Contains(ServeLab.Core.Analysis.QualityScorer.CameraHeightTip));
    }

    [Theory]
    [InlineData(1280, 720, 1280)]
    [InlineData(720, 1280, 1280)]
    public void FocalScale_IsTheLongSide(int w, int h, int expected) =>
        Assert.Equal(expected, ServeLab.Core.Calibration.HomographySolver.FocalScalePx(w, h));

    [Theory]
    [InlineData(1280, 720, 0, 1280, 720, false)]   // landscape
    [InlineData(720, 1280, 0, 720, 1280, true)]    // portrait stored upright
    [InlineData(1280, 720, 90, 720, 1280, true)]   // phone portrait: stored sideways, display matrix 90
    [InlineData(1280, 720, -90, 720, 1280, true)]
    [InlineData(720, 1280, 90, 1280, 720, false)]  // the Rotated validation preset: landscape after rotation
    [InlineData(1280, 720, 180, 1280, 720, false)]
    public void VideoMetadata_DetectsOrientationFromStoredSizeAndRotation(int w, int h, int rot, int dw, int dh, bool portrait)
    {
        var m = new ServeLab.Pipeline.VideoMetadata("t", w, h, 30, 3, "h264", rot, 0, 0, true);
        Assert.Equal((dw, dh, portrait), (m.DisplayWidth, m.DisplayHeight, m.IsPortrait));
    }
}
