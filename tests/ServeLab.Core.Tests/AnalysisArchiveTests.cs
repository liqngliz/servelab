using ServeLab.Core.Analysis;
using ServeLab.Core.Physics;
using ServeLab.Pipeline;

namespace ServeLab.Core.Tests;

public sealed class AnalysisArchiveTests
{
    private static ServeMeasurement Serve(double contact, double speed) => new(
        Serve: new DetectedServe(contact - 1, contact, contact + 1, CourtEnd.Near, ServeNumber.First, 0.9, "A"),
        SpeedKmh: speed,
        LaunchAngleDeg: -2.0,
        SpinRpm: 2000,
        ContactHeightM: 2.7,
        BounceFromNetM: 5.1,
        BounceFromCentreM: 1.0,
        Result: ServeResult.In,
        TrackingCoverage: 0.9,
        CalibrationResidualPx: 1.2,
        SpeedErrorBarKmh: 8,
        TopspinRpm: 1800,
        SidespinRpm: -600,
        FittedPathWorld: [new Vec3(0, 1, 2.7), new Vec3(5, 0.5, 1.5)],
        FlightAverageSpeedKmh: 150,
        Overlay: new ServeOverlay(1920, 1080,
            [new OverlayLine([(10.5, 20.25), (300, 400)])],
            [new OverlayPoint(contact, 900, 200)],
            [new OverlayPoint(contact, 901, 201)],
            [new OverlayCourtFrame(contact, [new OverlayLine([(1, 2), (3, 4)])])],
            new OverlayCamera(1500, -6, 1, 1.5)),
        SpinNotMeasuredReason: null);

    private static VideoAnalysisResult Result() => new(
        new VideoMetadata("clip.mov", 1920, 1080, 59.94, 42.5, "avc1", 0, 48000, 2, true),
        [Serve(3, 180).Serve, Serve(12, 170).Serve, Serve(20, 165).Serve],
        [Serve(3, 180), Serve(12, 170), Serve(20, 165)],
        SessionAnalyzer.Compute([]),
        new UploadQualityScore(72, QualityTier.Medium, false, 9.5, ["low light"], ["film at 60 fps"]));

    [Fact]
    public void RoundTripKeepsServesOverlayAndUntickedServes()
    {
        var json = AnalysisArchive.ToJson(Result(), new HashSet<int> { 0, 2 }, new DateTime(2026, 12, 18, 12, 0, 0, DateTimeKind.Utc));
        var (back, excluded) = AnalysisArchive.FromJson(json);

        Assert.Equal([1], excluded.Order());
        Assert.Equal(3, back.Measurements.Count);
        var m = back.Measurements[1];
        Assert.Equal(170, m.SpeedKmh);
        Assert.Equal(-600, m.SidespinRpm);
        Assert.Equal(ServeResult.In, m.Result);
        Assert.Equal(CourtEnd.Near, m.Serve.ServerEnd);
        Assert.Equal((10.5, 20.25), m.Overlay!.CourtLines[0].Points[0]);
        Assert.Equal(new Vec3(5, 0.5, 1.5), m.FittedPathWorld![1]);
        Assert.Equal(1080, back.Metadata.DisplayHeight);
        Assert.Equal(72, back.Quality!.Score);
        // Same seeds as the live analysis.
        Assert.Equal(ServeSetSeeds.FromResult(Result(), excluded)[0].SpeedKmh, ServeSetSeeds.FromResult(back, excluded)[0].SpeedKmh);
    }

    [Fact]
    public void RejectsOtherJson() =>
        Assert.Throws<FormatException>(() => AnalysisArchive.FromJson("{\"hello\":1}"));
}
