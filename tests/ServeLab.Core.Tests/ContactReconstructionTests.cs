using ServeLab.Core.Tracking;
using ServeLab.Pipeline;

namespace ServeLab.Core.Tests;

public sealed class ContactReconstructionTests
{
    private static TrackedBallPoint P(double t, double x, double y) => new(0, t, x, y, 0.9);

    // Outgoing flight from (600, 200) at 60 fps: 6 px left and 12 px down per frame.
    private static readonly List<TrackedBallPoint> Flight = [P(1.000, 600, 200), P(1.017, 594, 212), P(1.033, 588, 224)];

    [Fact]
    public void KeepsAGenuineSlowToss()
    {
        List<TrackedBallPoint> toss = [P(0.900, 640, 150), P(0.933, 638, 160), P(0.967, 630, 175)];
        Assert.Equal(3, BallTracker.DropImplausibleTossTail(toss, Flight).Count);
    }

    [Fact]
    public void DropsAnOutgoingBallTakenForTheToss()
    {
        // The last two "toss" points sit on the backward-extrapolated flight line, moving with it (serve-067).
        List<TrackedBallPoint> toss = [P(0.850, 640, 150), P(0.967, 612, 176), P(0.983, 606, 188)];
        var kept = BallTracker.DropImplausibleTossTail(toss, Flight);
        Assert.Single(kept);
        Assert.Equal(0.850, kept[0].TimestampSeconds);
    }

    [Fact]
    public void DropsAFastGlitchAndItsNeighbourNearImpact()
    {
        // Last point jumps 45 px in 17 ms, faster than the served ball (serve-063); the point before it is within
        // 120 ms of the flight and goes too, so nothing brackets the impact.
        List<TrackedBallPoint> toss = [P(0.700, 640, 140), P(0.950, 593, 137), P(0.967, 614, 181)];
        var kept = BallTracker.DropImplausibleTossTail(toss, Flight);
        Assert.Single(kept);
        Assert.Equal(0.700, kept[0].TimestampSeconds);
    }

    [Fact]
    public void DropsAStillPointFarFromTheFlightStart()
    {
        // A still ball 125 px below where the flight came from (serve-055).
        List<TrackedBallPoint> toss = [P(0.950, 643, 330), P(0.967, 644, 330)];
        Assert.Empty(BallTracker.DropImplausibleTossTail(toss, Flight));
    }

    [Fact]
    public void SeedHeightLeavesOutUnreliableHeights()
    {
        static ServeMeasurement S(double h, bool unreliable) => new(
            new DetectedServe(0, 1, 2, CourtEnd.Near, ServeNumber.First, 0.9), 150, -2, 1000, h, 5, 1, ServeResult.In, 0.9, 1,
            SpeedErrorBarKmh: 3, TopspinRpm: 1000, ContactHeightUnreliable: unreliable, ContactHeightNote: unreliable ? "x" : null);

        var seed = ServeSetSeeds.Seed("All", [S(2.6, false), S(2.7, false), S(1.8, true)])!;
        Assert.Equal(2.65, seed.ContactHeightM!.Value, 3);
        Assert.Equal(1, seed.UnreliableHeightCount);

        var none = ServeSetSeeds.Seed("All", [S(1.8, true), S(1.9, true)])!;
        Assert.Null(none.ContactHeightM);
        Assert.Equal(2, none.UnreliableHeightCount);
    }
}
