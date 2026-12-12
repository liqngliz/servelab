using ServeLab.Core.Audio;
using ServeLab.Core.Detection;

namespace ServeLab.Core.Tests;

public sealed class ServeCandidateScorerTests
{
    private const int W = 1280;
    private const int H = 720;

    [Fact]
    public void ProposeAndConfirm_NearServeWithVerticalToss_ConfirmsNearAndRejectsAbortedToss()
    {
        // Build 5 fps poses for 10 s: serve at t=2.0 s, aborted toss at t=6.5 s (no outgoing ball).
        var poses = new List<FramePose>();
        for (var i = 0; i <= 50; i++)
        {
            var t = i * 0.2;
            var raised = Math.Abs(t - 2.0) <= 0.25 || Math.Abs(t - 6.5) <= 0.25;
            poses.Add(new FramePose(i, t, W, H, [MakeNearPerson(x: 780, y: 460, height: 220, armRaised: raised)]));
        }

        var onsets = new List<AudioOnset> { new(2.05, 0.35, 18.0, 6.0) };
        var cuts = Array.Empty<EditCut>();

        var cands = ServeCandidateScorer.ProposeCandidates(poses, cuts, onsets, durationSeconds: 10.0);
        Assert.True(cands.Count >= 2);

        // Candidate 0 (real serve): vertical toss then fast decelerating ball toward net.
        var serveBalls = new List<BallPoint>
        {
            new(0, 1.70, 798, 90, 0.9),
            new(1, 1.80, 797, 120, 0.9),
            new(2, 1.90, 796, 155, 0.9),
            new(3, 2.00, 795, 180, 0.95), // contact
            new(4, 2.033, 745, 210, 0.95),
            new(5, 2.067, 702, 234, 0.95),
            new(6, 2.100, 668, 252, 0.95),
            new(7, 2.133, 642, 266, 0.95),
            new(8, 2.167, 622, 276, 0.95),
            new(9, 2.200, 608, 283, 0.95),
        };

        var cand0 = cands.First(c => Math.Abs(c.ApproxContactSeconds - 2.0) < 0.5);
        var confirmed0 = ServeCandidateScorer.ConfirmCandidate(cand0, serveBalls, poses, onsets, W, H, 10.0);
        Assert.NotNull(confirmed0);
        Assert.Equal(DetectedCourtEnd.Near, confirmed0!.ServerEnd);
        Assert.InRange(Math.Abs(confirmed0.ContactSeconds - 2.0), 0.0, 0.05);

        // Candidate 1 (aborted toss): ball goes up and falls straight down slowly at same X, no audio pop.
        var abortedBalls = new List<BallPoint>
        {
            new(0, 6.20, 795, 200, 0.9),
            new(1, 6.30, 796, 140, 0.9),
            new(2, 6.40, 796, 130, 0.9),
            new(3, 6.50, 795, 160, 0.9),
            new(4, 6.60, 795, 210, 0.9),
        };
        var cand1 = cands.First(c => Math.Abs(c.ApproxContactSeconds - 6.5) < 0.5);
        var confirmed1 = ServeCandidateScorer.ConfirmCandidate(cand1, abortedBalls, poses, onsets, W, H, 10.0);
        Assert.Null(confirmed1);
    }

    [Fact]
    public void ProposeAndConfirm_FarServeAfterCut_ConfirmsFarEvenWithoutFarPose()
    {
        // Only near receiver visible (arms down); cut at 10.0 s; far serve contact at 11.2 s; audio at 11.30 s.
        var poses = new List<FramePose>();
        for (var i = 0; i <= 80; i++)
        {
            var t = i * 0.2;
            poses.Add(new FramePose(i, t, W, H, [MakeNearPerson(x: 640, y: 450, height: 180, armRaised: false)]));
        }

        var cuts = new List<EditCut> { new(50, 10.0, 0.45) };
        var onsets = new List<AudioOnset> { new(11.30, 0.15, 7.2, 3.5) };

        var cands = ServeCandidateScorer.ProposeCandidates(poses, cuts, onsets, durationSeconds: 16.0);
        var farCand = Assert.Single(cands, c => c.ApproxContactSeconds >= 10.0);

        // Vertical far toss around x=628 then accelerating incoming ball toward near court.
        var farBalls = new List<BallPoint>
        {
            new(0, 10.90, 628, 208, 0.8),
            new(1, 11.00, 629, 215, 0.8),
            new(2, 11.10, 628, 224, 0.8),
            new(3, 11.20, 628, 236, 0.85), // contact
            new(4, 11.233, 622, 241, 0.85),
            new(5, 11.267, 615, 247, 0.85),
            new(6, 11.300, 606, 255, 0.85),
            new(7, 11.333, 594, 266, 0.85),
            new(8, 11.367, 579, 281, 0.85),
            new(9, 11.400, 560, 300, 0.85),
            new(10, 11.433, 536, 324, 0.85),
        };

        var confirmed = ServeCandidateScorer.ConfirmCandidate(farCand, farBalls, poses, onsets, W, H, 16.0);
        Assert.NotNull(confirmed);
        Assert.Equal(DetectedCourtEnd.Far, confirmed!.ServerEnd);
        Assert.InRange(Math.Abs(confirmed.ContactSeconds - 11.20), 0.0, 0.05);
        Assert.True(confirmed.StartSeconds >= 10.0); // never crosses edit cut
    }

    [Fact]
    public void FinalizeServes_AssignsSecondServeAfterFaultAndSuppressesRallyFollowUp()
    {
        var cuts = new List<EditCut>
        {
            new(25, 5.0, 0.4),
            new(70, 14.0, 0.4),
        };
        var audioOnsets = new List<AudioOnset>
        {
            new(2.0, 0.4, 15.0, 5.0),
            new(6.2, 0.4, 15.0, 5.0),
            new(7.4, 0.3, 10.0, 4.0),
            new(8.8, 0.3, 10.0, 4.0),
            new(10.0, 0.3, 10.0, 4.0),
            new(15.2, 0.4, 15.0, 5.0),
        };

        var confirmed = new List<ConfirmedServeCandidate>
        {
            // 1st serve fault (near, deuce side x=0.58, no rally)
            new(0.4, 2.0, 3.5, DetectedCourtEnd.Near, 0.58, HasFollowingRally: false, Confidence: 0.85, 0.05, true, true),
            // 2nd serve after cut (same near end, same deuce side x=0.59, followed by rally)
            new(5.0, 6.2, 7.7, DetectedCourtEnd.Near, 0.59, HasFollowingRally: true, Confidence: 0.85, 0.05, true, true),
            // Spurious mid-rally shot at t=10.0 (no cut since 6.2, bridged by rally hits, low confidence)
            new(8.4, 10.0, 11.5, DetectedCourtEnd.Near, 0.45, HasFollowingRally: false, Confidence: 0.50, 0.05, false, false),
            // Next point 1st serve after cut at 14.0 (switched to ad side x=0.40)
            new(14.0, 15.2, 16.7, DetectedCourtEnd.Near, 0.40, HasFollowingRally: true, Confidence: 0.85, 0.05, true, true),
        };

        var serves = ServeCandidateScorer.FinalizeServes(confirmed, cuts, audioOnsets, durationSeconds: 20.0);
        Assert.Equal(3, serves.Count);
        Assert.Equal(DetectedServeNumber.First, serves[0].ServeNumber);
        Assert.Equal(DetectedServeNumber.Second, serves[1].ServeNumber);
        Assert.Equal(DetectedServeNumber.First, serves[2].ServeNumber);
    }

    [Fact]
    public void ConfirmCandidate_RecedingNearDownTheTServe_ConfirmedWithoutAudioAndAdjacentCourtBallIgnored()
    {
        var poses = new List<FramePose>();
        for (var i = 0; i <= 25; i++)
        {
            var t = i * 0.2;
            var raised = Math.Abs(t - 1.8) <= 0.4;
            poses.Add(new FramePose(i, t, W, H, [MakeNearPerson(x: 680, y: 470, height: 220, armRaised: raised)]));
        }

        // Adjacent-court ball rolling on far right edge (x=1040) before real receding down-the-T serve (x=638..627).
        var balls = new List<BallPoint>
        {
            new(0, 1.50, 1040, 250, 0.8),
            new(1, 1.55, 1030, 260, 0.8),
            new(2, 1.60, 1020, 270, 0.8),
            new(3, 1.65, 1010, 278, 0.8),
            // Real receding near down-the-T serve (decelerates as it moves away down the court)
            new(4, 2.00, 638, 162, 0.9),
            new(5, 2.04, 634, 194, 0.9),
            new(6, 2.08, 631, 218, 0.9),
            new(7, 2.12, 629, 236, 0.9),
            new(8, 2.16, 628, 250, 0.9),
            new(9, 2.20, 627, 262, 0.9),
            new(10, 2.24, 627, 272, 0.9),
        };

        var cand = new ServeCandidateWindow(1.8, 0.8, 3.2, 0.0, 5.0, DetectedCourtEnd.Near, 0.8, "pose-near");
        var confirmed = ServeCandidateScorer.ConfirmCandidate(cand, balls, poses, [], W, H, 5.0);
        Assert.NotNull(confirmed);
        Assert.Equal(DetectedCourtEnd.Near, confirmed!.ServerEnd);
        Assert.True(confirmed.HasPoseSupport);
        Assert.InRange(confirmed.ContactSeconds, 1.80, 2.05);
        Assert.False(ServeCandidateScorer.HasOpponentOnCourt(poses));
    }

    [Fact]
    public void FinalizeServes_SingleFarServeClipWithoutVisibleFarPlayer_PreservesServe()
    {
        var singleFar = new ConfirmedServeCandidate(
            StartSeconds: 0.0,
            ContactSeconds: 0.95,
            EndSeconds: 2.13,
            ServerEnd: DetectedCourtEnd.Far,
            ServerXNorm: 0.49,
            HasFollowingRally: false,
            Confidence: 0.85,
            VisualToAudioDeltaSeconds: 0.12,
            HasVisualContactKink: true,
            HasPoseSupport: false);

        var serves = ServeCandidateScorer.FinalizeServes([singleFar], [], [new(1.07, 0.2, 6.6, 3.0)], 2.13, hasOpponentOnCourt: false);
        var kept = Assert.Single(serves);
        Assert.Equal(DetectedCourtEnd.Far, kept.ServerEnd);
    }

    private static PersonPose MakeNearPerson(double x, double y, double height, bool armRaised)
    {
        var kps = new PoseKeypoint[CocoKeypoint.Count];
        kps[CocoKeypoint.Nose] = new(x, y - height * 0.40, 0.8);
        kps[CocoKeypoint.LeftShoulder] = new(x - 25, y - height * 0.28, 0.85);
        kps[CocoKeypoint.RightShoulder] = new(x + 25, y - height * 0.28, 0.85);
        kps[CocoKeypoint.RightWrist] = armRaised
            ? new(x + 20, y - height * 0.62, 0.8)
            : new(x + 25, y + height * 0.02, 0.8);
        kps[CocoKeypoint.RightAnkle] = new(x + 15, y + height * 0.48, 0.8);
        return new PersonPose(0.8, x - 50, y - height * 0.5, 100, height, kps);
    }

    [Fact]
    public void FinalizeServes_PracticeSet_KeepsServesSecondsApartDespiteOtherCourtsAndRallyHits()
    {
        // Two near serves 3.5 s apart, no edit cut, ball sounds in between (other courts): match mode reads the
        // second as a rally shot; a practice set keeps both.
        var first = new ConfirmedServeCandidate(7.2, 8.75, 10.2, DetectedCourtEnd.Near, 0.5, HasFollowingRally: true, 0.97, null, false, true);
        var second = new ConfirmedServeCandidate(10.7, 12.27, 13.4, DetectedCourtEnd.Near, 0.5, HasFollowingRally: false, 0.90, null, false, true);
        AudioOnset[] onsets = [new(8.75, 0.3, 8.0, 3.0), new(9.6, 0.2, 5.0, 3.0), new(10.9, 0.2, 5.0, 3.0), new(12.27, 0.3, 8.0, 3.0)];

        var match = ServeCandidateScorer.FinalizeServes([first, second], [], onsets, 13.4, hasOpponentOnCourt: true);
        var practice = ServeCandidateScorer.FinalizeServes([first, second], [], onsets, 13.4, hasOpponentOnCourt: true, practiceSet: true);

        Assert.Single(match);
        Assert.Equal(2, practice.Count);
    }
}
