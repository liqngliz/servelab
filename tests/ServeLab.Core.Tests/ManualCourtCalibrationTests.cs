using ServeLab.Core.Calibration;
using ServeLab.Core.Physics;

namespace ServeLab.Core.Tests;

public sealed class ManualCourtCalibrationTests
{
    // Portrait phone 6.1 m behind the near baseline, as in the 14 Dec 2026 practice crops (true focal ~1013 px).
    private static readonly CameraModel Truth = CameraModel.FromLookAt(720, 1280, 1013, new(-6.1, -1.1, 1.52), new(14, 0.2, 0));

    private static PlacedLandmark Tap(string id, double du = 0, double dv = 0)
    {
        var l = ManualCourtCalibration.Find(id)!;
        var uv = Truth.TryProject(new Vec3(l.X, l.Y, l.Z))!.Value;
        return new(id, uv.U + du, uv.V + dv);
    }

    private static readonly string[] HandoffSet =
        ["near-centre-mark", "near-service-t", "far-doubles-left", "far-doubles-right", "net-strap", "far-service-t", "far-singles-left"];

    [Fact]
    public void ExactTaps_RecoverTheCamera()
    {
        var r = ManualCourtCalibration.Solve(HandoffSet.Select(id => Tap(id)).ToList(), 720, 1280);
        Assert.True(r.IsAccepted, r.Message);
        Assert.InRange(r.Camera!.FocalLengthPx, 1013 * 0.98, 1013 * 1.02);
        Assert.InRange(r.Camera.Position.X, -6.3, -5.9);
        Assert.InRange(r.Camera.Position.Z, 1.42, 1.62);
        Assert.NotEmpty(r.Checks);
    }

    [Fact]
    public void TapsWithTwoPixelNoise_AreAccepted()
    {
        var noise = new (double, double)[] { (2, -1), (-1, 2), (1, 1), (-2, -1), (1, -2), (2, 2), (-1, 1) };
        var taps = HandoffSet.Select((id, i) => Tap(id, noise[i].Item1, noise[i].Item2)).ToList();
        var r = ManualCourtCalibration.Solve(taps, 720, 1280);
        Assert.True(r.IsAccepted, r.Message);
        Assert.InRange(r.Camera!.FocalLengthPx, 1013 * 0.9, 1013 * 1.1);
    }

    [Fact]
    public void AMislabelledTap_IsRejectedAndNamed()
    {
        // The far service T tapped where the far baseline centre mark is.
        var mark = Tap("far-centre-mark");
        var taps = HandoffSet.Select(id => id == "far-service-t" ? new PlacedLandmark(id, mark.U, mark.V) : Tap(id)).ToList();
        var r = ManualCourtCalibration.Solve(taps, 720, 1280);
        Assert.False(r.IsAccepted);
    }

    [Fact]
    public void WithoutANetPoint_AsksForOne()
    {
        var r = ManualCourtCalibration.Solve(HandoffSet.Where(id => id != "net-strap").Select(id => Tap(id)).ToList(), 720, 1280);
        Assert.False(r.IsAccepted);
        Assert.Null(r.Camera);
        Assert.Contains("net", r.Message);
    }

    [Fact]
    public void FiveLandmarks_FitButAskForACheckPoint()
    {
        var five = new[] { "near-centre-mark", "near-service-t", "far-doubles-left", "far-doubles-right", "net-strap" };
        var r = ManualCourtCalibration.Solve(five.Select(id => Tap(id)).ToList(), 720, 1280);
        Assert.False(r.IsAccepted);
        Assert.Contains("one more", r.Message);
    }

    [Fact]
    public void GroundPointsOnOneLine_AreRefused()
    {
        var line = new[] { "far-doubles-left", "far-singles-left", "far-centre-mark", "far-doubles-right", "net-strap" };
        var r = ManualCourtCalibration.Solve(line.Select(id => Tap(id)).ToList(), 720, 1280);
        Assert.False(r.IsAccepted);
        Assert.Contains("Spread", r.Message);
    }

    [Fact]
    public void HandoffTapsOnThePortraitCrop_FitThePhoneLens()
    {
        // Taps read from the 720x1280 portrait crop of practice serve 05 (serve-app-handoff/portrait-check CSV);
        // the landscape original calibrates to 1013-1014 px.
        var taps = new List<PlacedLandmark>
        {
            new("near-centre-mark", 177, 779), new("near-service-t", 260, 663), new("far-doubles-left", 131, 579.5),
            new("far-doubles-right", 502, 580.5), new("net-strap", 293, 563), new("far-service-t", 310, 593),
            new("near-service-right", 617, 664),
        };
        var r = ManualCourtCalibration.Solve(taps, 720, 1280);
        Assert.True(r.IsAccepted, r.Message);
        Assert.InRange(r.Camera!.FocalLengthPx, 950, 1080);
    }
}
