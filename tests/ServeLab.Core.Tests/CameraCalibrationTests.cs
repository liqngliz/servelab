using ServeLab.Core.Calibration;
using ServeLab.Core.Physics;

namespace ServeLab.Core.Tests;

public sealed class CameraCalibrationTests
{
    [Theory]
    [InlineData(-4.0, 0.8, 1.3, 12.0, 0.0, 0.6, 0.02)]    // Fence-height slightly off-centre
    [InlineData(-1.5, -0.5, 1.5, 11.885, 0.0, 0.5, 0.0)]  // Low behind baseline (practice style)
    [InlineData(-7.0, 0.0, 4.2, 11.885, 0.0, 0.3, -0.01)] // Dead-centre elevated (d1-match style)
    public void HomographyAndNetDecomposition_SyntheticCameras_RecoversExact3DPoseAndFocalLength(
        double cx, double cy, double cz,
        double lx, double ly, double lz,
        double rollRad)
    {
        const int w = 1280;
        const int h = 720;
        var trueF = (w * 0.5) / Math.Tan(37.5 * PhysicsConstants.DegToRad);
        var trueCam = CameraModel.FromLookAt(w, h, trueF, new Vec3(cx, cy, cz), new Vec3(lx, ly, lz), rollRad);

        // Project all 14 ITF ground keypoints + 5 net-tape points (with small realistic 0.5 px noise).
        var rng = new Random(1234);
        var groundPairs = new List<GroundCorrespondence>();
        var all3DPoints = new List<Point3DCorrespondence>();

        foreach (var kp in CourtGeometry.GroundKeypoints)
        {
            var p = trueCam.Project(new Vec3(kp.X, kp.Y, 0.0));
            var nu = p.U + (rng.NextDouble() - 0.5) * 0.6;
            var nv = p.V + (rng.NextDouble() - 0.5) * 0.6;
            groundPairs.Add(new GroundCorrespondence(kp.X, kp.Y, nu, nv));
            all3DPoints.Add(new Point3DCorrespondence(kp.X, kp.Y, 0.0, nu, nv));
        }

        var netPoints = new List<Point3DCorrespondence>();
        foreach (var y in new[] { -6.399, -4.115, 0.0, 4.115, 6.399 })
        {
            var z = CourtGeometry.NetHeightAtY(y);
            var p = trueCam.Project(new Vec3(CourtGeometry.XNet, y, z));
            var nu = p.U + (rng.NextDouble() - 0.5) * 0.6;
            var nv = p.V + (rng.NextDouble() - 0.5) * 0.6;
            var pt = new Point3DCorrespondence(CourtGeometry.XNet, y, z, nu, nv, Weight: 1.5);
            netPoints.Add(pt);
            all3DPoints.Add(pt);
        }

        var H = HomographySolver.SolveHomography(groundPairs);
        Assert.NotNull(H);

        var initCam = HomographySolver.DecomposeCameraFromHomographyAndNet(H!, w, h, netPoints);
        Assert.NotNull(initCam);

        var (refinedCam, rmsPx) = HomographySolver.RefineCameraLM(initCam!, all3DPoints);

        Assert.True(rmsPx < 0.8, $"Reprojection RMS too high: {rmsPx:F3} px");
        Assert.InRange(Math.Abs(refinedCam.FocalLengthPx - trueF) / trueF, 0.0, 0.03);
        Assert.InRange(Math.Abs(refinedCam.Position.X - cx), 0.0, 0.25);
        Assert.InRange(Math.Abs(refinedCam.Position.Y - cy), 0.0, 0.15);
        Assert.InRange(Math.Abs(refinedCam.Position.Z - cz), 0.0, 0.10);

        // Verify ground unprojection round-trips a far service box bounce within 3 cm.
        var bounceTrue = new Vec3(16.5, -2.1, 0.0);
        var bouncePx = trueCam.Project(bounceTrue);
        var unproj = refinedCam.UnprojectToPlaneZ(bouncePx.U, bouncePx.V, 0.0);
        Assert.NotNull(unproj);
        Assert.True((unproj!.Value - bounceTrue).Length() < 0.05);
    }

    [Fact]
    public void CameraModel_RadialDistortionRoundTrip_UnprojectsAccurately()
    {
        var cam = CameraModel.FromLookAt(1280, 720, 820.0, new Vec3(-3.0, 0.5, 1.6), new Vec3(11.885, 0.0, 0.5), radialK1: -0.08);
        var target = new Vec3(17.5, 3.2, 0.0);
        var px = cam.Project(target);
        var recovered = cam.UnprojectToPlaneZ(px.U, px.V, 0.0);

        Assert.NotNull(recovered);
        Assert.True((recovered!.Value - target).Length() < 1e-4);
    }

    [Theory]
    [InlineData(-4.0, 0.8, 1.8, 12.0, 0.0, 0.5, 0.015)]   // Fence-height slightly off-centre
    [InlineData(-2.2, -0.4, 1.5, 11.885, 0.0, 0.4, 0.0)]  // Low behind baseline (practice style)
    [InlineData(-7.0, 0.0, 4.2, 11.885, 0.0, 0.3, -0.01)] // Dead-centre elevated (d1-match style)
    public void CourtLineDetector_SyntheticRgbaFrame_DetectsCourtNetAnd3DCamera(
        double cx, double cy, double cz,
        double lx, double ly, double lz,
        double rollRad)
    {
        const int w = 1280;
        const int h = 720;
        var trueF = (w * 0.5) / Math.Tan(37.0 * PhysicsConstants.DegToRad);
        var trueCam = CameraModel.FromLookAt(w, h, trueF, new Vec3(cx, cy, cz), new Vec3(lx, ly, lz), rollRad);

        var rgba = RenderSyntheticCourtFrame(trueCam);
        var result = CourtLineDetector.DetectCourt(rgba, w, h);

        Assert.True(result.IsValid, "Court detection failed on clean synthetic court.");
        Assert.NotNull(result.Camera);
        Assert.True(result.DetectedGroundLines >= 7, $"Expected >=7 lines, got {result.DetectedGroundLines}");
        Assert.True(result.NetInlierCount >= 6, $"Expected >=6 net inliers, got {result.NetInlierCount}");
        Assert.True(result.GroundResidualPx < 2.2, $"Ground residual too high: {result.GroundResidualPx:F2} px");
        Assert.True((result.NetResidualPx ?? 99) < 3.0, $"Net residual too high: {result.NetResidualPx:F2} px");

        // Verify 3D pose & focal length recovery from pixels alone.
        var est = result.Camera!;
        Assert.InRange(Math.Abs(est.FocalLengthPx - trueF) / trueF, 0.0, 0.12);
        Assert.InRange(Math.Abs(est.Position.X - cx), 0.0, 1.2);
        Assert.InRange(Math.Abs(est.Position.Y - cy), 0.0, 0.45);
        Assert.InRange(Math.Abs(est.Position.Z - cz), 0.0, 0.35);

        // Verify fast line-following path with small camera perturbation.
        var shiftedCam = CameraModel.FromLookAt(w, h, trueF, new Vec3(cx, cy + 0.03, cz), new Vec3(lx, ly + 0.05, lz), rollRad);
        var rgbaShifted = RenderSyntheticCourtFrame(shiftedCam);
        var tracked = CourtLineDetector.DetectCourt(rgbaShifted, w, h, priorCamera: est);
        Assert.True(tracked.IsValid);
        Assert.True(tracked.UsedFastTracking);
        Assert.True(tracked.GroundResidualPx < 2.5);
    }

    [Fact]
    public void EstimateStabilizationJitter_DistinguishesStaticAndJitteringCameras()
    {
        const int w = 1280;
        const int h = 720;
        var baseCam = CameraModel.FromLookAt(w, h, 900.0, new Vec3(-4.0, 0.0, 2.0), new Vec3(11.885, 0.0, 0.5));

        var staticSeq = Enumerable.Range(0, 6)
            .Select(_ => new CourtDetectionResult(baseCam, baseCam.ComputeGroundHomography(), 0.5, 0.5, 9, 20, true, true))
            .ToList();
        var (staticJitter, staticStab) = CourtLineDetector.EstimateStabilizationJitter(staticSeq);
        Assert.True(staticJitter < 0.05);
        Assert.False(staticStab);

        var jitterSeq = new List<CourtDetectionResult>();
        for (var i = 0; i < 6; i++)
        {
            var yawShift = (i % 2 == 0 ? 1 : -1) * 0.004; // ~3.6 px horizontal shift per frame
            var cam = CameraModel.FromLookAt(w, h, 900.0, new Vec3(-4.0, 0.0, 2.0), new Vec3(11.885, Math.Tan(yawShift) * 16.0, 0.5));
            jitterSeq.Add(new CourtDetectionResult(cam, cam.ComputeGroundHomography(), 0.8, 0.8, 9, 20, true, true));
        }
        var (jitterPx, isStab) = CourtLineDetector.EstimateStabilizationJitter(jitterSeq);
        Assert.True(jitterPx > 2.0, $"Expected >2 px jitter, got {jitterPx:F2}");
        Assert.True(isStab);
    }

    private static byte[] RenderSyntheticCourtFrame(CameraModel cam)
    {
        var w = cam.ImageWidth;
        var h = cam.ImageHeight;
        var rgba = new byte[w * h * 4];

        // Fill background: dark fence above horizon, green surround, blue inner court.
        for (var y = 0; y < h; y++)
        {
            for (var x = 0; x < w; x++)
            {
                var p = (y * w + x) * 4;
                var gp = cam.UnprojectToPlaneZ(x, y, 0.0);
                if (gp is { } g && g.X > -5.0 && g.X < 30.0 && Math.Abs(g.Y) < 11.0)
                {
                    var inside = g.X >= 0.0 && g.X <= CourtGeometry.XFarBaseline && Math.Abs(g.Y) <= CourtGeometry.HalfDoublesWidth;
                    rgba[p] = inside ? (byte)48 : (byte)54;
                    rgba[p + 1] = inside ? (byte)96 : (byte)112;
                    rgba[p + 2] = inside ? (byte)148 : (byte)76;
                    rgba[p + 3] = 255;
                }
                else
                {
                    rgba[p] = 44; rgba[p + 1] = 52; rgba[p + 2] = 48; rgba[p + 3] = 255;
                }
            }
        }

        // Draw crisp white painted ground lines (5-7 cm wide projected into pixels).
        foreach (var seg in CourtGeometry.GroundLines)
        {
            var steps = 400;
            for (var i = 0; i <= steps; i++)
            {
                var t = (double)i / steps;
                var wx = seg.X0 + (seg.X1 - seg.X0) * t;
                var wy = seg.Y0 + (seg.Y1 - seg.Y0) * t;
                var proj = cam.TryProject(new Vec3(wx, wy, 0.0));
                if (proj is not { } px) continue;
                var rad = wx < 6.0 ? 2 : 1;
                DrawDisc(rgba, w, h, px.U, px.V, rad, 238, 240, 236);
            }
        }

        // Draw dark net mesh + crisp white net top tape.
        for (var i = 0; i <= 300; i++)
        {
            var yw = -CourtGeometry.NetPostOffsetY + (2.0 * CourtGeometry.NetPostOffsetY) * i / 300.0;
            var zTop = CourtGeometry.NetHeightAtY(yw);
            var pBot = cam.TryProject(new Vec3(CourtGeometry.XNet, yw, 0.05));
            var pTop = cam.TryProject(new Vec3(CourtGeometry.XNet, yw, zTop));
            if (pBot is { } pb && pTop is { } pt)
            {
                var y0 = Math.Max(0, (int)Math.Round(pt.V) + 2);
                var y1 = Math.Min(h - 1, (int)Math.Round(pb.V));
                var ix = (int)Math.Round(pt.U);
                if (ix >= 0 && ix < w)
                {
                    for (var yy = y0; yy <= y1; yy++)
                    {
                        var idx = (yy * w + ix) * 4;
                        rgba[idx] = (byte)(rgba[idx] * 0.55);
                        rgba[idx + 1] = (byte)(rgba[idx + 1] * 0.55);
                        rgba[idx + 2] = (byte)(rgba[idx + 2] * 0.55);
                    }
                }
                DrawDisc(rgba, w, h, pt.U, pt.V, 1.5, 245, 245, 242);
            }
        }

        // Add synthetic top-left white scoreboard overlay (should be ignored by DefaultOverlayMasks).
        for (var y = 10; y < 80; y++)
        {
            for (var x = 10; x < 240; x++)
            {
                var p = (y * w + x) * 4;
                rgba[p] = 240; rgba[p + 1] = 240; rgba[p + 2] = 240; rgba[p + 3] = 255;
            }
        }

        return rgba;
    }

    private static void DrawDisc(byte[] rgba, int w, int h, double cx, double cy, double rad, byte r, byte g, byte b)
    {
        var ir = (int)Math.Ceiling(rad);
        var x0 = Math.Max(0, (int)Math.Floor(cx) - ir);
        var x1 = Math.Min(w - 1, (int)Math.Ceiling(cx) + ir);
        var y0 = Math.Max(0, (int)Math.Floor(cy) - ir);
        var y1 = Math.Min(h - 1, (int)Math.Ceiling(cy) + ir);
        for (var y = y0; y <= y1; y++)
        {
            for (var x = x0; x <= x1; x++)
            {
                if ((x - cx) * (x - cx) + (y - cy) * (y - cy) <= rad * rad)
                {
                    var p = (y * w + x) * 4;
                    rgba[p] = r; rgba[p + 1] = g; rgba[p + 2] = b; rgba[p + 3] = 255;
                }
            }
        }
    }
}
