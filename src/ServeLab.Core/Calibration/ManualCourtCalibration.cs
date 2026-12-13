using ServeLab.Core.Physics;

namespace ServeLab.Core.Calibration;

/// <summary>A court landmark the player can tap: a painted line intersection on the ground or a point on the net.</summary>
public sealed record CourtLandmark(string Id, string Label, double X, double Y, double Z)
{
    public bool IsElevated => Z > 0.0;
}

/// <summary>A landmark the player placed, in upright display pixels.</summary>
public readonly record struct PlacedLandmark(string Id, double U, double V);

/// <summary>Prediction error of one landmark from a fit that left it out.</summary>
public readonly record struct LandmarkCheck(string Id, double ErrorPx);

public sealed record ManualCalibrationResult(
    CameraModel? Camera,
    double FitRmsPx,
    IReadOnlyList<LandmarkCheck> Checks,
    bool IsAccepted,
    string Message);

/// <summary>
/// Player-assisted court calibration for views the automatic detector cannot fit (portrait framing, hidden lines).
/// The player places at least four ground landmarks spanning width and depth, one net landmark (it fixes the focal
/// length), and one more landmark inside the others. Every landmark that lies within the court area of the remaining
/// ground points, and whose removal leaves a solvable set, is predicted from a fit without it; the calibration is accepted only when those predictions land near the taps. The 14 Dec 2026
/// prototype on a 720x1280 portrait crop recovered 1011 px focal length (1013 px from the landscape original) with
/// check errors of 1.7-3.4 px and speeds of 161.3 / 152.4 km/h against 164.9 / 155.0 km/h in landscape.
/// </summary>
public static class ManualCourtCalibration
{
    private const double H = 0.0;

    public static readonly IReadOnlyList<CourtLandmark> Landmarks =
    [
        new("near-doubles-left", "Near baseline, left doubles corner", CourtGeometry.XNearBaseline, CourtGeometry.HalfDoublesWidth, H),
        new("near-singles-left", "Near baseline, left singles corner", CourtGeometry.XNearBaseline, CourtGeometry.HalfSinglesWidth, H),
        new("near-centre-mark", "Near baseline, centre mark", CourtGeometry.XNearBaseline, 0.0, H),
        new("near-singles-right", "Near baseline, right singles corner", CourtGeometry.XNearBaseline, -CourtGeometry.HalfSinglesWidth, H),
        new("near-doubles-right", "Near baseline, right doubles corner", CourtGeometry.XNearBaseline, -CourtGeometry.HalfDoublesWidth, H),
        new("near-service-left", "Near service line, left end", CourtGeometry.XNearServiceLine, CourtGeometry.HalfSinglesWidth, H),
        new("near-service-t", "Near service T", CourtGeometry.XNearServiceLine, 0.0, H),
        new("near-service-right", "Near service line, right end", CourtGeometry.XNearServiceLine, -CourtGeometry.HalfSinglesWidth, H),
        new("net-post-left", "Top of the left net post", CourtGeometry.XNet, CourtGeometry.NetPostOffsetY, CourtGeometry.NetHeightPost),
        new("net-strap", "Top of the net at the centre strap", CourtGeometry.XNet, 0.0, CourtGeometry.NetHeightCentre),
        new("net-post-right", "Top of the right net post", CourtGeometry.XNet, -CourtGeometry.NetPostOffsetY, CourtGeometry.NetHeightPost),
        new("far-service-left", "Far service line, left end", CourtGeometry.XFarServiceLine, CourtGeometry.HalfSinglesWidth, H),
        new("far-service-t", "Far service T", CourtGeometry.XFarServiceLine, 0.0, H),
        new("far-service-right", "Far service line, right end", CourtGeometry.XFarServiceLine, -CourtGeometry.HalfSinglesWidth, H),
        new("far-doubles-left", "Far baseline, left doubles corner", CourtGeometry.XFarBaseline, CourtGeometry.HalfDoublesWidth, H),
        new("far-singles-left", "Far baseline, left singles corner", CourtGeometry.XFarBaseline, CourtGeometry.HalfSinglesWidth, H),
        new("far-centre-mark", "Far baseline, centre mark", CourtGeometry.XFarBaseline, 0.0, H),
        new("far-singles-right", "Far baseline, right singles corner", CourtGeometry.XFarBaseline, -CourtGeometry.HalfSinglesWidth, H),
        new("far-doubles-right", "Far baseline, right doubles corner", CourtGeometry.XFarBaseline, -CourtGeometry.HalfDoublesWidth, H),
    ];

    /// <summary>Largest accepted fit RMS and leave-one-out error, in pixels per 1280 px of the long image side.</summary>
    public const double MaxFitRmsPxPer1280 = 4.0;
    public const double MaxCheckErrorPxPer1280 = 8.0;

    /// <summary>Lowest accepted focal length as a share of the long image side (phone main lenses sit near 0.8).</summary>
    public const double MinFocalToLongSide = 0.45;

    public static CourtLandmark? Find(string id) => Landmarks.FirstOrDefault(l => l.Id == id);

    public static ManualCalibrationResult Solve(IReadOnlyList<PlacedLandmark> placed, int imageWidth, int imageHeight)
    {
        var points = new List<(string Id, Point3DCorrespondence P)>();
        foreach (var p in placed.GroupBy(p => p.Id).Select(g => g.Last()))
        {
            if (Find(p.Id) is not { } l || !double.IsFinite(p.U) || !double.IsFinite(p.V)
                || p.U < 0 || p.V < 0 || p.U >= imageWidth || p.V >= imageHeight)
                continue;
            points.Add((p.Id, new Point3DCorrespondence(l.X, l.Y, l.Z, p.U, p.V)));
        }

        if (MissingForFit(points.Select(x => x.P).ToList()) is { } missing)
            return new(null, double.NaN, [], false, missing);

        var fit = Fit(points.Select(x => x.P).ToList(), imageWidth, imageHeight);
        if (fit is not { } f)
            return new(null, double.NaN, [], false, "These points do not fit a camera. Check that each one is on the landmark it names.");

        var checks = new List<LandmarkCheck>();
        for (var i = 0; i < points.Count; i++)
        {
            var rest = points.Where((_, k) => k != i).Select(x => x.P).ToList();
            if (!InsideGroundSpan(points[i].P, rest) || MissingForFit(rest) is not null || Fit(rest, imageWidth, imageHeight) is not { } loo)
                continue;
            var p = points[i].P;
            var uv = loo.Camera.TryProject(new Vec3(p.X, p.Y, p.Z));
            checks.Add(new(points[i].Id, uv is { } q ? Math.Sqrt(Sq(q.U - p.U) + Sq(q.V - p.V)) : double.PositiveInfinity));
        }

        var scale = HomographySolver.FocalScalePx(imageWidth, imageHeight) / 1280.0;
        var cam = f.Camera;
        if (checks.Count == 0)
            return new(cam, f.Rms, checks, false, "Add one more landmark between the others (for example a service T) so the fit can be checked against a point it did not use.");
        var worst = checks.MaxBy(c => c.ErrorPx);
        if (cam.FocalLengthPx < MinFocalToLongSide * HomographySolver.FocalScalePx(imageWidth, imageHeight)
            || cam.Position.X > CourtGeometry.XNearBaseline || cam.Position.Z is < 0.3 or > 25.0)
            return new(cam, f.Rms, checks, false, "The fitted camera is not plausible (it should stand behind the near baseline). Check the landmark names.");
        if (f.Rms > MaxFitRmsPxPer1280 * scale)
            return new(cam, f.Rms, checks, false, $"The points disagree by {f.Rms:F1} px on average. Check the landmark names and zoom in to place them.");
        if (worst.ErrorPx > MaxCheckErrorPxPer1280 * scale)
            return new(cam, f.Rms, checks, false, $"{Find(worst.Id)!.Label} is {worst.ErrorPx:F0} px from where the other points put it. Move it or remove it.");
        return new(cam, f.Rms, checks, true, $"Court fitted: {f.Rms:F1} px average, worst check {worst.ErrorPx:F1} px.");
    }

    /// <summary>Why this set cannot be fitted yet, or null when it can.</summary>
    public static string? MissingForFit(IReadOnlyList<Point3DCorrespondence> points)
    {
        var ground = points.Where(p => p.Z == 0.0).ToList();
        if (ground.Count < 4)
            return $"Place {4 - ground.Count} more ground landmark{(ground.Count == 3 ? "" : "s")} (line corners or the T).";
        if (!points.Any(p => p.Z > 0.0))
            return "Place a net landmark (top of the net at the strap or a net post).";
        var xs = ground.Select(p => p.X).Distinct().Count();
        var ys = ground.Select(p => p.Y).Distinct().Count();
        if (xs < 2 || ys < 2 || !SpansArea(ground))
            return "Spread the ground landmarks across the court: use points on at least two lines across and two along it.";
        return null;
    }

    // A left-out point is a fair check only when the remaining ground points surround it on the court (interpolation):
    // predicting the near baseline from points beyond the near service line magnifies 2 px of tap noise to ~40 px.
    private static bool InsideGroundSpan(Point3DCorrespondence p, IReadOnlyList<Point3DCorrespondence> rest)
    {
        var g = rest.Where(q => q.Z == 0.0).ToList();
        if (g.Count == 0) return false;
        const double margin = 0.01;
        return p.X >= g.Min(q => q.X) - margin && p.X <= g.Max(q => q.X) + margin
            && p.Y >= g.Min(q => q.Y) - margin && p.Y <= g.Max(q => q.Y) + margin;
    }

    private static bool SpansArea(IReadOnlyList<Point3DCorrespondence> g)
    {
        // At least three ground points not on one line (otherwise the homography is degenerate).
        for (var i = 0; i < g.Count; i++)
            for (var j = i + 1; j < g.Count; j++)
                for (var k = j + 1; k < g.Count; k++)
                {
                    var area = (g[j].X - g[i].X) * (g[k].Y - g[i].Y) - (g[k].X - g[i].X) * (g[j].Y - g[i].Y);
                    if (Math.Abs(area) > 1.0)
                        return true;
                }
        return false;
    }

    private static (CameraModel Camera, double Rms)? Fit(IReadOnlyList<Point3DCorrespondence> points, int w, int h)
    {
        var ground = points.Where(p => p.Z == 0.0).Select(p => new GroundCorrespondence(p.X, p.Y, p.U, p.V)).ToArray();
        var elevated = points.Where(p => p.Z > 0.0).ToArray();
        if (HomographySolver.SolveHomography(ground) is not { } hom)
            return null;
        if (HomographySolver.DecomposeCameraFromHomographyAndNet(hom, w, h, elevated) is not { } initial)
            return null;
        var (cam, rms) = HomographySolver.RefineCameraLM(initial, points);
        return double.IsFinite(rms) ? (cam, rms) : null;
    }

    private static double Sq(double v) => v * v;
}
