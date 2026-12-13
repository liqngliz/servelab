using ServeLab.Core.Physics;

namespace ServeLab.Core.Calibration;

public readonly record struct GroundCorrespondence(double X, double Y, double U, double V);

public readonly record struct Point3DCorrespondence(double X, double Y, double Z, double U, double V, double Weight = 1.0);

public readonly record struct LineSegmentCorrespondence(
    double X0,
    double Y0,
    double Z0,
    double X1,
    double Y1,
    double Z1,
    double U,
    double V,
    double Weight = 1.0);

/// <summary>
/// Pure C# homography estimation (Hartley-normalized DLT), Zhang single-view planar + net-height
/// camera decomposition, and Levenberg-Marquardt 3D camera refinement.
/// </summary>
public static class HomographySolver
{
    /// <summary>
    /// Computes 3x3 homography H (row-major, h[8] = 1) mapping ground (X, Y) -> pixel (U, V) from >= 4 pairs.
    /// </summary>
    public static double[]? SolveHomography(IReadOnlyList<GroundCorrespondence> pairs)
    {
        if (pairs.Count < 4)
            return null;

        // Hartley isotropic normalization improves conditioning on large pixel vs meter scales.
        var (tx, ty, sWorld) = ComputeNormalization(pairs.Select(p => (p.X, p.Y)));
        var (tu, tv, sImg) = ComputeNormalization(pairs.Select(p => (p.U, p.V)));
        if (sWorld <= 0 || sImg <= 0)
            return null;

        // Solve normal equations (A^T A) h = A^T b with h8 = 1 (8 unknowns).
        var ata = new double[8, 8];
        var atb = new double[8];
        var row1 = new double[8];
        var row2 = new double[8];

        foreach (var p in pairs)
        {
            var x = (p.X - tx) * sWorld;
            var y = (p.Y - ty) * sWorld;
            var u = (p.U - tu) * sImg;
            var v = (p.V - tv) * sImg;

            // u = (h0*x + h1*y + h2) / (h6*x + h7*y + 1)
            row1[0] = x; row1[1] = y; row1[2] = 1; row1[3] = 0; row1[4] = 0; row1[5] = 0; row1[6] = -u * x; row1[7] = -u * y;
            AccumulateNormalEquation(ata, atb, row1, u);

            // v = (h3*x + h4*y + h5) / (h6*x + h7*y + 1)
            row2[0] = 0; row2[1] = 0; row2[2] = 0; row2[3] = x; row2[4] = y; row2[5] = 1; row2[6] = -v * x; row2[7] = -v * y;
            AccumulateNormalEquation(ata, atb, row2, v);
        }

        var hNorm8 = SolveLinearSystem(ata, atb);
        if (hNorm8 is null)
            return null;

        var hNorm = new double[9];
        for (var i = 0; i < 8; i++) hNorm[i] = hNorm8[i];
        hNorm[8] = 1.0;

        // Denormalize: H = T_img^-1 * H_norm * T_world
        double[] tWorld =
        [
            sWorld, 0, -sWorld * tx,
            0, sWorld, -sWorld * ty,
            0, 0, 1
        ];
        var invSImg = 1.0 / sImg;
        double[] tImgInv =
        [
            invSImg, 0, tu,
            0, invSImg, tv,
            0, 0, 1
        ];

        var h = Multiply3x3(Multiply3x3(tImgInv, hNorm), tWorld);
        if (Math.Abs(h[8]) > 1e-12)
        {
            var inv = 1.0 / h[8];
            for (var i = 0; i < 9; i++)
                h[i] *= inv;
        }

        return h;
    }

    public static PixelPoint ApplyHomography(double[] h, double x, double y)
    {
        var w = h[6] * x + h[7] * y + h[8];
        if (Math.Abs(w) < 1e-12)
            return new PixelPoint(double.NaN, double.NaN);
        return new PixelPoint((h[0] * x + h[1] * y + h[2]) / w, (h[3] * x + h[4] * y + h[5]) / w);
    }

    public static (double X, double Y)? ApplyInverseHomography(double[] h, double u, double v)
    {
        var inv = Invert3x3(h);
        if (inv is null)
            return null;
        var p = ApplyHomography(inv, u, v);
        return double.IsFinite(p.U) && double.IsFinite(p.V) ? (p.U, p.V) : null;
    }

    /// <summary>
    /// Decomposes a ground-plane homography H (mapping court (X,Y,0) -> pixel (U,V)) into an initial
    /// 3D pinhole CameraModel using Zhang's equal-norm/orthogonality constraints on (r1, r2).
    /// </summary>
    public static CameraModel? DecomposeCameraFromHomography(
        double[] h,
        int imageWidth,
        int imageHeight,
        double? focalLengthHintPx = null)
    {
        var cx = imageWidth * 0.5;
        var cy = imageHeight * 0.5;

        // Shift origin to principal point: H' = T_c * H
        double h1x = h[0] - cx * h[6], h2x = h[1] - cx * h[7], h3x = h[2] - cx * h[8];
        double h1y = h[3] - cy * h[6], h2y = h[4] - cy * h[7], h3y = h[5] - cy * h[8];
        double h1z = h[6],             h2z = h[7],             h3z = h[8];

        var fScale = FocalScalePx(imageWidth, imageHeight);
        double f;
        if (focalLengthHintPx is > 100.0)
        {
            f = focalLengthHintPx.Value;
        }
        else
        {
            var f2 = EstimateFocalLengthSquared(h1x, h1y, h1z, h2x, h2y, h2z, fScale);
            if (!f2.HasValue || f2.Value <= 0)
                f = fScale * 0.85; // Fallback ~60 deg FOV across the long side before LM refinement
            else
                f = Math.Clamp(Math.Sqrt(f2.Value), fScale * 0.35, fScale * 3.0);
        }

        return DecomposeWithKnownFocalLength(h1x, h1y, h1z, h2x, h2y, h2z, h3x, h3y, h3z, f, imageWidth, imageHeight);
    }

    /// <summary>
    /// Estimates focal length jointly from the ground homography and observed 3D net-tape pixels
    /// by scanning f in [0.45*W .. 2.2*W] and taking the minimum net reprojection error.
    /// Eliminates single-view homography focal-length ambiguity on dead-centre back-view cameras.
    /// </summary>
    public static CameraModel? DecomposeCameraFromHomographyAndNet(
        double[] h,
        int imageWidth,
        int imageHeight,
        IReadOnlyList<Point3DCorrespondence> netPoints,
        IReadOnlyList<LineSegmentCorrespondence>? netLines = null)
    {
        var init = DecomposeCameraFromHomography(h, imageWidth, imageHeight);
        var lines = netLines ?? [];
        if (netPoints.Count == 0 && lines.Count == 0)
            return init;

        var cx = imageWidth * 0.5;
        var cy = imageHeight * 0.5;
        double h1x = h[0] - cx * h[6], h2x = h[1] - cx * h[7], h3x = h[2] - cx * h[8];
        double h1y = h[3] - cy * h[6], h2y = h[4] - cy * h[7], h3y = h[5] - cy * h[8];
        double h1z = h[6],             h2z = h[7],             h3z = h[8];

        CameraModel? best = init;
        var bestErr = double.PositiveInfinity;

        // Coarse log-grid scan + golden-section refinement on f.
        var fScale = FocalScalePx(imageWidth, imageHeight);
        var logLo = Math.Log(fScale * 0.40);
        var logHi = Math.Log(fScale * 2.40);
        var bestLogF = Math.Log(init?.FocalLengthPx ?? fScale * 0.85);

        const int gridSteps = 48;
        for (var i = 0; i <= gridSteps; i++)
        {
            var lf = logLo + (logHi - logLo) * i / gridSteps;
            var cam = DecomposeWithKnownFocalLength(h1x, h1y, h1z, h2x, h2y, h2z, h3x, h3y, h3z, Math.Exp(lf), imageWidth, imageHeight);
            if (cam is null || cam.Position.Z < 0.4 || cam.Position.Z > 25.0)
                continue;

            var err = EvaluateNetRms(cam, netPoints, lines);
            if (err < bestErr)
            {
                bestErr = err;
                best = cam;
                bestLogF = lf;
            }
        }

        // Refine f locally with golden section.
        var step = (logHi - logLo) / gridSteps;
        var a = Math.Max(logLo, bestLogF - step);
        var b = Math.Min(logHi, bestLogF + step);
        for (var iter = 0; iter < 18; iter++)
        {
            var m1 = a + (b - a) * 0.381966;
            var m2 = a + (b - a) * 0.618034;
            var c1 = DecomposeWithKnownFocalLength(h1x, h1y, h1z, h2x, h2y, h2z, h3x, h3y, h3z, Math.Exp(m1), imageWidth, imageHeight);
            var c2 = DecomposeWithKnownFocalLength(h1x, h1y, h1z, h2x, h2y, h2z, h3x, h3y, h3z, Math.Exp(m2), imageWidth, imageHeight);
            var e1 = c1 is not null ? EvaluateNetRms(c1, netPoints, lines) : double.PositiveInfinity;
            var e2 = c2 is not null ? EvaluateNetRms(c2, netPoints, lines) : double.PositiveInfinity;
            if (e1 < e2) b = m2;
            else a = m1;
        }

        var refinedF = Math.Exp(0.5 * (a + b));
        var refinedCam = DecomposeWithKnownFocalLength(h1x, h1y, h1z, h2x, h2y, h2z, h3x, h3y, h3z, refinedF, imageWidth, imageHeight);
        if (refinedCam is not null && EvaluateNetRms(refinedCam, netPoints, lines) <= bestErr)
            best = refinedCam;

        return best;
    }

    private static double EvaluateNetRms(
        CameraModel cam,
        IReadOnlyList<Point3DCorrespondence> netPoints,
        IReadOnlyList<LineSegmentCorrespondence> netLines)
    {
        var rms = EvaluateCombinedRms(cam, netPoints, netLines);
        return double.IsFinite(rms) ? rms : 1e6;
    }

    /// <summary>
    /// Refines a CameraModel with Levenberg-Marquardt minimizing weighted pixel reprojection residuals
    /// over 3D point correspondences (ground intersections + net points) and/or 3D line-edge samples.
    /// Parameters: [camX, camY, camZ, yaw, pitch, roll, logF] (+ radial k1 when optimizeRadialDistortion=true).
    /// </summary>
    public static (CameraModel Camera, double RmsResidualPx) RefineCameraLM(
        CameraModel initial,
        IReadOnlyList<Point3DCorrespondence> pointCorrespondences,
        IReadOnlyList<LineSegmentCorrespondence>? lineCorrespondences = null,
        bool optimizeRadialDistortion = false,
        int maxIterations = 25)
    {
        var lines = lineCorrespondences ?? [];
        var residualCount = pointCorrespondences.Count * 2 + lines.Count;
        var paramCount = optimizeRadialDistortion ? 8 : 7;
        if (residualCount < paramCount)
            return (initial, EvaluateCombinedRms(initial, pointCorrespondences, lines));

        var (yaw, pitch, roll) = initial.ToYawPitchRoll();
        var p = new double[paramCount];
        p[0] = initial.Position.X;
        p[1] = initial.Position.Y;
        p[2] = initial.Position.Z;
        p[3] = yaw;
        p[4] = pitch;
        p[5] = roll;
        p[6] = Math.Log(initial.FocalLengthPx);
        if (optimizeRadialDistortion)
            p[7] = initial.RadialK1;

        var steps = optimizeRadialDistortion
            ? new[] { 1e-3, 1e-3, 1e-3, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4 }
            : new[] { 1e-3, 1e-3, 1e-3, 1e-4, 1e-4, 1e-4, 1e-4 };

        var curCam = ParamsToCamera(p, initial.ImageWidth, initial.ImageHeight);
        var res = ComputeResiduals(curCam, pointCorrespondences, lines);
        var curCost = SumSquares(res);
        var lambda = 1e-2;

        var jac = new double[residualCount, paramCount];
        var jtj = new double[paramCount, paramCount];
        var jtr = new double[paramCount];

        for (var iter = 0; iter < maxIterations; iter++)
        {
            // Finite-difference Jacobian
            for (var k = 0; k < paramCount; k++)
            {
                var orig = p[k];
                p[k] = orig + steps[k];
                var camPlus = ParamsToCamera(p, initial.ImageWidth, initial.ImageHeight);
                var resPlus = ComputeResiduals(camPlus, pointCorrespondences, lines);
                p[k] = orig;

                var invStep = 1.0 / steps[k];
                for (var r = 0; r < residualCount; r++)
                    jac[r, k] = (resPlus[r] - res[r]) * invStep;
            }

            // Build damped normal equations (J^T J + lambda * diag) dp = -J^T r
            Array.Clear(jtj);
            Array.Clear(jtr);
            for (var r = 0; r < residualCount; r++)
            {
                var rr = res[r];
                for (var i = 0; i < paramCount; i++)
                {
                    var ji = jac[r, i];
                    jtr[i] -= ji * rr;
                    for (var j = i; j < paramCount; j++)
                        jtj[i, j] += ji * jac[r, j];
                }
            }

            for (var i = 0; i < paramCount; i++)
            {
                for (var j = 0; j < i; j++)
                    jtj[i, j] = jtj[j, i];
                jtj[i, i] += lambda * Math.Max(jtj[i, i], 1e-3);
            }

            // Gentle regularization on radial distortion k1 to avoid overfitting on near-flat lines.
            if (optimizeRadialDistortion)
            {
                jtj[7, 7] += 25.0;
                jtr[7] -= 25.0 * p[7];
            }

            var dp = SolveLinearSystem(jtj, jtr);
            if (dp is null)
            {
                lambda *= 10.0;
                continue;
            }

            var trial = new double[paramCount];
            for (var k = 0; k < paramCount; k++)
                trial[k] = p[k] + dp[k];

            // Clamp focal length and height to physical bounds.
            trial[2] = Math.Clamp(trial[2], 0.3, 30.0);
            trial[6] = Math.Clamp(trial[6], Math.Log(FocalScalePx(initial.ImageWidth, initial.ImageHeight) * 0.30), Math.Log(FocalScalePx(initial.ImageWidth, initial.ImageHeight) * 3.0));
            if (optimizeRadialDistortion)
                trial[7] = Math.Clamp(trial[7], -0.45, 0.45);

            var trialCam = ParamsToCamera(trial, initial.ImageWidth, initial.ImageHeight);
            var trialRes = ComputeResiduals(trialCam, pointCorrespondences, lines);
            var trialCost = SumSquares(trialRes);

            if (trialCost < curCost)
            {
                var relGain = (curCost - trialCost) / Math.Max(curCost, 1e-12);
                p = trial;
                curCam = trialCam;
                res = trialRes;
                curCost = trialCost;
                lambda = Math.Max(1e-6, lambda * 0.3);
                if (relGain < 1e-7)
                    break;
            }
            else
            {
                lambda = Math.Min(1e6, lambda * 5.0);
            }
        }

        return (curCam, EvaluateCombinedRms(curCam, pointCorrespondences, lines));
    }

    private static CameraModel ParamsToCamera(double[] p, int width, int height) =>
        CameraModel.FromYawPitchRoll(
            width,
            height,
            focalLengthPx: Math.Exp(p[6]),
            position: new Vec3(p[0], p[1], p[2]),
            yawRad: p[3],
            pitchRad: p[4],
            rollRad: p[5],
            radialK1: p.Length > 7 ? p[7] : 0.0);

    private static double[] ComputeResiduals(
        CameraModel cam,
        IReadOnlyList<Point3DCorrespondence> points,
        IReadOnlyList<LineSegmentCorrespondence> lines)
    {
        var r = new double[points.Count * 2 + lines.Count];
        var idx = 0;
        const double huberDelta = 8.0;

        foreach (var pt in points)
        {
            var proj = cam.TryProject(new Vec3(pt.X, pt.Y, pt.Z));
            if (proj is { } pr)
            {
                var du = pr.U - pt.U;
                var dv = pr.V - pt.V;
                var dist = double.Hypot(du, dv);
                var w = pt.Weight * (dist > huberDelta ? Math.Sqrt(huberDelta / dist) : 1.0);
                r[idx++] = du * w;
                r[idx++] = dv * w;
            }
            else
            {
                r[idx++] = 500.0 * pt.Weight;
                r[idx++] = 500.0 * pt.Weight;
            }
        }

        foreach (var ln in lines)
        {
            var p0 = cam.TryProject(new Vec3(ln.X0, ln.Y0, ln.Z0));
            var p1 = cam.TryProject(new Vec3(ln.X1, ln.Y1, ln.Z1));
            if (p0 is { } a && p1 is { } b)
            {
                var dx = b.U - a.U;
                var dy = b.V - a.V;
                var len = double.Hypot(dx, dy);
                if (len > 1e-4)
                {
                    // Signed perpendicular distance from observed edge pixel (U, V) to projected 3D line segment.
                    var signedDist = ((ln.U - a.U) * (-dy) + (ln.V - a.V) * dx) / len;
                    var absD = Math.Abs(signedDist);
                    var w = ln.Weight * (absD > huberDelta ? Math.Sqrt(huberDelta / absD) : 1.0);
                    r[idx++] = signedDist * w;
                    continue;
                }
            }

            r[idx++] = 200.0 * ln.Weight;
        }

        return r;
    }

    public static double EvaluateCombinedRms(
        CameraModel cam,
        IReadOnlyList<Point3DCorrespondence> points,
        IReadOnlyList<LineSegmentCorrespondence> lines)
    {
        var sumSq = 0.0;
        var count = 0;

        foreach (var pt in points)
        {
            var proj = cam.TryProject(new Vec3(pt.X, pt.Y, pt.Z));
            if (proj is not { } pr)
                continue;
            var du = pr.U - pt.U;
            var dv = pr.V - pt.V;
            sumSq += du * du + dv * dv;
            count++;
        }

        foreach (var ln in lines)
        {
            var p0 = cam.TryProject(new Vec3(ln.X0, ln.Y0, ln.Z0));
            var p1 = cam.TryProject(new Vec3(ln.X1, ln.Y1, ln.Z1));
            if (p0 is not { } a || p1 is not { } b)
                continue;
            var dx = b.U - a.U;
            var dy = b.V - a.V;
            var len = double.Hypot(dx, dy);
            if (len <= 1e-4)
                continue;
            var d = ((ln.U - a.U) * (-dy) + (ln.V - a.V) * dx) / len;
            sumSq += d * d;
            count++;
        }

        return count > 0 ? Math.Sqrt(sumSq / count) : double.NaN;
    }

    /// <summary>
    /// Scale for focal-length bounds: the long image side. A phone lens has the same focal length in pixels whichever way
    /// the phone is held, so bounds tied to width alone are too low for portrait video. Equals width for landscape.
    /// </summary>
    public static int FocalScalePx(int imageWidth, int imageHeight) => Math.Max(imageWidth, imageHeight);

    private static double? EstimateFocalLengthSquared(
        double h1x, double h1y, double h1z,
        double h2x, double h2y, double h2z,
        int fScale)
    {
        var minF2 = fScale * 0.35 * (fScale * 0.35);
        var maxF2 = fScale * 3.0 * (fScale * 3.0);

        // Constraint 1 (equal norm ||r1|| == ||r2||): well-conditioned in back-view tennis because h1z is large while h2z ~ 0.
        var denNorm = h1z * h1z - h2z * h2z;
        if (Math.Abs(denNorm) > 1e-10)
        {
            var numNorm = -(h1x * h1x + h1y * h1y - h2x * h2x - h2y * h2y);
            var f2 = numNorm / denNorm;
            if (f2 >= minF2 && f2 <= maxF2)
                return f2;
        }

        // Constraint 2 (orthogonality r1 . r2 == 0): usable whenever camera is oblique (h1z * h2z != 0).
        var denOrth = h1z * h2z;
        if (Math.Abs(denOrth) > 1e-10)
        {
            var numOrth = -(h1x * h2x + h1y * h2y);
            var f2 = numOrth / denOrth;
            if (f2 >= minF2 && f2 <= maxF2)
                return f2;
        }

        return null;
    }

    private static CameraModel? DecomposeWithKnownFocalLength(
        double h1x, double h1y, double h1z,
        double h2x, double h2y, double h2z,
        double h3x, double h3y, double h3z,
        double f,
        int width,
        int height)
    {
        var invF = 1.0 / f;
        var v1 = new Vec3(h1x * invF, h1y * invF, h1z);
        var v2 = new Vec3(h2x * invF, h2y * invF, h2z);
        var vt = new Vec3(h3x * invF, h3y * invF, h3z);

        var n1 = v1.Length();
        var n2 = v2.Length();
        if (n1 < 1e-10 || n2 < 1e-10)
            return null;

        var scale = 2.0 / (n1 + n2);
        var r1 = v1 * scale;
        var r2 = v2 * scale;
        var t = vt * scale;

        // Ensure court centre (X=11.885, Y=0, Z=0) lies in front of camera (camZ_depth > 0).
        var depthCentre = r1.Z * CourtGeometry.XNet + t.Z;
        if (depthCentre < 0)
        {
            r1 = -r1;
            r2 = -r2;
            t = -t;
        }

        // Re-orthonormalize R = [r1, r2, r3] (columns = camera-space axes of world X, Y, Z).
        r1 = r1.Normalized();
        r2 = (r2 - r1 * Vec3.Dot(r1, r2)).Normalized();
        var r3 = Vec3.Cross(r1, r2).Normalized();

        // Rows of R are camera Right, Down, Forward in world coordinates.
        var right = new Vec3(r1.X, r2.X, r3.X).Normalized();
        var down = new Vec3(r1.Y, r2.Y, r3.Y).Normalized();
        var fwd = new Vec3(r1.Z, r2.Z, r3.Z).Normalized();

        // Position = -R^T * t
        var pos = new Vec3(
            -(r1.X * t.X + r1.Y * t.Y + r1.Z * t.Z),
            -(r2.X * t.X + r2.Y * t.Y + r2.Z * t.Z),
            -(r3.X * t.X + r3.Y * t.Y + r3.Z * t.Z));

        return new CameraModel(width, height, f, width * 0.5, height * 0.5, pos, right, down, fwd);
    }

    private static (double MeanX, double MeanY, double Scale) ComputeNormalization(IEnumerable<(double X, double Y)> pts)
    {
        var list = pts.ToList();
        var mx = list.Average(p => p.X);
        var my = list.Average(p => p.Y);
        var meanDist = list.Average(p => double.Hypot(p.X - mx, p.Y - my));
        var scale = meanDist > 1e-12 ? Math.Sqrt(2.0) / meanDist : 0.0;
        return (mx, my, scale);
    }

    private static void AccumulateNormalEquation(double[,] ata, double[] atb, double[] row, double rhs)
    {
        var n = row.Length;
        for (var i = 0; i < n; i++)
        {
            var ri = row[i];
            if (ri == 0.0) continue;
            atb[i] += ri * rhs;
            for (var j = i; j < n; j++)
                ata[i, j] += ri * row[j];
        }
    }

    internal static double[]? SolveLinearSystem(double[,] aIn, double[] bIn)
    {
        var n = bIn.Length;
        var a = new double[n, n];
        var b = new double[n];
        for (var i = 0; i < n; i++)
        {
            b[i] = bIn[i];
            for (var j = 0; j < n; j++)
                a[i, j] = j >= i ? aIn[i, j] : (aIn[i, j] != 0.0 ? aIn[i, j] : aIn[j, i]);
        }

        // Gaussian elimination with partial pivoting.
        for (var col = 0; col < n; col++)
        {
            var pivot = col;
            var maxAbs = Math.Abs(a[col, col]);
            for (var row = col + 1; row < n; row++)
            {
                var v = Math.Abs(a[row, col]);
                if (v > maxAbs)
                {
                    maxAbs = v;
                    pivot = row;
                }
            }

            if (maxAbs < 1e-12)
                return null;

            if (pivot != col)
            {
                for (var j = col; j < n; j++)
                    (a[col, j], a[pivot, j]) = (a[pivot, j], a[col, j]);
                (b[col], b[pivot]) = (b[pivot], b[col]);
            }

            var invDiag = 1.0 / a[col, col];
            for (var row = col + 1; row < n; row++)
            {
                var factor = a[row, col] * invDiag;
                if (factor == 0.0) continue;
                for (var j = col + 1; j < n; j++)
                    a[row, j] -= factor * a[col, j];
                b[row] -= factor * b[col];
            }
        }

        var x = new double[n];
        for (var i = n - 1; i >= 0; i--)
        {
            var sum = b[i];
            for (var j = i + 1; j < n; j++)
                sum -= a[i, j] * x[j];
            x[i] = sum / a[i, i];
            if (!double.IsFinite(x[i]))
                return null;
        }

        return x;
    }

    private static double[] Multiply3x3(double[] a, double[] b)
    {
        var c = new double[9];
        for (var r = 0; r < 3; r++)
        {
            for (var col = 0; col < 3; col++)
                c[r * 3 + col] = a[r * 3] * b[col] + a[r * 3 + 1] * b[3 + col] + a[r * 3 + 2] * b[6 + col];
        }
        return c;
    }

    private static double[]? Invert3x3(double[] m)
    {
        double a = m[0], b = m[1], c = m[2];
        double d = m[3], e = m[4], f = m[5];
        double g = m[6], h = m[7], i = m[8];

        var c00 = e * i - f * h;
        var c01 = -(d * i - f * g);
        var c02 = d * h - e * g;
        var det = a * c00 + b * c01 + c * c02;
        if (Math.Abs(det) < 1e-14)
            return null;

        var invDet = 1.0 / det;
        return
        [
            c00 * invDet, -(b * i - c * h) * invDet,  (b * f - c * e) * invDet,
            c01 * invDet,  (a * i - c * g) * invDet, -(a * f - c * d) * invDet,
            c02 * invDet, -(a * h - b * g) * invDet,  (a * e - b * d) * invDet
        ];
    }

    private static double SumSquares(double[] v)
    {
        var s = 0.0;
        for (var i = 0; i < v.Length; i++)
            s += v[i] * v[i];
        return s;
    }
}
