using ServeLab.Core.Detection;
using ServeLab.Core.Physics;

namespace ServeLab.Core.Calibration;

public sealed record CourtDetectionResult(
    CameraModel? Camera,
    double[]? GroundHomography,
    double GroundResidualPx,
    double? NetResidualPx,
    int DetectedGroundLines,
    int NetInlierCount,
    bool UsedFastTracking,
    bool IsValid,
    string? Diagnostic = null);

public sealed record CourtSequenceCalibration(
    IReadOnlyList<CourtDetectionResult> FrameCalibrations,
    double MedianReprojectionResidualPx,
    double StaticPointJitterPx,
    bool IsStabilizedLikely);

/// <summary>
/// Pure C# classic white-ridge court line and net-tape detector + 3D camera calibrator
/// (HANDOFF.md section 3 step 4). Works across sunlit/shadowed, night, and colored hard/clay/grass courts
/// without external ML weights, and supports cheap per-frame line following between full detections.
/// </summary>
public static class CourtLineDetector
{
    private const int WorkMaxWidth = 640;

    private readonly record struct Line2D(double A, double B, double C, double Weight)
    {
        public double SignedDistance(double x, double y) => A * x + B * y + C;

        public double? YAtX(double x) => Math.Abs(B) > 1e-6 ? -(A * x + C) / B : null;

        public double? XAtY(double y) => Math.Abs(A) > 1e-6 ? -(B * y + C) / A : null;

        public static PixelPoint? Intersect(Line2D l1, Line2D l2)
        {
            var det = l1.A * l2.B - l2.A * l1.B;
            if (Math.Abs(det) < 1e-8)
                return null;
            var x = (l1.B * l2.C - l2.B * l1.C) / det;
            var y = (l2.A * l1.C - l1.A * l2.C) / det;
            return double.IsFinite(x) && double.IsFinite(y) ? new PixelPoint(x, y) : null;
        }
    }

    public static CourtDetectionResult DetectCourt(
        ReadOnlySpan<byte> rgba,
        int width,
        int height,
        CameraModel? priorCamera = null,
        IReadOnlyList<NormalizedRect>? overlayMasks = null)
    {
        if (width < 64 || height < 64 || rgba.Length < width * height * 4)
            return Invalid();

        var masks = overlayMasks ?? WasbBallCodec.DefaultOverlayMasks;
        var scale = width > WorkMaxWidth ? (double)WorkMaxWidth / width : 1.0;
        var workW = Math.Max(64, (int)Math.Round(width * scale));
        var workH = Math.Max(64, (int)Math.Round(height * scale));
        var scaleX = (double)workW / width;
        var scaleY = (double)workH / height;

        // 1. Extract masked working luma, minRgb, and chroma grids + directional white-line ridge maps + local ridge normals.
        var (luma, minRgb, chroma, valid) = BuildWorkingBuffers(rgba, width, height, workW, workH, masks);
        var (horizRidge, vertRidge, ridgeNormalX, ridgeNormalY) = ComputeWhiteLineRidges(luma, minRgb, chroma, valid, workW, workH);

        // 2. Cheap local line-following path when a valid prior camera from a nearby frame is available.
        if (priorCamera is not null && priorCamera.ImageWidth == width && priorCamera.ImageHeight == height)
        {
            var scaledPrior = ScaleCamera(priorCamera, workW, workH);
            var tracked = RefineFromInitialHomography(
                scaledPrior.ComputeGroundHomography(),
                luma, chroma, valid, horizRidge, vertRidge, ridgeNormalX, ridgeNormalY,
                workW, workH, width, height,
                searchRadiusPx: 7.0,
                usedFastTracking: true);

            if (tracked.IsValid && tracked.GroundResidualPx <= 3.5 * (width / 1280.0) && tracked.DetectedGroundLines >= 5)
                return tracked;
        }

        // 3. Full detection: extract dominant horizontal and longitudinal white lines via orientation-gated Hough + IRLS.
        var horizLines = ExtractHorizontalLines(horizRidge, ridgeNormalX, ridgeNormalY, workW, workH);
        var longLines = ExtractLongitudinalLines(horizRidge, vertRidge, ridgeNormalX, ridgeNormalY, workW, workH);
        if (horizLines.Count < 2 || longLines.Count < 2)
            return Invalid($"few-lines(h={horizLines.Count},l={longLines.Count})");

        // 4. Combinatorial ITF court hypothesis search scored against the full 9-line ground template.
        var topHypotheses = FindBestGroundHomographies(horizLines, longLines, horizRidge, vertRidge, ridgeNormalX, ridgeNormalY, valid, workW, workH);
        if (topHypotheses.Count == 0)
            return Invalid($"no-hypotheses(h={horizLines.Count},l={longLines.Count})");

        // 5. Sub-pixel line snapping, net top-tape detection, and 3D LM camera refinement on top hypotheses.
        CourtDetectionResult? bestResult = null;
        var bestScore = double.NegativeInfinity;
        string? lastDiag = null;

        foreach (var (hWork, _) in topHypotheses)
        {
            var res = RefineFromInitialHomography(
                hWork, luma, chroma, valid, horizRidge, vertRidge, ridgeNormalX, ridgeNormalY,
                workW, workH, width, height,
                searchRadiusPx: 4.5,
                usedFastTracking: false);

            if (!res.IsValid)
            {
                lastDiag = res.Diagnostic;
                continue;
            }

            var refinedHWork = ScaleCamera(res.Camera!, workW, workH).ComputeGroundHomography();
            var refinedTemplate = ScoreFullCourtTemplate(refinedHWork, horizRidge, vertRidge, ridgeNormalX, ridgeNormalY, valid, workW, workH);
            var antiScore = ComputeAntiLinePenalty(refinedHWork, horizRidge, vertRidge, ridgeNormalX, ridgeNormalY, valid, workW, workH);
            // Normalize residuals to 720p-equivalent pixels so hypothesis ranking is invariant across 720p, 1080p, and 4K.
            var gRmsNorm = res.GroundResidualPx * (1280.0 / width);
            var nRmsNorm = res.NetResidualPx.HasValue ? res.NetResidualPx.Value * (1280.0 / width) : 10.0;
            var quality = res.DetectedGroundLines * 2.4 + refinedTemplate * 1.15
                          - gRmsNorm * 2.8
                          + Math.Min(res.NetInlierCount, 24) * 0.30
                          + (res.NetInlierCount >= 6 ? 5.0 : 0.0)
                          - nRmsNorm * 1.4
                          - antiScore * 5.0;

            if (bestResult is null || quality > bestScore)
            {
                bestResult = res;
                bestScore = quality;
            }
        }

        return bestResult ?? Invalid($"refine-failed(h={horizLines.Count},l={longLines.Count},hyps={topHypotheses.Count},{lastDiag})");
    }

    /// <summary>
    /// Computes court calibration jitter across consecutive frames to detect electronic stabilisation
    /// (HANDOFF.md section 3 step 4: if static court points jitter between frames, stabilisation is on).
    /// </summary>
    public static (double StaticPointJitterPx, bool IsStabilizedLikely) EstimateStabilizationJitter(
        IReadOnlyList<CourtDetectionResult> calibrations)
    {
        var validCams = calibrations.Where(c => c.IsValid && c.Camera is not null).Select(c => c.Camera!).ToList();
        if (validCams.Count < 3)
            return (0.0, false);

        // Track 4 canonical static court points (near/far service Ts and near singles corners).
        Vec3[] probes =
        [
            new(CourtGeometry.XNearServiceLine, 0.0, 0.0),
            new(CourtGeometry.XFarServiceLine, 0.0, 0.0),
            new(CourtGeometry.XNearBaseline, CourtGeometry.HalfSinglesWidth, 0.0),
            new(CourtGeometry.XNearBaseline, -CourtGeometry.HalfSinglesWidth, 0.0),
        ];

        var stepDiffs = new List<double>();
        for (var i = 1; i < validCams.Count; i++)
        {
            var cPrev = validCams[i - 1];
            var cCur = validCams[i];
            var sumSq = 0.0;
            var count = 0;
            foreach (var wp in probes)
            {
                var p0 = cPrev.TryProject(wp);
                var p1 = cCur.TryProject(wp);
                if (p0 is { } a && p1 is { } b)
                {
                    var du = b.U - a.U;
                    var dv = b.V - a.V;
                    sumSq += du * du + dv * dv;
                    count++;
                }
            }
            if (count > 0)
                stepDiffs.Add(Math.Sqrt(sumSq / count));
        }

        if (stepDiffs.Count == 0)
            return (0.0, false);

        stepDiffs.Sort();
        var medianJitter = stepDiffs[stepDiffs.Count / 2];
        // Tripod static cameras show < 0.8 px median frame-to-frame court jitter; handheld/stabilised shows > 1.2 px.
        return (medianJitter, medianJitter > 1.2);
    }

    private static CourtDetectionResult Invalid(string? diagnostic = null) =>
        new(null, null, double.NaN, null, 0, 0, false, false, diagnostic);

    private static (byte[] Luma, byte[] MinRgb, byte[] Chroma, bool[] Valid) BuildWorkingBuffers(
        ReadOnlySpan<byte> rgba,
        int srcW,
        int srcH,
        int dstW,
        int dstH,
        IReadOnlyList<NormalizedRect> masks)
    {
        var n = dstW * dstH;
        var luma = new byte[n];
        var minRgb = new byte[n];
        var chroma = new byte[n];
        var valid = new bool[n];
        var invDstW = 1.0 / dstW;
        var invDstH = 1.0 / dstH;
        var sxScale = (double)srcW / dstW;
        var syScale = (double)srcH / dstH;
        var hasMasks = masks.Count > 0;

        for (var y = 0; y < dstH; y++)
        {
            var ny = (y + 0.5) * invDstH;
            var sy0 = Math.Clamp((int)Math.Floor(y * syScale), 0, srcH - 1);
            var sy1 = Math.Clamp((int)Math.Ceiling((y + 1) * syScale) - 1, sy0, srcH - 1);
            var dstRow = y * dstW;

            for (var x = 0; x < dstW; x++)
            {
                var nx = (x + 0.5) * invDstW;
                var idx = dstRow + x;
                if (hasMasks && IsMasked(nx, ny, masks))
                {
                    valid[idx] = false;
                    continue;
                }

                var sx0 = Math.Clamp((int)Math.Floor(x * sxScale), 0, srcW - 1);
                var sx1 = Math.Clamp((int)Math.Ceiling((x + 1) * sxScale) - 1, sx0, srcW - 1);

                // Area-box downsample preserves thin 1-2 px far court lines without nearest-neighbor aliasing.
                int sumR = 0, sumG = 0, sumB = 0, count = 0;
                for (var sy = sy0; sy <= sy1; sy++)
                {
                    var srcRow = sy * srcW * 4;
                    for (var sx = sx0; sx <= sx1; sx++)
                    {
                        var p = srcRow + sx * 4;
                        sumR += rgba[p];
                        sumG += rgba[p + 1];
                        sumB += rgba[p + 2];
                        count++;
                    }
                }

                var r = sumR / count;
                var g = sumG / count;
                var b = sumB / count;
                luma[idx] = (byte)((r * 77 + g * 150 + b * 29) >> 8);
                var maxC = Math.Max(r, Math.Max(g, b));
                var minC = Math.Min(r, Math.Min(g, b));
                minRgb[idx] = (byte)minC;
                chroma[idx] = (byte)(maxC - minC);
                valid[idx] = true;
            }
        }

        return (luma, minRgb, chroma, valid);
    }

    private static (float[] HorizRidge, float[] VertRidge, float[] NormalX, float[] NormalY) ComputeWhiteLineRidges(
        byte[] luma,
        byte[] minRgb,
        byte[] chroma,
        bool[] valid,
        int w,
        int h)
    {
        var n = w * h;
        var horiz = new float[n];
        var vert = new float[n];
        var normalX = new float[n];
        var normalY = new float[n];
        var yStart = Math.Max(8, (int)(h * 0.18));
        var yEnd = Math.Min(h - 9, (int)(h * 0.97));

        // Precompute Sobel gradients once for exact scale-invariant 3x3 structure-tensor line normals.
        var gx = new float[n];
        var gy = new float[n];
        for (var y = yStart - 2; y < yEnd + 2; y++)
        {
            var rM = (y - 1) * w;
            var r0 = y * w;
            var rP = (y + 1) * w;
            for (var x = 2; x < w - 2; x++)
            {
                gx[r0 + x] = -luma[rM + x - 1] + luma[rM + x + 1]
                             - 2 * luma[r0 + x - 1] + 2 * luma[r0 + x + 1]
                             - luma[rP + x - 1] + luma[rP + x + 1];
                gy[r0 + x] = -luma[rM + x - 1] - 2 * luma[rM + x] - luma[rM + x + 1]
                             + luma[rP + x - 1] + 2 * luma[rP + x] + luma[rP + x + 1];
            }
        }

        for (var y = yStart; y < yEnd; y++)
        {
            var yFrac = (double)y / h;
            var tauV = Math.Clamp((int)Math.Round(1.5 + 4.5 * yFrac), 2, 6);
            var tauH = Math.Clamp((int)Math.Round(2.0 + 6.0 * yFrac), 3, 9);
            var row = y * w;

            for (var x = tauH + 1; x < w - tauH - 1; x++)
            {
                var idx = row + x;
                if (!valid[idx])
                    continue;

                var l = luma[idx];
                // Allow moderate chroma (<= 112) because thin anti-aliased white lines blended with vivid blue courts keep partial tint.
                if (l < 65 || chroma[idx] > 112)
                    continue;

                var m = minRgb[idx];

                // Vertical contrast (detects horizontal lines and shallow perspective sidelines).
                // Require tight-offset contrast so broad sunlit bands (~10+ px tall) don't outscore thin 2-4 px painted white lines.
                var idxUp = (y - tauV) * w + x;
                var idxDn = (y + tauV) * w + x;
                if (valid[idxUp] && valid[idxDn])
                {
                    var dL = Math.Min(l - luma[idxUp], l - luma[idxDn]);
                    var dM = Math.Min(m - minRgb[idxUp], m - minRgb[idxDn]);
                    var tauTight = Math.Max(2, tauV - 2);
                    var idxUp2 = (y - tauTight) * w + x;
                    var idxDn2 = (y + tauTight) * w + x;
                    var dL2 = Math.Min(l - luma[idxUp2], l - luma[idxDn2]);
                    var dM2 = Math.Min(m - minRgb[idxUp2], m - minRgb[idxDn2]);
                    var respL = Math.Max(dL, dL2);
                    var respM = Math.Max(dM, dM2);
                    // Must drop at tight offset (thin line) OR drop sharply at full offset when wide near baseline (yFrac > 0.68).
                    var isThinLine = dL2 >= 8 || (yFrac > 0.68 && dL >= 28 && dL2 >= 3);
                    if (isThinLine && respL >= 11 && respM >= 10)
                    {
                        var response = 0.55 * Math.Max(dL2, 0) + 0.45 * ((respL + respM) * 0.5);
                        if (response >= 12.0)
                            horiz[idx] = Math.Clamp((float)(response - 7.0) / 78.0f, 0.0f, 1.0f);
                    }
                }

                // Horizontal contrast (detects vertical center line and steeper sidelines).
                var idxL = row + (x - tauH);
                var idxR = row + (x + tauH);
                if (valid[idxL] && valid[idxR])
                {
                    var dL = Math.Min(l - luma[idxL], l - luma[idxR]);
                    var dM = Math.Min(m - minRgb[idxL], m - minRgb[idxR]);
                    var tauTight = Math.Max(2, tauH - 2);
                    var idxL2 = row + (x - tauTight);
                    var idxR2 = row + (x + tauTight);
                    var dL2 = Math.Min(l - luma[idxL2], l - luma[idxR2]);
                    var dM2 = Math.Min(m - minRgb[idxL2], m - minRgb[idxR2]);
                    var respL = Math.Max(dL, dL2);
                    var respM = Math.Max(dM, dM2);
                    var isThinLine = dL2 >= 8 || (yFrac > 0.68 && dL >= 28 && dL2 >= 3);
                    if (isThinLine && respL >= 11 && respM >= 10)
                    {
                        var response = 0.55 * Math.Max(dL2, 0) + 0.45 * ((respL + respM) * 0.5);
                        if (response >= 12.0)
                            vert[idx] = Math.Clamp((float)(response - 7.0) / 78.0f, 0.0f, 1.0f);
                    }
                }

                // Compute 3x3 structure-tensor dominant normal (nx, ny) for any active ridge pixel (works across 1..8 px line widths).
                if (horiz[idx] >= 0.10f || vert[idx] >= 0.10f)
                {
                    double sxx = 0, sxy = 0, syy = 0;
                    for (var dy = -1; dy <= 1; dy++)
                    {
                        var rOff = (y + dy) * w;
                        for (var dx = -1; dx <= 1; dx++)
                        {
                            var k = rOff + (x + dx);
                            double ux = gx[k], uy = gy[k];
                            sxx += ux * ux;
                            sxy += ux * uy;
                            syy += uy * uy;
                        }
                    }
                    var phi = 0.5 * Math.Atan2(2.0 * sxy, sxx - syy);
                    var nx = Math.Cos(phi);
                    var ny = Math.Sin(phi);
                    if (ny < 0) { nx = -nx; ny = -ny; }
                    normalX[idx] = (float)nx;
                    normalY[idx] = (float)ny;
                }
            }
        }

        return (horiz, vert, normalX, normalY);
    }

    private static List<Line2D> ExtractHorizontalLines(float[] horizRidge, float[] normalX, float[] normalY, int w, int h)
    {
        // Normal angle phi around 90 deg (85..95 deg in 0.5 deg steps) -> nearly horizontal court lines (<= 5 deg roll).
        // Fine 1 px rho resolution and +-2 px NMS keep closely spaced far lines (NetTopTape / FarBaseline / FarServiceLine ~4-6 px apart) distinct.
        const double phiMinDeg = 85.0;
        const double phiMaxDeg = 95.0;
        const double phiStepDeg = 0.5;
        const double rhoStep = 1.0;

        var nPhi = (int)Math.Round((phiMaxDeg - phiMinDeg) / phiStepDeg) + 1;
        var diag = double.Hypot(w, h);
        var rhoMin = -diag;
        var nRho = (int)Math.Ceiling((2.0 * diag) / rhoStep) + 1;

        var cosT = new double[nPhi];
        var sinT = new double[nPhi];
        for (var p = 0; p < nPhi; p++)
        {
            var rad = (phiMinDeg + p * phiStepDeg) * PhysicsConstants.DegToRad;
            cosT[p] = Math.Cos(rad);
            sinT[p] = Math.Sin(rad);
        }

        var acc = new float[nPhi * nRho];
        var pts = new List<(double X, double Y, double W, double Nx, double Ny)>();

        for (var y = (int)(h * 0.25); y < (int)(h * 0.96); y++)
        {
            var row = y * w;
            for (var x = 0; x < w; x++)
            {
                var idx = row + x;
                var v = horizRidge[idx];
                if (v < 0.10f) continue;

                // Orientation gate: only nearly-horizontal ridges (|nx| <= 0.28, within ~16 deg of horizontal) vote for transverse lines.
                var nx = normalX[idx];
                var ny = normalY[idx];
                if (Math.Abs(nx) > 0.28f)
                    continue;

                pts.Add((x, y, v, nx, ny));
                for (var p = 0; p < nPhi; p++)
                {
                    var rho = x * cosT[p] + y * sinT[p];
                    var rIdx = (int)Math.Round((rho - rhoMin) / rhoStep);
                    if ((uint)rIdx < (uint)nRho)
                        acc[p * nRho + rIdx] += v;
                }
            }
        }

        var peaks = ExtractTopHoughPeaks(acc, nPhi, nRho, maxPeaks: 28, phiRadius: 4, rhoRadius: 2, minVotes: w * 0.025f);
        var refined = new List<Line2D>();
        var midX = w * 0.5;

        foreach (var (pIdx, rIdx, votes) in peaks)
        {
            var a = cosT[pIdx];
            var b = sinT[pIdx];
            var c = -(rhoMin + rIdx * rhoStep);
            var line = RefineLineIrlsOriented(new Line2D(a, b, c, votes), pts, inlierDistPx: 2.5, minNormalDot: 0.92);
            if (line is not { } ln)
                continue;

            var yMid = ln.YAtX(midX);
            if (!yMid.HasValue || yMid.Value < h * 0.22 || yMid.Value > h * 0.98)
                continue;

            // Deduplicate lines with nearly identical Y at center and angle (< 3 px keeps 5 px-spaced far lines distinct).
            var duplicate = false;
            for (var i = 0; i < refined.Count; i++)
            {
                var otherY = refined[i].YAtX(midX);
                if (otherY.HasValue && Math.Abs(otherY.Value - yMid.Value) < 3.0 &&
                    Math.Abs(refined[i].A * ln.B - refined[i].B * ln.A) < 0.05)
                {
                    if (ln.Weight > refined[i].Weight)
                        refined[i] = ln;
                    duplicate = true;
                    break;
                }
            }

            if (!duplicate)
                refined.Add(ln);
            if (refined.Count >= 18)
                break;
        }

        refined.Sort((l1, l2) => (l1.YAtX(midX) ?? 0).CompareTo(l2.YAtX(midX) ?? 0));
        return refined;
    }

    private static List<Line2D> ExtractLongitudinalLines(float[] horizRidge, float[] vertRidge, float[] normalX, float[] normalY, int w, int h)
    {
        // Normal angle phi in [-78..+78 deg] covers center service line (0 deg) through shallow low-camera doubles sidelines (+-75 deg).
        const double phiMinDeg = -78.0;
        const double phiMaxDeg = 78.0;
        const double phiStepDeg = 1.0;
        const double rhoStep = 3.0;

        var nPhi = (int)Math.Round((phiMaxDeg - phiMinDeg) / phiStepDeg) + 1;
        var diag = double.Hypot(w, h);
        var rhoMin = -diag;
        var nRho = (int)Math.Ceiling((2.0 * diag) / rhoStep) + 1;

        var cosT = new double[nPhi];
        var sinT = new double[nPhi];
        for (var p = 0; p < nPhi; p++)
        {
            var rad = (phiMinDeg + p * phiStepDeg) * PhysicsConstants.DegToRad;
            cosT[p] = Math.Cos(rad);
            sinT[p] = Math.Sin(rad);
        }

        var acc = new float[nPhi * nRho];
        var pts = new List<(double X, double Y, double W, double Nx, double Ny)>();

        for (var y = (int)(h * 0.34); y < (int)(h * 0.96); y++)
        {
            var row = y * w;
            for (var x = 0; x < w; x++)
            {
                var idx = row + x;
                var v = Math.Max(vertRidge[idx], horizRidge[idx]);
                if (v < 0.10f) continue;

                var nx = normalX[idx];
                var ny = normalY[idx];
                // Reject purely horizontal ridges (baselines, service lines, net tape, horizontal sunbeams) so they cannot bias sideline angles!
                if (Math.Abs(nx) < 0.16f)
                    continue;

                pts.Add((x, y, v, nx, ny));

                // Convert Hessian normal (nx, ny) to phi in [-90..+90 deg] and vote only within +-7 deg of local ridge normal!
                var phiDeg = Math.Atan2(ny, nx) * PhysicsConstants.RadToDeg;
                if (phiDeg > 90.0) phiDeg -= 180.0;
                else if (phiDeg < -90.0) phiDeg += 180.0;

                var pCenter = (int)Math.Round((phiDeg - phiMinDeg) / phiStepDeg);
                var pLo = Math.Max(0, pCenter - 7);
                var pHi = Math.Min(nPhi - 1, pCenter + 7);
                for (var p = pLo; p <= pHi; p++)
                {
                    var rho = x * cosT[p] + y * sinT[p];
                    var rIdx = (int)Math.Round((rho - rhoMin) / rhoStep);
                    if ((uint)rIdx < (uint)nRho)
                        acc[p * nRho + rIdx] += v;
                }
            }
        }

        var peaks = ExtractTopHoughPeaks(acc, nPhi, nRho, maxPeaks: 32, phiRadius: 5, rhoRadius: 4, minVotes: h * 0.025f);
        var refined = new List<Line2D>();
        var refY = h * 0.60;

        foreach (var (pIdx, rIdx, votes) in peaks)
        {
            var a = cosT[pIdx];
            var b = sinT[pIdx];
            var c = -(rhoMin + rIdx * rhoStep);
            // Orientation-gated IRLS prevents horizontal lines from dragging shallow sidelines flat.
            var line = RefineLineIrlsOriented(new Line2D(a, b, c, votes), pts, inlierDistPx: 3.5, minNormalDot: 0.93);
            if (line is not { } ln)
                continue;

            // Reject nearly horizontal lines (normal angle within 10 deg of 90 deg).
            if (Math.Abs(ln.A) < 0.18)
                continue;

            var xRef = ln.XAtY(refY);
            if (!xRef.HasValue || xRef.Value < -w * 0.8 || xRef.Value > w * 1.8)
                continue;

            var duplicate = false;
            for (var i = 0; i < refined.Count; i++)
            {
                var otherX = refined[i].XAtY(refY);
                if (otherX.HasValue && Math.Abs(otherX.Value - xRef.Value) < 10.0 &&
                    Math.Abs(refined[i].A * ln.B - refined[i].B * ln.A) < 0.08)
                {
                    if (ln.Weight > refined[i].Weight)
                        refined[i] = ln;
                    duplicate = true;
                    break;
                }
            }

            if (!duplicate)
                refined.Add(ln);
            if (refined.Count >= 20)
                break;
        }

        refined.Sort((l1, l2) => (l1.XAtY(refY) ?? 0).CompareTo(l2.XAtY(refY) ?? 0));
        return refined;
    }

    private static List<(int PhiIdx, int RhoIdx, float Votes)> ExtractTopHoughPeaks(
        float[] acc,
        int nPhi,
        int nRho,
        int maxPeaks,
        int phiRadius,
        int rhoRadius,
        float minVotes)
    {
        var cands = new List<(int Phi, int Rho, float Votes)>();
        for (var p = 0; p < nPhi; p++)
        {
            var rowOff = p * nRho;
            for (var r = 1; r < nRho - 1; r++)
            {
                var v = acc[rowOff + r];
                if (v < minVotes) continue;
                if (v < acc[rowOff + r - 1] || v < acc[rowOff + r + 1]) continue;
                if (p > 0 && v < acc[(p - 1) * nRho + r]) continue;
                if (p + 1 < nPhi && v < acc[(p + 1) * nRho + r]) continue;
                cands.Add((p, r, v));
            }
        }

        cands.Sort((a, b) => b.Votes.CompareTo(a.Votes));
        var kept = new List<(int Phi, int Rho, float Votes)>(maxPeaks);
        foreach (var c in cands)
        {
            var clash = false;
            foreach (var k in kept)
            {
                if (Math.Abs(k.Phi - c.Phi) <= phiRadius && Math.Abs(k.Rho - c.Rho) <= rhoRadius)
                {
                    clash = true;
                    break;
                }
            }
            if (!clash)
            {
                kept.Add(c);
                if (kept.Count >= maxPeaks)
                    break;
            }
        }

        return kept;
    }

    private static Line2D? RefineLineIrlsOriented(
        Line2D init,
        List<(double X, double Y, double W, double Nx, double Ny)> pts,
        double inlierDistPx,
        double minNormalDot)
    {
        var cur = init;
        var totalWeight = 0.0;

        for (var iter = 0; iter < 3; iter++)
        {
            double sw = 0, sx = 0, sy = 0;
            foreach (var p in pts)
            {
                if (Math.Abs(cur.A * p.Nx + cur.B * p.Ny) < minNormalDot)
                    continue;
                var d = Math.Abs(cur.SignedDistance(p.X, p.Y));
                if (d > inlierDistPx) continue;
                var w = p.W / (1.0 + d * d);
                sw += w;
                sx += w * p.X;
                sy += w * p.Y;
            }

            if (sw < 4.0)
                return null;

            var mx = sx / sw;
            var my = sy / sw;
            double cxx = 0, cxy = 0, cyy = 0;
            foreach (var p in pts)
            {
                if (Math.Abs(cur.A * p.Nx + cur.B * p.Ny) < minNormalDot)
                    continue;
                var d = Math.Abs(cur.SignedDistance(p.X, p.Y));
                if (d > inlierDistPx) continue;
                var w = p.W / (1.0 + d * d);
                var dx = p.X - mx;
                var dy = p.Y - my;
                cxx += w * dx * dx;
                cxy += w * dx * dy;
                cyy += w * dy * dy;
            }

            var theta = 0.5 * Math.Atan2(2.0 * cxy, cxx - cyy);
            var a = -Math.Sin(theta);
            var b = Math.Cos(theta);
            var c = -(a * mx + b * my);
            if (b < 0 || (Math.Abs(b) < 1e-6 && a < 0))
            {
                a = -a; b = -b; c = -c;
            }

            cur = new Line2D(a, b, c, sw);
            totalWeight = sw;
        }

        return totalWeight >= 6.0 ? cur : null;
    }

    private static Line2D? RefineLineIrls(Line2D init, List<(double X, double Y, double W)> pts, double inlierDistPx)
    {
        var cur = init;
        var totalWeight = 0.0;

        for (var iter = 0; iter < 3; iter++)
        {
            double sw = 0, sx = 0, sy = 0;
            foreach (var p in pts)
            {
                var d = Math.Abs(cur.SignedDistance(p.X, p.Y));
                if (d > inlierDistPx) continue;
                var w = p.W / (1.0 + d * d);
                sw += w;
                sx += w * p.X;
                sy += w * p.Y;
            }

            if (sw < 4.0)
                return null;

            var mx = sx / sw;
            var my = sy / sw;
            double cxx = 0, cxy = 0, cyy = 0;
            foreach (var p in pts)
            {
                var d = Math.Abs(cur.SignedDistance(p.X, p.Y));
                if (d > inlierDistPx) continue;
                var w = p.W / (1.0 + d * d);
                var dx = p.X - mx;
                var dy = p.Y - my;
                cxx += w * dx * dx;
                cxy += w * dx * dy;
                cyy += w * dy * dy;
            }

            // Smallest eigenvector of 2x2 covariance matrix gives the line normal (a, b).
            var theta = 0.5 * Math.Atan2(2.0 * cxy, cxx - cyy);
            var a = -Math.Sin(theta);
            var b = Math.Cos(theta);
            var c = -(a * mx + b * my);
            if (b < 0 || (Math.Abs(b) < 1e-6 && a < 0))
            {
                a = -a; b = -b; c = -c;
            }

            cur = new Line2D(a, b, c, sw);
            totalWeight = sw;
        }

        return totalWeight >= 6.0 ? cur : null;
    }

    private static List<(double[] H, double Score)> FindBestGroundHomographies(
        List<Line2D> horizLines,
        List<Line2D> longLines,
        float[] horizRidge,
        float[] vertRidge,
        float[] normalX,
        float[] normalY,
        bool[] valid,
        int w,
        int h)
    {
        // Known court transverse X pairs (nearer, farther) and symmetric longitudinal Y pairs (left +Y, right -Y).
        (double XNear, double XFar)[] xPairs =
        [
            (CourtGeometry.XNearBaseline,    CourtGeometry.XFarBaseline),
            (CourtGeometry.XNearBaseline,    CourtGeometry.XFarServiceLine),
            (CourtGeometry.XNearBaseline,    CourtGeometry.XNearServiceLine),
            (CourtGeometry.XNearServiceLine, CourtGeometry.XFarServiceLine),
            (CourtGeometry.XNearServiceLine, CourtGeometry.XFarBaseline),
        ];

        (double YLeft, double YRight)[] yPairs =
        [
            (CourtGeometry.HalfDoublesWidth, -CourtGeometry.HalfDoublesWidth),
            (CourtGeometry.HalfSinglesWidth, -CourtGeometry.HalfSinglesWidth),
            (CourtGeometry.HalfDoublesWidth, -CourtGeometry.HalfSinglesWidth),
            (CourtGeometry.HalfSinglesWidth, -CourtGeometry.HalfDoublesWidth),
            (0.0,                            -CourtGeometry.HalfSinglesWidth),
            (CourtGeometry.HalfSinglesWidth,  0.0),
        ];

        var midX = w * 0.5;
        var midY = h * 0.60;
        var scored = new List<(double[] H, double Score, PixelPoint CenterPx)>();

        for (var hiFar = 0; hiFar < horizLines.Count; hiFar++)
        {
            var yFar = horizLines[hiFar].YAtX(midX) ?? 0;
            for (var hiNear = hiFar + 1; hiNear < horizLines.Count; hiNear++)
            {
                var yNear = horizLines[hiNear].YAtX(midX) ?? 0;
                if (yNear - yFar < h * 0.035)
                    continue;

                // Stabilize noisy/shadowed far transverse lines against near line roll (perspective changes transverse slope by < 1.5 deg).
                var nearLine = horizLines[hiNear];
                var farLine = horizLines[hiFar];
                if (Math.Abs(farLine.A - nearLine.A) > 0.025)
                {
                    if (nearLine.Weight >= farLine.Weight)
                        farLine = new Line2D(nearLine.A, nearLine.B, -(nearLine.A * midX + nearLine.B * yFar), farLine.Weight);
                    else
                        nearLine = new Line2D(farLine.A, farLine.B, -(farLine.A * midX + farLine.B * yNear), nearLine.Weight);
                }

                for (var viLeft = 0; viLeft < longLines.Count; viLeft++)
                {
                    var xLeft = longLines[viLeft].XAtY(midY) ?? -1e6;
                    if (xLeft > w * 0.62)
                        continue;

                    for (var viRight = viLeft + 1; viRight < longLines.Count; viRight++)
                    {
                        var xRight = longLines[viRight].XAtY(midY) ?? 1e6;
                        if (xRight < w * 0.38 || xRight - xLeft < w * 0.14)
                            continue;

                        var pNL = Line2D.Intersect(nearLine, longLines[viLeft]);
                        var pNR = Line2D.Intersect(nearLine, longLines[viRight]);
                        var pFL = Line2D.Intersect(farLine, longLines[viLeft]);
                        var pFR = Line2D.Intersect(farLine, longLines[viRight]);

                        if (pNL is null || pNR is null || pFL is null || pFR is null)
                            continue;

                        var widthNear = pNR.Value.U - pNL.Value.U;
                        var widthFar = pFR.Value.U - pFL.Value.U;
                        // Back-view perspective: nearer horizontal line MUST be wider than farther line.
                        if (widthNear <= widthFar * 1.06 || widthFar < w * 0.08 || widthNear > w * 2.5)
                            continue;

                        foreach (var (xNearM, xFarM) in xPairs)
                        {
                            foreach (var (yLeftM, yRightM) in yPairs)
                            {
                                var pairs = new GroundCorrespondence[]
                                {
                                    new(xNearM, yLeftM,  pNL.Value.U, pNL.Value.V),
                                    new(xNearM, yRightM, pNR.Value.U, pNR.Value.V),
                                    new(xFarM,  yLeftM,  pFL.Value.U, pFL.Value.V),
                                    new(xFarM,  yRightM, pFR.Value.U, pFR.Value.V),
                                };

                                var H = HomographySolver.SolveHomography(pairs);
                                if (H is null)
                                    continue;

                                if (!PassesQuickGeometrySanity(H, w, h, out var centerPx))
                                    continue;

                                var score = ScoreFullCourtTemplate(H, horizRidge, vertRidge, normalX, normalY, valid, w, h);
                                if (score > 1.8)
                                    scored.Add((H, score, centerPx));
                            }
                        }
                    }
                }
            }
        }

        scored.Sort((a, b) => b.Score.CompareTo(a.Score));

        // Keep top 24 distinct homographies with tight dedup so net-tape or shifted-alley decoys cannot mask the true court.
        var distinct = new List<(double[] H, double Score)>();
        foreach (var cand in scored)
        {
            var tooClose = false;
            foreach (var kept in distinct)
            {
                var p0 = HomographySolver.ApplyHomography(cand.H, CourtGeometry.XNearServiceLine, 0);
                var p1 = HomographySolver.ApplyHomography(kept.H, CourtGeometry.XNearServiceLine, 0);
                var q0 = HomographySolver.ApplyHomography(cand.H, CourtGeometry.XFarBaseline, 0);
                var q1 = HomographySolver.ApplyHomography(kept.H, CourtGeometry.XFarBaseline, 0);
                var l0 = HomographySolver.ApplyHomography(cand.H, CourtGeometry.XNearServiceLine, CourtGeometry.HalfSinglesWidth);
                var l1 = HomographySolver.ApplyHomography(kept.H, CourtGeometry.XNearServiceLine, CourtGeometry.HalfSinglesWidth);
                if (double.Hypot(p0.U - p1.U, p0.V - p1.V) < 3.5 &&
                    double.Hypot(q0.U - q1.U, q0.V - q1.V) < 2.5 &&
                    double.Hypot(l0.U - l1.U, l0.V - l1.V) < 3.5)
                {
                    tooClose = true;
                    break;
                }
            }

            if (!tooClose)
            {
                distinct.Add((cand.H, cand.Score));
                if (distinct.Count >= 24)
                    break;
            }
        }

        return distinct;
    }

    private static bool PassesQuickGeometrySanity(double[] H, int w, int h, out PixelPoint centerPx)
    {
        var nb = HomographySolver.ApplyHomography(H, CourtGeometry.XNearBaseline, 0);
        var ns = HomographySolver.ApplyHomography(H, CourtGeometry.XNearServiceLine, 0);
        var net = HomographySolver.ApplyHomography(H, CourtGeometry.XNet, 0);
        var fs = HomographySolver.ApplyHomography(H, CourtGeometry.XFarServiceLine, 0);
        var fb = HomographySolver.ApplyHomography(H, CourtGeometry.XFarBaseline, 0);
        centerPx = net;

        if (!double.IsFinite(nb.V) || !double.IsFinite(fb.V) || !double.IsFinite(net.U))
            return false;

        // Strict perspective ordering from near baseline (in front of camera) upward to far baseline.
        var nbW = H[6] * CourtGeometry.XNearBaseline + H[8];
        if (nbW <= 1e-4 || !(nb.V > ns.V + 6.0 && ns.V > net.V + 4.0 && net.V > fs.V + 3.0 && fs.V > fb.V + 1.5))
            return false;

        // Court center and far baseline must sit in plausible back-view frame bounds, without extreme sideways skew.
        if (net.U < w * 0.18 || net.U > w * 0.82 || net.V < h * 0.22 || net.V > h * 0.72)
            return false;
        if (fb.V < h * 0.16 || fb.V > h * 0.65 || ns.V < h * 0.40 || ns.V > h * 1.05)
            return false;
        if (Math.Abs(ns.U - fb.U) > w * 0.22)
            return false;

        // Near baseline and service-line singles corners must project in front of the camera with plausible width and low roll.
        var nbLW = H[6] * CourtGeometry.XNearBaseline + H[7] * CourtGeometry.HalfSinglesWidth + H[8];
        var nbRW = H[6] * CourtGeometry.XNearBaseline - H[7] * CourtGeometry.HalfSinglesWidth + H[8];
        if (nbLW <= 1e-4 || nbRW <= 1e-4)
            return false;
        var nbL = HomographySolver.ApplyHomography(H, CourtGeometry.XNearBaseline, CourtGeometry.HalfSinglesWidth);
        var nbR = HomographySolver.ApplyHomography(H, CourtGeometry.XNearBaseline, -CourtGeometry.HalfSinglesWidth);
        var nbWpx = nbR.U - nbL.U;
        if (nbL.U < -w * 0.45 || nbR.U > w * 1.45 || nbWpx < w * 0.30 || nbWpx > w * 2.0)
            return false;
        if (Math.Abs(nbR.V - nbL.V) > h * 0.18)
            return false;

        // Width must shrink from near service line to far service line, and transverse lines must stay roughly horizontal.
        var nsL = HomographySolver.ApplyHomography(H, CourtGeometry.XNearServiceLine, CourtGeometry.HalfSinglesWidth);
        var nsR = HomographySolver.ApplyHomography(H, CourtGeometry.XNearServiceLine, -CourtGeometry.HalfSinglesWidth);
        var fsL = HomographySolver.ApplyHomography(H, CourtGeometry.XFarServiceLine, CourtGeometry.HalfSinglesWidth);
        var fsR = HomographySolver.ApplyHomography(H, CourtGeometry.XFarServiceLine, -CourtGeometry.HalfSinglesWidth);

        var nearW = nsR.U - nsL.U;
        var farW = fsR.U - fsL.U;
        if (nearW < w * 0.22 || nearW > w * 1.8 || farW < w * 0.10 || farW > w * 0.90)
            return false;
        if (nearW < farW * 1.18)
            return false;
        if (Math.Abs(nsR.V - nsL.V) > h * 0.12 || Math.Abs(fsR.V - fsL.V) > h * 0.08)
            return false;

        // Quick 3D camera decomposition rejects non-coplanar net-tape decoys before expensive snapping.
        var quickCam = HomographySolver.DecomposeCameraFromHomography(H, w, h, focalLengthHintPx: w * 0.85);
        if (quickCam is null ||
            quickCam.Position.X < -30.0 || quickCam.Position.X > 5.0 ||
            quickCam.Position.Z < 0.35 || quickCam.Position.Z > 25.0 ||
            Math.Abs(quickCam.Position.Y) > 14.0)
            return false;

        return true;
    }

    private static double ScoreFullCourtTemplate(
        double[] H,
        float[] horizRidge,
        float[] vertRidge,
        float[] normalX,
        float[] normalY,
        bool[] valid,
        int w,
        int h)
    {
        var totalScore = 0.0;
        var linesHit = 0;

        foreach (var seg in CourtGeometry.GroundLines)
        {
            var p0 = HomographySolver.ApplyHomography(H, seg.X0, seg.Y0);
            var p1 = HomographySolver.ApplyHomography(H, seg.X1, seg.Y1);
            var segDx = p1.U - p0.U;
            var segDy = p1.V - p0.V;
            var segLen = double.Hypot(segDx, segDy);
            if (segLen < 8.0)
                continue;

            var nxSeg = -segDy / segLen;
            var nySeg = segDx / segLen;
            var mostlyHoriz = Math.Abs(segDx) >= Math.Abs(segDy);
            var hitSum = 0.0;
            var visibleSamples = 0;
            const int samples = 22;

            for (var s = 1; s < samples; s++)
            {
                var frac = (double)s / samples;
                var wx = seg.X0 + (seg.X1 - seg.X0) * frac;
                var wy = seg.Y0 + (seg.Y1 - seg.Y0) * frac;
                var p = HomographySolver.ApplyHomography(H, wx, wy);

                var ix = (int)Math.Round(p.U);
                var iy = (int)Math.Round(p.V);
                if (ix < 3 || ix >= w - 3 || iy < 3 || iy >= h - 3)
                    continue;
                if (!valid[iy * w + ix])
                    continue;

                visibleSamples++;
                // Smooth orientation-gated +-5 px perpendicular search avoids hard-cliff misses when a player slightly biases one initial Hough sideline.
                var bestR = 0.0f;
                for (var d = -5; d <= 5; d++)
                {
                    var rx = mostlyHoriz ? ix : ix + d;
                    var ry = mostlyHoriz ? iy + d : iy;
                    if ((uint)rx >= (uint)w || (uint)ry >= (uint)h)
                        continue;
                    var rIdx = ry * w + rx;
                    var v = seg.IsTransverse ? horizRidge[rIdx] : Math.Max(vertRidge[rIdx], horizRidge[rIdx]);
                    if (v <= 0.0f) continue;
                    var weighted = v / (1.0f + 0.12f * d * d);
                    if (weighted <= bestR) continue;
                    var align = Math.Abs(normalX[rIdx] * nxSeg + normalY[rIdx] * nySeg);
                    if (align >= 0.84)
                        bestR = weighted;
                }

                hitSum += bestR;
            }

            if (visibleSamples >= 4)
            {
                var meanHit = hitSum / visibleSamples;
                // Cap per-line contribution at 0.70 so an ultra-bright net top tape (0.94) cannot drown out a real far baseline (0.50) behind dark net mesh.
                var cappedHit = Math.Min(meanHit, 0.70);
                // CenterService is the unique left-right symmetry anchor preventing shifted doubles<->singles matches.
                var segWeight = seg.Name == "CenterService" ? 1.50 : 1.0;
                totalScore += cappedHit * segWeight;
                if (meanHit >= 0.13)
                    linesHit++;
            }
        }

        var antiPenalty = ComputeAntiLinePenalty(H, horizRidge, vertRidge, normalX, normalY, valid, w, h);
        return totalScore + linesHit * 0.35 - antiPenalty * 2.2;
    }

    /// <summary>
    /// Penalizes ITF topology violations that distinguish shifted/shrunken court assignments from the true court:
    /// 1. Service lines stop at +-4.115 m (alleys at X=5.485 and X=18.285 must have no horizontal white line).
    /// 2. Center service line stops at service lines (backcourts X in [0.9..4.6] and [19.2..22.9] at Y=0 must be empty).
    /// 3. Near baseline MUST span the full doubles width (+-5.485 m): if its visible alleys are empty while its
    ///    center is white, the hypothesis has wrongly placed NearBaseline on top of NearServiceLine.
    /// </summary>
    private static double ComputeAntiLinePenalty(
        double[] H,
        float[] horizRidge,
        float[] vertRidge,
        float[] normalX,
        float[] normalY,
        bool[] valid,
        int w,
        int h)
    {
        var penalty = 0.0;

        // Service-line alleys must have no horizontal painted white line (deadzone 0.20 ignores faint sun/shadow texture).
        penalty += Math.Max(0.0, SampleSegmentRidgeMean(H, CourtGeometry.XNearServiceLine, 4.45, CourtGeometry.XNearServiceLine, 5.20, horizRidge, normalX, normalY, valid, w, h, true) - 0.20);
        penalty += Math.Max(0.0, SampleSegmentRidgeMean(H, CourtGeometry.XNearServiceLine, -5.20, CourtGeometry.XNearServiceLine, -4.45, horizRidge, normalX, normalY, valid, w, h, true) - 0.20);
        penalty += Math.Max(0.0, SampleSegmentRidgeMean(H, CourtGeometry.XFarServiceLine, 4.45, CourtGeometry.XFarServiceLine, 5.20, horizRidge, normalX, normalY, valid, w, h, true) - 0.20);
        penalty += Math.Max(0.0, SampleSegmentRidgeMean(H, CourtGeometry.XFarServiceLine, -5.20, CourtGeometry.XFarServiceLine, -4.45, horizRidge, normalX, normalY, valid, w, h, true) - 0.20);

        // Backcourt center (Y=0) must have no longitudinal white line (kills NearBaseline->NearServiceLine shift).
        penalty += 2.0 * Math.Max(0.0, SampleSegmentRidgeMean(H, 0.9, 0.0, 4.6, 0.0, vertRidge, normalX, normalY, valid, w, h, false) - 0.18);
        penalty += 1.5 * Math.Max(0.0, SampleSegmentRidgeMean(H, 19.2, 0.0, 22.9, 0.0, vertRidge, normalX, normalY, valid, w, h, false) - 0.18);

        // NearBaseline alleys must contain white paint when visible inside the frame.
        var nbCenter = SampleSegmentRidgeMean(H, CourtGeometry.XNearBaseline, -3.5, CourtGeometry.XNearBaseline, 3.5, horizRidge, normalX, normalY, valid, w, h, true, out var nbCenterVis);
        var nbAlleyL = SampleSegmentRidgeMean(H, CourtGeometry.XNearBaseline, 4.40, CourtGeometry.XNearBaseline, 5.25, horizRidge, normalX, normalY, valid, w, h, true, out var nbAlleyLVis);
        var nbAlleyR = SampleSegmentRidgeMean(H, CourtGeometry.XNearBaseline, -5.25, CourtGeometry.XNearBaseline, -4.40, horizRidge, normalX, normalY, valid, w, h, true, out var nbAlleyRVis);
        if (nbCenterVis >= 3 && nbCenter >= 0.30)
        {
            if (nbAlleyLVis >= 3 && nbAlleyL < 0.12)
                penalty += 1.2 * (nbCenter - nbAlleyL);
            if (nbAlleyRVis >= 3 && nbAlleyR < 0.12)
                penalty += 1.2 * (nbCenter - nbAlleyR);
        }

        return penalty;
    }

    private static double SampleSegmentRidgeMean(
        double[] H,
        double x0, double y0, double x1, double y1,
        float[] ridge, float[] normalX, float[] normalY, bool[] valid, int w, int h, bool isTransverse) =>
        SampleSegmentRidgeMean(H, x0, y0, x1, y1, ridge, normalX, normalY, valid, w, h, isTransverse, out _);

    private static double SampleSegmentRidgeMean(
        double[] H,
        double x0, double y0, double x1, double y1,
        float[] ridge, float[] normalX, float[] normalY, bool[] valid, int w, int h, bool isTransverse,
        out int visibleCount)
    {
        var p0 = HomographySolver.ApplyHomography(H, x0, y0);
        var p1 = HomographySolver.ApplyHomography(H, x1, y1);
        var sdx = p1.U - p0.U;
        var sdy = p1.V - p0.V;
        var slen = double.Hypot(sdx, sdy);
        var nxSeg = slen > 1e-4 ? -sdy / slen : (isTransverse ? 0.0 : 1.0);
        var nySeg = slen > 1e-4 ? sdx / slen : (isTransverse ? 1.0 : 0.0);

        var sum = 0.0;
        visibleCount = 0;
        for (var s = 1; s <= 6; s++)
        {
            var frac = s / 7.0;
            var p = HomographySolver.ApplyHomography(H, x0 + (x1 - x0) * frac, y0 + (y1 - y0) * frac);
            var ix = (int)Math.Round(p.U);
            var iy = (int)Math.Round(p.V);
            if (ix < 2 || ix >= w - 2 || iy < 2 || iy >= h - 2 || !valid[iy * w + ix])
                continue;
            var best = 0.0f;
            for (var d = -1; d <= 1; d++)
            {
                var rIdx = isTransverse ? (iy + d) * w + ix : iy * w + (ix + d);
                var v = ridge[rIdx];
                if (v > best && Math.Abs(normalX[rIdx] * nxSeg + normalY[rIdx] * nySeg) >= 0.84)
                    best = v;
            }
            sum += best;
            visibleCount++;
        }
        return visibleCount > 0 ? sum / visibleCount : 0.0;
    }

    private static CourtDetectionResult RefineFromInitialHomography(
        double[] initialHWork,
        byte[] luma,
        byte[] chroma,
        bool[] valid,
        float[] horizRidge,
        float[] vertRidge,
        float[] normalX,
        float[] normalY,
        int workW,
        int workH,
        int origW,
        int origH,
        double searchRadiusPx,
        bool usedFastTracking)
    {
        var scaleToOrigX = (double)origW / workW;
        var scaleToOrigY = (double)origH / workH;

        // Pass A: snap sub-pixel white-ridge centers along every visible ITF ground line and refit homography.
        var curH = initialHWork;
        var snappedLines = new Dictionary<string, (Line2D Line, List<PixelPoint> Inliers)>();
        for (var pass = 0; pass < 2; pass++)
        {
            var radius = pass == 0 ? searchRadiusPx : 3.5;
            snappedLines.Clear();
            foreach (var seg in CourtGeometry.GroundLines)
            {
                var snapped = SnapGroundLineSegment(curH, seg, luma, horizRidge, vertRidge, normalX, normalY, valid, workW, workH, radius);
                if (snapped is { } sl)
                    snappedLines[seg.Name] = sl;
            }

            if (snappedLines.Count < 4)
                return Invalid($"snap-lines={snappedLines.Count}");

            var pairs = BuildGroundIntersectionPairs(snappedLines, workW, workH);
            if (pairs.Count < 4)
                return Invalid($"snap-pairs={pairs.Count}(lines={snappedLines.Count})");

            var updatedH = HomographySolver.SolveHomography(pairs);
            if (updatedH is null || !PassesQuickGeometrySanity(updatedH, workW, workH, out _))
                break;
            curH = updatedH;
        }

        // Convert ground homography, keypoint intersections, and line-edge samples to full original pixel coordinates.
        var origPairs = BuildGroundIntersectionPairs(snappedLines, workW, workH)
            .Select(p => new GroundCorrespondence(p.X, p.Y, p.U * scaleToOrigX, p.V * scaleToOrigY))
            .ToList();
        if (origPairs.Count < 4)
            return Invalid();

        var origHomography = HomographySolver.SolveHomography(origPairs);
        if (origHomography is null)
            return Invalid();

        var pointCorrs = origPairs
            .Select(p => new Point3DCorrespondence(p.X, p.Y, 0.0, p.U, p.V, Weight: 1.0))
            .ToList();

        var groundLineCorrs = new List<LineSegmentCorrespondence>();
        foreach (var seg in CourtGeometry.GroundLines)
        {
            if (!snappedLines.TryGetValue(seg.Name, out var sl))
                continue;
            foreach (var pt in sl.Inliers)
            {
                groundLineCorrs.Add(new LineSegmentCorrespondence(
                    seg.X0, seg.Y0, 0.0,
                    seg.X1, seg.Y1, 0.0,
                    pt.U * scaleToOrigX,
                    pt.V * scaleToOrigY,
                    Weight: 0.7));
            }
        }

        // Pass B: detect white net top tape above the projected net ground line (X = 11.885).
        // Modeled as 3D line correspondences to the two net-tape half segments so perspective vertical lean introduces zero horizontal bias.
        var netWorkPts = DetectNetTopTape(curH, luma, chroma, valid, workW, workH);
        var netLineCorrs = netWorkPts
            .Select(np => np.YWorld >= 0.0
                ? new LineSegmentCorrespondence(
                    CourtGeometry.XNet, CourtGeometry.NetPostOffsetY, CourtGeometry.NetHeightPost,
                    CourtGeometry.XNet, 0.0, CourtGeometry.NetHeightCentre,
                    np.U * scaleToOrigX, np.V * scaleToOrigY, Weight: 1.6)
                : new LineSegmentCorrespondence(
                    CourtGeometry.XNet, 0.0, CourtGeometry.NetHeightCentre,
                    CourtGeometry.XNet, -CourtGeometry.NetPostOffsetY, CourtGeometry.NetHeightPost,
                    np.U * scaleToOrigX, np.V * scaleToOrigY, Weight: 1.6))
            .ToList();

        // Pass C: decompose initial 3D CameraModel using ground homography + net-tape height, then refine jointly via LM.
        var initCam = HomographySolver.DecomposeCameraFromHomographyAndNet(origHomography, origW, origH, [], netLineCorrs);
        if (initCam is null)
            return Invalid();

        var allLineCorrs = new List<LineSegmentCorrespondence>(groundLineCorrs.Count + netLineCorrs.Count);
        allLineCorrs.AddRange(groundLineCorrs);
        allLineCorrs.AddRange(netLineCorrs);

        var (cam, _) = HomographySolver.RefineCameraLM(initCam, pointCorrs, allLineCorrs, optimizeRadialDistortion: false, maxIterations: 30);

        // Keep straight lines strictly straight (k1=0): phone/broadcast feeds are already lens-rectified, and chord-based
        // line residuals cannot constrain radial distortion without allowing corners to bow away from real lines.
        var groundRms = HomographySolver.EvaluateCombinedRms(cam, pointCorrs, groundLineCorrs);
        double? netRms = netLineCorrs.Count >= 4
            ? HomographySolver.EvaluateCombinedRms(cam, [], netLineCorrs)
            : null;

        // Sanity validate solved 3D camera pose (behind near baseline, positive height, reasonable focal length).
        var isPlausible =
            double.IsFinite(groundRms) &&
            groundRms <= 8.0 * (origW / 1280.0) &&
            snappedLines.Count >= 5 &&
            cam.Position.Z >= 0.4 && cam.Position.Z <= 25.0 &&
            cam.Position.X >= -25.0 && cam.Position.X <= 4.0 &&
            Math.Abs(cam.Position.Y) <= 12.0;

        return new CourtDetectionResult(
            Camera: isPlausible ? cam : null,
            GroundHomography: isPlausible ? cam.ComputeGroundHomography() : null,
            GroundResidualPx: groundRms,
            NetResidualPx: netRms,
            DetectedGroundLines: snappedLines.Count,
            NetInlierCount: netLineCorrs.Count,
            UsedFastTracking: usedFastTracking,
            IsValid: isPlausible,
            Diagnostic: isPlausible ? null : $"implausible(rms={groundRms:F2},lines={snappedLines.Count},pos=({cam.Position.X:F2},{cam.Position.Y:F2},{cam.Position.Z:F2}),f={cam.FocalLengthPx:F0})");
    }

    private static (Line2D Line, List<PixelPoint> Inliers)? SnapGroundLineSegment(
        double[] H,
        CourtLineSegment seg,
        byte[] luma,
        float[] horizRidge,
        float[] vertRidge,
        float[] normalX,
        float[] normalY,
        bool[] valid,
        int w,
        int h,
        double searchRadiusPx)
    {
        var p0 = HomographySolver.ApplyHomography(H, seg.X0, seg.Y0);
        var p1 = HomographySolver.ApplyHomography(H, seg.X1, seg.Y1);
        var segDx = p1.U - p0.U;
        var segDy = p1.V - p0.V;
        var segLen = double.Hypot(segDx, segDy);
        if (segLen < 12.0)
            return null;

        // Unit normal perpendicular to projected line.
        var nx = -segDy / segLen;
        var ny = segDx / segLen;
        var useBothRidges = !seg.IsTransverse;

        var samples = new List<(double X, double Y, double W)>();
        var visibleStations = 0;
        const int numStations = 44;
        var iRad = Math.Max(2, (int)Math.Ceiling(searchRadiusPx));

        for (var s = 1; s < numStations; s++)
        {
            var frac = (double)s / numStations;
            var wx = seg.X0 + (seg.X1 - seg.X0) * frac;
            var wy = seg.Y0 + (seg.Y1 - seg.Y0) * frac;
            var proj = HomographySolver.ApplyHomography(H, wx, wy);

            if (proj.U < iRad + 2 || proj.U >= w - iRad - 2 || proj.V < iRad + 2 || proj.V >= h - iRad - 2)
                continue;

            visibleStations++;

            var bestD = 0;
            var bestScore = 0.0;
            var bestRawRidge = 0.0;
            for (var d = -iRad; d <= iRad; d++)
            {
                var sx = (int)Math.Round(proj.U + nx * d);
                var sy = (int)Math.Round(proj.V + ny * d);
                var idx = sy * w + sx;
                if (!valid[idx]) continue;

                var r = useBothRidges ? Math.Max(vertRidge[idx], horizRidge[idx]) : horizRidge[idx];
                if (r < 0.10) continue;
                var align = Math.Abs(normalX[idx] * nx + normalY[idx] * ny);
                if (align < 0.84) continue;
                // Proximity weighting prevents a real line (e.g. FarBaseline behind dark net mesh) from jumping 5 px onto a brighter neighbor (e.g. NetTopTape).
                var weighted = r / (1.0 + 0.16 * d * d);
                if (weighted > bestScore)
                {
                    bestScore = weighted;
                    bestRawRidge = r;
                    bestD = d;
                }
            }

            if (bestRawRidge < 0.10)
                continue;

            // Parabolic sub-pixel peak refinement along perpendicular direction using luma.
            var subOffset = 0.0;
            if (Math.Abs(bestD) < iRad)
            {
                var lM = SampleBilinear(luma, w, h, proj.U + nx * (bestD - 1), proj.V + ny * (bestD - 1));
                var l0 = SampleBilinear(luma, w, h, proj.U + nx * bestD, proj.V + ny * bestD);
                var lP = SampleBilinear(luma, w, h, proj.U + nx * (bestD + 1), proj.V + ny * (bestD + 1));
                var denom = lM - 2.0 * l0 + lP;
                if (denom < -1e-3)
                    subOffset = Math.Clamp(0.5 * (lM - lP) / denom, -0.5, 0.5);
            }

            var exactD = bestD + subOffset;
            samples.Add((proj.U + nx * exactD, proj.V + ny * exactD, bestRawRidge));
        }

        if (samples.Count < 5)
            return null;

        // Initial line from projected endpoints, refined via IRLS on snapped sub-pixel peaks.
        var a0 = nx;
        var b0 = ny;
        var c0 = -(a0 * p0.U + b0 * p0.V);
        var refined = RefineLineIrls(new Line2D(a0, b0, c0, 1.0), samples, inlierDistPx: 2.5);
        if (refined is not { } line)
            return null;

        var inliers = new List<PixelPoint>();
        foreach (var pt in samples)
        {
            if (Math.Abs(line.SignedDistance(pt.X, pt.Y)) <= 2.2)
                inliers.Add(new PixelPoint(pt.X, pt.Y));
        }

        var minInliers = Math.Max(5, (int)Math.Ceiling(visibleStations * 0.22));
        return inliers.Count >= minInliers ? (line, inliers) : null;
    }

    private static List<GroundCorrespondence> BuildGroundIntersectionPairs(
        Dictionary<string, (Line2D Line, List<PixelPoint> Inliers)> lines,
        int w,
        int h)
    {
        var specs = new (string TransName, double X, string LongName, double Y)[]
        {
            ("NearBaseline",    CourtGeometry.XNearBaseline,    "DoublesLeft",   CourtGeometry.HalfDoublesWidth),
            ("NearBaseline",    CourtGeometry.XNearBaseline,    "SinglesLeft",   CourtGeometry.HalfSinglesWidth),
            ("NearBaseline",    CourtGeometry.XNearBaseline,    "SinglesRight", -CourtGeometry.HalfSinglesWidth),
            ("NearBaseline",    CourtGeometry.XNearBaseline,    "DoublesRight", -CourtGeometry.HalfDoublesWidth),

            ("NearServiceLine", CourtGeometry.XNearServiceLine, "SinglesLeft",   CourtGeometry.HalfSinglesWidth),
            ("NearServiceLine", CourtGeometry.XNearServiceLine, "CenterService", 0.0),
            ("NearServiceLine", CourtGeometry.XNearServiceLine, "SinglesRight", -CourtGeometry.HalfSinglesWidth),

            ("FarServiceLine",  CourtGeometry.XFarServiceLine,  "SinglesLeft",   CourtGeometry.HalfSinglesWidth),
            ("FarServiceLine",  CourtGeometry.XFarServiceLine,  "CenterService", 0.0),
            ("FarServiceLine",  CourtGeometry.XFarServiceLine,  "SinglesRight", -CourtGeometry.HalfSinglesWidth),

            ("FarBaseline",     CourtGeometry.XFarBaseline,     "DoublesLeft",   CourtGeometry.HalfDoublesWidth),
            ("FarBaseline",     CourtGeometry.XFarBaseline,     "SinglesLeft",   CourtGeometry.HalfSinglesWidth),
            ("FarBaseline",     CourtGeometry.XFarBaseline,     "SinglesRight", -CourtGeometry.HalfSinglesWidth),
            ("FarBaseline",     CourtGeometry.XFarBaseline,     "DoublesRight", -CourtGeometry.HalfDoublesWidth),
        };

        var pairs = new List<GroundCorrespondence>(specs.Length);
        foreach (var (tName, x, lName, y) in specs)
        {
            if (!lines.TryGetValue(tName, out var tl) || !lines.TryGetValue(lName, out var ll))
                continue;
            var pt = Line2D.Intersect(tl.Line, ll.Line);
            if (pt is { } p && p.U >= -w * 0.4 && p.U <= w * 1.4 && p.V >= -h * 0.2 && p.V <= h * 1.4)
                pairs.Add(new GroundCorrespondence(x, y, p.U, p.V));
        }

        return pairs;
    }

    /// <summary>
    /// Detects the white net top tape above the projected ground net line (X = 11.885, Z = 0).
    /// Uses the local horizontal scale at X = 11.885 m to bracket the expected net-tape elevation cleanly.
    /// </summary>
    private static List<(double YWorld, double U, double V)> DetectNetTopTape(
        double[] H,
        byte[] luma,
        byte[] chroma,
        bool[] valid,
        int w,
        int h)
    {
        var netLeft = HomographySolver.ApplyHomography(H, CourtGeometry.XNet, CourtGeometry.HalfDoublesWidth);
        var netRight = HomographySolver.ApplyHomography(H, CourtGeometry.XNet, -CourtGeometry.HalfDoublesWidth);
        var netWidthPx = double.Hypot(netRight.U - netLeft.U, netRight.V - netLeft.V);
        if (!double.IsFinite(netWidthPx) || netWidthPx < 30.0)
            return [];

        var pxPerMeterAtNet = netWidthPx / CourtGeometry.DoublesWidth;
        var raw = new List<(double YWorld, double U, double V, double Ratio)>();
        const int stations = 30;

        for (var s = 0; s <= stations; s++)
        {
            var yWorld = -5.3 + 10.6 * s / stations;
            var gp = HomographySolver.ApplyHomography(H, CourtGeometry.XNet, yWorld);
            var u = gp.U;
            var ix = (int)Math.Round(u);
            if (ix < 4 || ix >= w - 4 || !double.IsFinite(gp.V))
                continue;

            var zExpected = CourtGeometry.NetHeightAtY(yWorld);
            var dyMin = Math.Max(4, (int)Math.Floor(zExpected * pxPerMeterAtNet * 0.50));
            var dyMax = Math.Min((int)gp.V - 5, (int)Math.Ceiling(zExpected * pxPerMeterAtNet * 1.15));
            if (dyMax <= dyMin + 2)
                continue;

            // Search upward from net ground line for the bright neutral white net tape ridge.
            var bestY = -1;
            var bestScore = 0.0;
            for (var dy = dyMin; dy <= dyMax; dy++)
            {
                var iy = (int)Math.Round(gp.V) - dy;
                if (iy < 4 || iy >= h - 4) continue;
                var idx = iy * w + ix;
                if (!valid[idx] || luma[idx] < 110 || chroma[idx] > 48)
                    continue;

                // White top tape sits directly above darker net mesh (iy+2..iy+5) and contrasts with background above (iy-3..iy-5).
                var dUp = luma[idx] - Math.Min(luma[(iy - 3) * w + ix], luma[(iy - 5) * w + ix]);
                var dDn = luma[idx] - Math.Min(luma[(iy + 3) * w + ix], luma[(iy + 5) * w + ix]);
                var ridge = Math.Min(dUp, dDn);
                if (ridge < 16)
                    continue;

                // Bonus for clean horizontal continuity (net tape runs continuously across ix-3..ix+3).
                var horizSupport = 0.5 * (luma[iy * w + (ix - 3)] + luma[iy * w + (ix + 3)]) - 95.0;
                var score = ridge + Math.Max(0.0, horizSupport * 0.25);
                if (score > bestScore)
                {
                    bestScore = score;
                    bestY = iy;
                }
            }

            if (bestY < 0)
                continue;

            // Sub-pixel vertical peak refinement on the net tape.
            var subY = (double)bestY;
            var lM = (double)luma[(bestY - 1) * w + ix];
            var l0 = (double)luma[bestY * w + ix];
            var lP = (double)luma[(bestY + 1) * w + ix];
            var denom = lM - 2.0 * l0 + lP;
            if (denom < -1e-3)
                subY += Math.Clamp(0.5 * (lM - lP) / denom, -0.5, 0.5);

            // Normalized ratio (gp.V - subY) / (zExpected * pxPerMeterAtNet) is nearly constant across the net width!
            var ratio = (gp.V - subY) / (zExpected * pxPerMeterAtNet);
            raw.Add((yWorld, u, subY, ratio));
        }

        if (raw.Count < 6)
            return [];

        // Robust median-ratio consensus removes occluded stations (player standing in front of net or blurred overlays).
        var ratios = raw.Select(r => r.Ratio).OrderBy(v => v).ToList();
        var medRatio = ratios[ratios.Count / 2];

        var inliers = raw
            .Where(r => Math.Abs(r.Ratio - medRatio) <= 0.10)
            .Select(r => (r.YWorld, r.U, r.V))
            .ToList();

        return inliers.Count >= 5 ? inliers : [];
    }

    private static CameraModel ScaleCamera(CameraModel cam, int targetW, int targetH)
    {
        var sx = (double)targetW / cam.ImageWidth;
        var sy = (double)targetH / cam.ImageHeight;
        return cam with
        {
            ImageWidth = targetW,
            ImageHeight = targetH,
            FocalLengthPx = cam.FocalLengthPx * 0.5 * (sx + sy),
            PrincipalX = cam.PrincipalX * sx,
            PrincipalY = cam.PrincipalY * sy
        };
    }

    private static double SampleBilinear(byte[] gray, int w, int h, double x, double y)
    {
        x = Math.Clamp(x, 0.0, w - 1.001);
        y = Math.Clamp(y, 0.0, h - 1.001);
        var x0 = (int)x;
        var y0 = (int)y;
        var fx = x - x0;
        var fy = y - y0;
        var r0 = y0 * w;
        var r1 = (y0 + 1) * w;
        return gray[r0 + x0] * (1 - fx) * (1 - fy)
             + gray[r0 + x0 + 1] * fx * (1 - fy)
             + gray[r1 + x0] * (1 - fx) * fy
             + gray[r1 + x0 + 1] * fx * fy;
    }

    private static bool IsMasked(double nx, double ny, IReadOnlyList<NormalizedRect> masks)
    {
        for (var i = 0; i < masks.Count; i++)
        {
            if (masks[i].ContainsNormalized(nx, ny))
                return true;
        }
        return false;
    }
}
