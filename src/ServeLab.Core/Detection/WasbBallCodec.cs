namespace ServeLab.Core.Detection;

public readonly record struct NormalizedRect(double X, double Y, double Width, double Height)
{
    public bool ContainsNormalized(double nx, double ny) =>
        nx >= X && nx <= X + Width && ny >= Y && ny <= Y + Height;
}

public readonly record struct HeatmapCandidate(
    double X,
    double Y,
    double PeakProbability,
    double ScoreSum,
    int AreaPixels,
    double? StreakAngleRad = null);

/// <summary>
/// Pure C# preprocessing, overlay masking, and connected-component heatmap decoding for WASB-SBDT
/// (512x288, 3 stacked RGB frames -> 3 sigmoid heatmaps). Shared by native ONNX validation and WebAssembly.
/// </summary>
public static class WasbBallCodec
{
    public const int InputWidth = 512;
    public const int InputHeight = 288;
    public const int FramesPerPass = 3;
    public const int ChannelsPerPass = FramesPerPass * 3;
    public const int PlaneSize = InputWidth * InputHeight;
    public const int InputTensorLength = ChannelsPerPass * PlaneSize;
    public const float DefaultScoreThreshold = 0.5f;

    private const float MeanR = 0.485f;
    private const float MeanG = 0.456f;
    private const float MeanB = 0.406f;
    private const float InvStdR = 1.0f / 0.229f;
    private const float InvStdG = 1.0f / 0.224f;
    private const float InvStdB = 1.0f / 0.225f;
    private const float Inv255 = 1.0f / 255.0f;

    /// <summary>
    /// Default broadcast overlay masks (HANDOFF.md section 3 step 5 & section 5):
    /// top-left score box, top-right blurred shot card / mini court, bottom-right logo.
    /// </summary>
    public static readonly IReadOnlyList<NormalizedRect> DefaultOverlayMasks =
    [
        new(0.00, 0.00, 0.28, 0.14),
        new(0.74, 0.00, 0.26, 0.34),
        new(0.82, 0.88, 0.18, 0.12)
    ];

    public static void FillInputTensor(
        ReadOnlySpan<byte> rgba0,
        ReadOnlySpan<byte> rgba1,
        ReadOnlySpan<byte> rgba2,
        int srcWidth,
        int srcHeight,
        Span<float> destination,
        IReadOnlyList<NormalizedRect>? overlayMasks = null,
        NormalizedRect? cropRegion = null)
    {
        if (destination.Length < InputTensorLength)
            throw new ArgumentException($"Destination tensor must have at least {InputTensorLength} floats.", nameof(destination));

        FillSingleFrame(rgba0, srcWidth, srcHeight, destination.Slice(0, 3 * PlaneSize), overlayMasks, cropRegion);
        FillSingleFrame(rgba1, srcWidth, srcHeight, destination.Slice(3 * PlaneSize, 3 * PlaneSize), overlayMasks, cropRegion);
        FillSingleFrame(rgba2, srcWidth, srcHeight, destination.Slice(6 * PlaneSize, 3 * PlaneSize), overlayMasks, cropRegion);
    }

    public static void FillSingleFrame(
        ReadOnlySpan<byte> rgba,
        int srcWidth,
        int srcHeight,
        Span<float> dst3Ch,
        IReadOnlyList<NormalizedRect>? overlayMasks = null,
        NormalizedRect? cropRegion = null)
    {
        if (srcWidth <= 0 || srcHeight <= 0)
            throw new ArgumentOutOfRangeException(nameof(srcWidth), "Frame dimensions must be positive.");
        if (rgba.Length < srcWidth * srcHeight * 4)
            throw new ArgumentException("RGBA buffer is smaller than width * height * 4.", nameof(rgba));

        var (originX, originY, stepX, stepY) = ComputeSamplingTransform(srcWidth, srcHeight, cropRegion);
        var invSrcW = 1.0 / srcWidth;
        var invSrcH = 1.0 / srcHeight;

        var zeroR = -MeanR * InvStdR;
        var zeroG = -MeanG * InvStdG;
        var zeroB = -MeanB * InvStdB;

        var rPlane = dst3Ch.Slice(0, PlaneSize);
        var gPlane = dst3Ch.Slice(PlaneSize, PlaneSize);
        var bPlane = dst3Ch.Slice(2 * PlaneSize, PlaneSize);

        var hasMasks = overlayMasks is { Count: > 0 };

        for (var dy = 0; dy < InputHeight; dy++)
        {
            var sy = originY + dy * stepY;
            var rowBase = dy * InputWidth;

            if (sy < 0.0 || sy >= srcHeight)
            {
                rPlane.Slice(rowBase, InputWidth).Fill(zeroR);
                gPlane.Slice(rowBase, InputWidth).Fill(zeroG);
                bPlane.Slice(rowBase, InputWidth).Fill(zeroB);
                continue;
            }

            var y0 = (int)sy;
            var y1 = Math.Min(y0 + 1, srcHeight - 1);
            var fy = (float)(sy - y0);
            var wy0 = 1.0f - fy;
            var row0 = y0 * srcWidth * 4;
            var row1 = y1 * srcWidth * 4;
            var ny = sy * invSrcH;

            for (var dx = 0; dx < InputWidth; dx++)
            {
                var sx = originX + dx * stepX;
                var idx = rowBase + dx;

                if (sx < 0.0 || sx >= srcWidth)
                {
                    rPlane[idx] = zeroR;
                    gPlane[idx] = zeroG;
                    bPlane[idx] = zeroB;
                    continue;
                }

                if (hasMasks && IsMasked(sx * invSrcW, ny, overlayMasks!))
                {
                    rPlane[idx] = zeroR;
                    gPlane[idx] = zeroG;
                    bPlane[idx] = zeroB;
                    continue;
                }

                var x0 = (int)sx;
                var x1 = Math.Min(x0 + 1, srcWidth - 1);
                var fx = (float)(sx - x0);
                var wx0 = 1.0f - fx;

                var p00 = row0 + x0 * 4;
                var p10 = row0 + x1 * 4;
                var p01 = row1 + x0 * 4;
                var p11 = row1 + x1 * 4;

                var w00 = wx0 * wy0;
                var w10 = fx * wy0;
                var w01 = wx0 * fy;
                var w11 = fx * fy;

                var r = (rgba[p00] * w00 + rgba[p10] * w10 + rgba[p01] * w01 + rgba[p11] * w11) * Inv255;
                var g = (rgba[p00 + 1] * w00 + rgba[p10 + 1] * w10 + rgba[p01 + 1] * w01 + rgba[p11 + 1] * w11) * Inv255;
                var b = (rgba[p00 + 2] * w00 + rgba[p10 + 2] * w10 + rgba[p01 + 2] * w01 + rgba[p11 + 2] * w11) * Inv255;

                rPlane[idx] = (r - MeanR) * InvStdR;
                gPlane[idx] = (g - MeanG) * InvStdG;
                bPlane[idx] = (b - MeanB) * InvStdB;
            }
        }
    }

    /// <summary>
    /// Extracts the highest-scoring 8-connected blob above threshold with heatmap-weighted sub-pixel centroid
    /// and motion-blur streak orientation (matches TracknetV2Postprocessor._detect_blob_concomp in WASB-SBDT).
    /// </summary>
    public static HeatmapCandidate? ExtractBestCandidate(
        ReadOnlySpan<float> heatmap,
        int srcWidth,
        int srcHeight,
        float scoreThreshold = DefaultScoreThreshold,
        IReadOnlyList<NormalizedRect>? overlayMasks = null,
        NormalizedRect? cropRegion = null)
    {
        var cands = ExtractCandidates(heatmap, srcWidth, srcHeight, scoreThreshold, overlayMasks, maxCandidates: 1, cropRegion);
        return cands.Count > 0 ? cands[0] : null;
    }

    /// <summary>
    /// Extracts up to maxCandidates 8-connected heatmap blobs sorted by integrated score descending,
    /// computing sub-pixel centroids and elongated motion-blur streak angles for multi-hypothesis Kalman tracking.
    /// </summary>
    public static IReadOnlyList<HeatmapCandidate> ExtractCandidates(
        ReadOnlySpan<float> heatmap,
        int srcWidth,
        int srcHeight,
        float scoreThreshold = DefaultScoreThreshold,
        IReadOnlyList<NormalizedRect>? overlayMasks = null,
        int maxCandidates = 4,
        NormalizedRect? cropRegion = null)
    {
        if (heatmap.Length < PlaneSize)
            throw new ArgumentException($"Heatmap must contain at least {PlaneSize} floats.", nameof(heatmap));
        if (maxCandidates <= 0)
            return [];

        var maxVal = 0.0f;
        for (var i = 0; i < PlaneSize; i++)
        {
            if (heatmap[i] > maxVal)
                maxVal = heatmap[i];
        }

        if (maxVal <= scoreThreshold)
            return [];

        var visited = new bool[PlaneSize];
        var queue = new int[256];
        var (originX, originY, stepX, stepY) = ComputeSamplingTransform(srcWidth, srcHeight, cropRegion);
        var hasMasks = overlayMasks is { Count: > 0 };
        var results = new List<HeatmapCandidate>();

        for (var start = 0; start < PlaneSize; start++)
        {
            if (visited[start] || heatmap[start] <= scoreThreshold)
                continue;

            var head = 0;
            var tail = 0;
            visited[start] = true;
            queue[tail++] = start;

            double sumW = 0, sumX = 0, sumY = 0, sumXX = 0, sumXY = 0, sumYY = 0, peak = 0;
            var area = 0;

            while (head < tail)
            {
                var cur = queue[head++];
                var cy = cur / InputWidth;
                var cx = cur - cy * InputWidth;
                double w = heatmap[cur];

                sumW += w;
                sumX += cx * w;
                sumY += cy * w;
                sumXX += cx * cx * w;
                sumXY += cx * cy * w;
                sumYY += cy * cy * w;
                if (w > peak) peak = w;
                area++;

                for (var dy = -1; dy <= 1; dy++)
                {
                    var ny = cy + dy;
                    if ((uint)ny >= InputHeight) continue;
                    var rowOff = ny * InputWidth;
                    for (var dx = -1; dx <= 1; dx++)
                    {
                        if (dx == 0 && dy == 0) continue;
                        var nx = cx + dx;
                        if ((uint)nx >= InputWidth) continue;
                        var next = rowOff + nx;
                        if (visited[next] || heatmap[next] <= scoreThreshold) continue;

                        visited[next] = true;
                        if (tail == queue.Length)
                            Array.Resize(ref queue, queue.Length * 2);
                        queue[tail++] = next;
                    }
                }
            }

            if (sumW <= 0.0)
                continue;

            var hmX = sumX / sumW;
            var hmY = sumY / sumW;
            var origX = originX + hmX * stepX;
            var origY = originY + hmY * stepY;

            if (origX < 0.0 || origX > srcWidth || origY < 0.0 || origY > srcHeight)
                continue;
            if (hasMasks && IsMasked(origX / srcWidth, origY / srcHeight, overlayMasks!))
                continue;

            // Motion-blur streak direction from weighted 2nd central moments when blob is clearly elongated.
            double? streakAngleRad = null;
            if (area >= 6)
            {
                var cxx = Math.Max(0.0, (sumXX / sumW - hmX * hmX)) * stepX * stepX;
                var cxy = (sumXY / sumW - hmX * hmY) * stepX * stepY;
                var cyy = Math.Max(0.0, (sumYY / sumW - hmY * hmY)) * stepY * stepY;
                var tr = cxx + cyy;
                var disc = Math.Sqrt(Math.Max(0.0, (cxx - cyy) * (cxx - cyy) + 4.0 * cxy * cxy));
                var lam1 = 0.5 * (tr + disc);
                var lam2 = 0.5 * (tr - disc);
                if (lam1 >= 2.0 && (lam2 < 1e-4 || lam1 / lam2 >= 2.2))
                    streakAngleRad = 0.5 * Math.Atan2(2.0 * cxy, cxx - cyy);
            }

            results.Add(new HeatmapCandidate(origX, origY, peak, sumW, area, streakAngleRad));
        }

        results.Sort((a, b) => b.ScoreSum.CompareTo(a.ScoreSum));
        if (results.Count > maxCandidates)
            results.RemoveRange(maxCandidates, results.Count - maxCandidates);
        return results;
    }

    private static (double OriginX, double OriginY, double StepX, double StepY) ComputeSamplingTransform(
        int srcWidth,
        int srcHeight,
        NormalizedRect? cropRegion)
    {
        if (cropRegion is { Width: > 1e-4, Height: > 1e-4 } crop)
        {
            var cropW = crop.Width * srcWidth;
            var cropH = crop.Height * srcHeight;
            var scale = Math.Min(InputWidth / cropW, InputHeight / cropH);
            var invScale = 1.0 / scale;
            var centerX = (crop.X + crop.Width * 0.5) * srcWidth;
            var centerY = (crop.Y + crop.Height * 0.5) * srcHeight;
            return (centerX - InputWidth * 0.5 * invScale, centerY - InputHeight * 0.5 * invScale, invScale, invScale);
        }
        else
        {
            var scale = (double)InputWidth / Math.Max(srcWidth, srcHeight);
            var invScale = 1.0 / scale;
            return (srcWidth * 0.5 - InputWidth * 0.5 * invScale, srcHeight * 0.5 - InputHeight * 0.5 * invScale, invScale, invScale);
        }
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
