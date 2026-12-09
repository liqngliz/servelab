namespace ServeLab.Core.Detection;

public readonly record struct EditCut(int FrameIndex, double TimestampSeconds, double Score);

public readonly record struct FrameSignature(int FrameIndex, double TimestampSeconds, byte[] SampledLuma, float[] Histogram);

/// <summary>
/// Detects highlight edit cuts from consecutive low-fps frames:
/// handles both full scene cuts (high MAD + histogram EMD) and fixed-camera temporal jumps
/// (isolated 1-frame luma MAD impulses when players/lighting teleport on a static court).
/// </summary>
public static class EditCutDetector
{
    private const int HistBins = 16;

    public static FrameSignature ExtractSignature(
        ReadOnlySpan<byte> rgba,
        int width,
        int height,
        int frameIndex,
        double timestampSeconds,
        IReadOnlyList<NormalizedRect>? overlayMasks = null)
    {
        var masks = overlayMasks ?? WasbBallCodec.DefaultOverlayMasks;
        var strideX = Math.Max(1, width / 40);
        var strideY = Math.Max(1, height / 24);
        var cols = (width + strideX - 1) / strideX;
        var rows = (height + strideY - 1) / strideY;
        var luma = new byte[cols * rows];
        var hist = new float[HistBins];
        var validCount = 0;

        var invW = 1.0 / width;
        var invH = 1.0 / height;
        var idx = 0;

        for (var y = 0; y < height; y += strideY)
        {
            var ny = y * invH;
            var rowOff = y * width * 4;
            for (var x = 0; x < width; x += strideX)
            {
                var nx = x * invW;
                var masked = false;
                for (var m = 0; m < masks.Count; m++)
                {
                    if (masks[m].ContainsNormalized(nx, ny))
                    {
                        masked = true;
                        break;
                    }
                }

                if (masked)
                {
                    luma[idx++] = 0;
                    continue;
                }

                // 3x3 sparse block average suppresses single-pixel edge aliasing from rackets and player motion.
                var sumLuma = 0;
                var samples = 0;
                var yEnd = Math.Min(height, y + 6);
                var xEnd = Math.Min(width, x + 6);
                for (var sy = y; sy < yEnd; sy += 2)
                {
                    var sRow = sy * width * 4;
                    for (var sx = x; sx < xEnd; sx += 2)
                    {
                        var p = sRow + sx * 4;
                        sumLuma += (rgba[p] * 77 + rgba[p + 1] * 150 + rgba[p + 2] * 29) >> 8;
                        samples++;
                    }
                }
                var yVal = (byte)(samples > 0 ? sumLuma / samples : 0);
                luma[idx++] = yVal;
                hist[yVal >> 4]++;
                validCount++;
            }
        }

        if (validCount > 0)
        {
            var invN = 1.0f / validCount;
            for (var b = 0; b < HistBins; b++)
                hist[b] *= invN;
        }

        return new FrameSignature(frameIndex, timestampSeconds, luma, hist);
    }

    public static IReadOnlyList<EditCut> DetectCuts(
        IReadOnlyList<FrameSignature> signatures,
        double minSceneCutScore = 0.14,
        double minFixedCamMad = 0.0075,
        double minOuterRatio = 2.40,
        double minSharpnessRatio = 2.20,
        double minRefractorySeconds = 2.2)
    {
        if (signatures.Count < 3)
            return [];

        var n = signatures.Count - 1;
        var mads = new double[n];
        var sceneScores = new double[n];
        for (var i = 1; i < signatures.Count; i++)
        {
            var (mad, emd) = ComputeDiffMetrics(signatures[i - 1], signatures[i]);
            mads[i - 1] = mad;
            sceneScores[i - 1] = mad + 0.25 * emd;
        }

        var sortedScene = (double[])sceneScores.Clone();
        Array.Sort(sortedScene);
        var sceneMedian = sortedScene[n / 2];

        var absDevs = new double[n];
        for (var i = 0; i < n; i++)
            absDevs[i] = Math.Abs(sceneScores[i] - sceneMedian);
        Array.Sort(absDevs);
        var sceneMad = Math.Max(absDevs[n / 2], 1e-4);
        var hardSceneThreshold = Math.Max(minSceneCutScore, sceneMedian + 8.0 * sceneMad);

        var outerBuf = new double[12];
        var cuts = new List<EditCut>();

        for (var i = 0; i < n; i++)
        {
            var isHardCut = sceneScores[i] >= hardSceneThreshold;
            var isFixedCamImpulse = false;
            var cutScore = sceneScores[i];

            if (!isHardCut && i >= 2 && i < n - 2 && mads[i] >= minFixedCamMad)
            {
                // Fixed-camera edit cuts produce a sharp 1-frame impulse (players teleport instantly),
                // whereas normal walking/swinging elevates multiple consecutive frames.
                var cur = mads[i];
                var isLocalPeak = cur >= mads[i - 2] && cur >= mads[i - 1] && cur >= mads[i + 1] && cur >= mads[i + 2];
                if (isLocalPeak)
                {
                    var nbCount = 0;
                    for (var j = Math.Max(0, i - 5); j <= Math.Min(n - 1, i + 5); j++)
                    {
                        if (Math.Abs(j - i) < 2) continue;
                        outerBuf[nbCount++] = mads[j];
                    }

                    if (nbCount > 0)
                    {
                        Array.Sort(outerBuf, 0, nbCount);
                        var outerMed = Math.Max(outerBuf[nbCount / 2], 0.002);
                        var immAvg = Math.Max(0.5 * (mads[i - 1] + mads[i + 1]), 0.002);
                        var outerRatio = cur / outerMed;
                        var sharpRatio = cur / immAvg;

                        if (outerRatio >= minOuterRatio && sharpRatio >= minSharpnessRatio)
                        {
                            isFixedCamImpulse = true;
                            cutScore = cur * outerRatio;
                        }
                    }
                }
            }

            if (!isHardCut && !isFixedCamImpulse)
                continue;

            var ts = signatures[i + 1].TimestampSeconds;
            if (cuts.Count > 0 && ts - cuts[^1].TimestampSeconds < minRefractorySeconds)
            {
                if (cutScore > cuts[^1].Score)
                    cuts[^1] = new EditCut(signatures[i + 1].FrameIndex, ts, cutScore);
                continue;
            }

            cuts.Add(new EditCut(signatures[i + 1].FrameIndex, ts, cutScore));
        }

        return cuts;
    }

    public static double ComputeDiffScore(FrameSignature a, FrameSignature b)
    {
        var (mad, emd) = ComputeDiffMetrics(a, b);
        return mad + 0.25 * emd;
    }

    private static (double PixelMad, double HistEmd) ComputeDiffMetrics(FrameSignature a, FrameSignature b)
    {
        var n = Math.Min(a.SampledLuma.Length, b.SampledLuma.Length);
        var sumDiff = 0L;
        for (var i = 0; i < n; i++)
            sumDiff += Math.Abs(a.SampledLuma[i] - b.SampledLuma[i]);
        var pixelMad = n > 0 ? sumDiff / (255.0 * n) : 0.0;

        // 1D Wasserstein / CDF L1 distance avoids false spikes when exposure crosses a histogram bin edge.
        var cdfA = 0.0;
        var cdfB = 0.0;
        var emd = 0.0;
        for (var i = 0; i < HistBins; i++)
        {
            cdfA += a.Histogram[i];
            cdfB += b.Histogram[i];
            emd += Math.Abs(cdfA - cdfB);
        }

        return (pixelMad, emd / HistBins);
    }
}
