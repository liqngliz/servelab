namespace ServeLab.Core.Calibration;

/// <summary>
/// Global image translation between two frames: grayscale at half resolution, sum of absolute differences over
/// shifts up to ±MaxShift half-res pixels, parabolic sub-pixel refinement. Measures real camera motion independently
/// of the court-line solve (HANDOFF.md section 2: camera movement versus unstable line detection).
/// </summary>
public static class ImageShift
{
    private const int MaxShift = 6;

    /// <summary>Shift of frame b relative to frame a in full-resolution pixels (dx, dy).</summary>
    public static (double Dx, double Dy) Estimate(ReadOnlySpan<byte> rgbaA, ReadOnlySpan<byte> rgbaB, int width, int height)
    {
        var w = width / 2;
        var h = height / 2;
        var a = Gray(rgbaA, width, w, h);
        var b = Gray(rgbaB, width, w, h);
        var costs = new double[2 * MaxShift + 1, 2 * MaxShift + 1];
        var best = (X: 0, Y: 0);
        var bestCost = double.MaxValue;
        for (var sy = -MaxShift; sy <= MaxShift; sy++)
        for (var sx = -MaxShift; sx <= MaxShift; sx++)
        {
            var c = Sad(a, b, w, h, sx, sy);
            costs[sy + MaxShift, sx + MaxShift] = c;
            if (c < bestCost) { bestCost = c; best = (sx, sy); }
        }

        double Refine(double cm, double c0, double cp)
        {
            var den = cm - 2 * c0 + cp;
            return den > 1e-9 ? Math.Clamp(0.5 * (cm - cp) / den, -0.5, 0.5) : 0.0;
        }

        var (ix, iy) = (best.X + MaxShift, best.Y + MaxShift);
        var fx = ix > 0 && ix < 2 * MaxShift ? Refine(costs[iy, ix - 1], costs[iy, ix], costs[iy, ix + 1]) : 0.0;
        var fy = iy > 0 && iy < 2 * MaxShift ? Refine(costs[iy - 1, ix], costs[iy, ix], costs[iy + 1, ix]) : 0.0;
        return (2.0 * (best.X + fx), 2.0 * (best.Y + fy));
    }

    private static float[] Gray(ReadOnlySpan<byte> rgba, int stride, int w, int h)
    {
        var g = new float[w * h];
        for (var y = 0; y < h; y++)
        for (var x = 0; x < w; x++)
        {
            var p = ((2 * y) * stride + 2 * x) * 4;
            g[y * w + x] = 0.299f * rgba[p] + 0.587f * rgba[p + 1] + 0.114f * rgba[p + 2];
        }
        return g;
    }

    // Mean absolute difference over the overlap, ignoring a MaxShift border.
    private static double Sad(float[] a, float[] b, int w, int h, int sx, int sy)
    {
        double sum = 0;
        var n = 0;
        for (var y = MaxShift; y < h - MaxShift; y += 2)
        {
            var ra = y * w;
            var rb = (y + sy) * w;
            for (var x = MaxShift; x < w - MaxShift; x += 2)
            {
                sum += Math.Abs(a[ra + x] - b[rb + x + sx]);
                n++;
            }
        }
        return sum / n;
    }
}
