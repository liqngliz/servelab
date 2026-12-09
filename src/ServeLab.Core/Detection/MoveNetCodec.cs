namespace ServeLab.Core.Detection;

public readonly record struct MoveNetGeometry(
    int SourceWidth,
    int SourceHeight,
    int TensorWidth,
    int TensorHeight,
    double Scale,
    double PadX,
    double PadY)
{
    public int TensorLength => TensorHeight * TensorWidth * 3;
}

/// <summary>
/// Pure C# preprocessing and decoding for MoveNet MultiPose Lightning ONNX
/// (input: [1, H, W, 3] INT32 RGB 0..255 with H,W multiples of 32; output: [1, 6, 56] FLOAT32).
/// Shared between native ONNX validation and WebAssembly browser inference.
/// </summary>
public static class MoveNetCodec
{
    public const int MaxPeople = 6;
    public const int ValuesPerPerson = 56;
    public const int OutputLength = MaxPeople * ValuesPerPerson;
    public const int DefaultMaxSide = 384;
    public const double DefaultMinPersonScore = 0.15;

    public static MoveNetGeometry ComputeGeometry(int srcWidth, int srcHeight, int maxSide = DefaultMaxSide)
    {
        if (srcWidth <= 0 || srcHeight <= 0)
            throw new ArgumentOutOfRangeException(nameof(srcWidth), "Frame dimensions must be positive.");
        if (maxSide < 32 || maxSide % 32 != 0)
            throw new ArgumentOutOfRangeException(nameof(maxSide), "maxSide must be a positive multiple of 32.");

        var scale = (double)maxSide / Math.Max(srcWidth, srcHeight);
        var scaledW = srcWidth * scale;
        var scaledH = srcHeight * scale;
        var tensorW = RoundUp32((int)Math.Ceiling(scaledW));
        var tensorH = RoundUp32((int)Math.Ceiling(scaledH));
        var padX = (tensorW - scaledW) * 0.5;
        var padY = (tensorH - scaledH) * 0.5;

        return new MoveNetGeometry(srcWidth, srcHeight, tensorW, tensorH, scale, padX, padY);
    }

    public static void FillInputTensor(
        ReadOnlySpan<byte> rgba,
        MoveNetGeometry geom,
        Span<int> destination,
        IReadOnlyList<NormalizedRect>? overlayMasks = null)
    {
        if (rgba.Length < geom.SourceWidth * geom.SourceHeight * 4)
            throw new ArgumentException("RGBA buffer is smaller than width * height * 4.", nameof(rgba));
        if (destination.Length < geom.TensorLength)
            throw new ArgumentException($"Destination tensor must have at least {geom.TensorLength} ints.", nameof(destination));

        var invScale = 1.0 / geom.Scale;
        var invSrcW = 1.0 / geom.SourceWidth;
        var invSrcH = 1.0 / geom.SourceHeight;
        var hasMasks = overlayMasks is { Count: > 0 };

        for (var dy = 0; dy < geom.TensorHeight; dy++)
        {
            var sy = (dy + 0.5 - geom.PadY) * invScale - 0.5;
            var dstRow = dy * geom.TensorWidth * 3;

            if (sy < -0.5 || sy >= geom.SourceHeight - 0.5)
            {
                destination.Slice(dstRow, geom.TensorWidth * 3).Clear();
                continue;
            }

            var syClamped = Math.Clamp(sy, 0.0, geom.SourceHeight - 1.0);
            var y0 = (int)syClamped;
            var y1 = Math.Min(y0 + 1, geom.SourceHeight - 1);
            var fy = syClamped - y0;
            var wy0 = 1.0 - fy;
            var row0 = y0 * geom.SourceWidth * 4;
            var row1 = y1 * geom.SourceWidth * 4;
            var ny = (syClamped + 0.5) * invSrcH;

            for (var dx = 0; dx < geom.TensorWidth; dx++)
            {
                var sx = (dx + 0.5 - geom.PadX) * invScale - 0.5;
                var dstIdx = dstRow + dx * 3;

                if (sx < -0.5 || sx >= geom.SourceWidth - 0.5)
                {
                    destination[dstIdx] = 0;
                    destination[dstIdx + 1] = 0;
                    destination[dstIdx + 2] = 0;
                    continue;
                }

                var sxClamped = Math.Clamp(sx, 0.0, geom.SourceWidth - 1.0);
                if (hasMasks && IsMasked((sxClamped + 0.5) * invSrcW, ny, overlayMasks!))
                {
                    destination[dstIdx] = 0;
                    destination[dstIdx + 1] = 0;
                    destination[dstIdx + 2] = 0;
                    continue;
                }

                var x0 = (int)sxClamped;
                var x1 = Math.Min(x0 + 1, geom.SourceWidth - 1);
                var fx = sxClamped - x0;
                var wx0 = 1.0 - fx;

                var p00 = row0 + x0 * 4;
                var p10 = row0 + x1 * 4;
                var p01 = row1 + x0 * 4;
                var p11 = row1 + x1 * 4;

                var w00 = wx0 * wy0;
                var w10 = fx * wy0;
                var w01 = wx0 * fy;
                var w11 = fx * fy;

                destination[dstIdx] = (int)Math.Round(rgba[p00] * w00 + rgba[p10] * w10 + rgba[p01] * w01 + rgba[p11] * w11);
                destination[dstIdx + 1] = (int)Math.Round(rgba[p00 + 1] * w00 + rgba[p10 + 1] * w10 + rgba[p01 + 1] * w01 + rgba[p11 + 1] * w11);
                destination[dstIdx + 2] = (int)Math.Round(rgba[p00 + 2] * w00 + rgba[p10 + 2] * w10 + rgba[p01 + 2] * w01 + rgba[p11 + 2] * w11);
            }
        }
    }

    public static IReadOnlyList<PersonPose> DecodeOutput(
        ReadOnlySpan<float> output,
        MoveNetGeometry geom,
        double minPersonScore = DefaultMinPersonScore,
        IReadOnlyList<NormalizedRect>? overlayMasks = null)
    {
        if (output.Length < OutputLength)
            throw new ArgumentException($"MoveNet output must contain at least {OutputLength} floats.", nameof(output));

        var invScale = 1.0 / geom.Scale;
        var hasMasks = overlayMasks is { Count: > 0 };
        var people = new List<PersonPose>(MaxPeople);

        for (var p = 0; p < MaxPeople; p++)
        {
            var off = p * ValuesPerPerson;
            double personScore = output[off + 55];
            if (personScore < minPersonScore)
                continue;

            var yMin = ToOrigY(output[off + 51], geom, invScale);
            var xMin = ToOrigX(output[off + 52], geom, invScale);
            var yMax = ToOrigY(output[off + 53], geom, invScale);
            var xMax = ToOrigX(output[off + 54], geom, invScale);

            var boxX = Math.Clamp(Math.Min(xMin, xMax), 0.0, geom.SourceWidth);
            var boxY = Math.Clamp(Math.Min(yMin, yMax), 0.0, geom.SourceHeight);
            var boxRight = Math.Clamp(Math.Max(xMin, xMax), 0.0, geom.SourceWidth);
            var boxBottom = Math.Clamp(Math.Max(yMin, yMax), 0.0, geom.SourceHeight);
            var boxW = boxRight - boxX;
            var boxH = boxBottom - boxY;

            if (boxW < 4.0 || boxH < 8.0)
                continue;

            var cxNorm = (boxX + boxW * 0.5) / geom.SourceWidth;
            var cyNorm = (boxY + boxH * 0.5) / geom.SourceHeight;
            if (hasMasks && IsMasked(cxNorm, cyNorm, overlayMasks!))
                continue;

            var keypoints = new PoseKeypoint[CocoKeypoint.Count];
            for (var k = 0; k < CocoKeypoint.Count; k++)
            {
                var ky = Math.Clamp(ToOrigY(output[off + k * 3], geom, invScale), 0.0, geom.SourceHeight);
                var kx = Math.Clamp(ToOrigX(output[off + k * 3 + 1], geom, invScale), 0.0, geom.SourceWidth);
                double ks = output[off + k * 3 + 2];
                keypoints[k] = new PoseKeypoint(kx, ky, ks);
            }

            people.Add(new PersonPose(personScore, boxX, boxY, boxW, boxH, keypoints));
        }

        people.Sort((a, b) => b.Score.CompareTo(a.Score));
        return people;
    }

    private static double ToOrigX(float xNorm, MoveNetGeometry geom, double invScale) =>
        (xNorm * geom.TensorWidth - geom.PadX) * invScale;

    private static double ToOrigY(float yNorm, MoveNetGeometry geom, double invScale) =>
        (yNorm * geom.TensorHeight - geom.PadY) * invScale;

    private static int RoundUp32(int value) => ((value + 31) / 32) * 32;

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
