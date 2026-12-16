using ServeLab.Core.Detection;

namespace ServeLab.Core.Tests;

public sealed class WasbBallCodecTests
{
    [Fact]
    public void FillInputTensor_NormalizesRgbAndAppliesOverlayMask()
    {
        const int w = 64;
        const int h = 36; // 16:9
        var frame = new byte[w * h * 4];
        for (var i = 0; i < w * h; i++)
        {
            frame[i * 4] = 255;     // R = 1.0
            frame[i * 4 + 1] = 128; // G ~ 0.502
            frame[i * 4 + 2] = 0;   // B = 0.0
            frame[i * 4 + 3] = 255;
        }

        var masks = new[] { new NormalizedRect(0.0, 0.0, 0.25, 0.25) };
        var tensor = new float[WasbBallCodec.InputTensorLength];
        WasbBallCodec.FillInputTensor(frame, frame, frame, w, h, tensor, masks);

        // Top-left masked pixel (0, 0) must be black -> (0 - MeanR) / StdR
        var expectedMaskedR = -0.485f / 0.229f;
        Assert.InRange(tensor[0], expectedMaskedR - 1e-4f, expectedMaskedR + 1e-4f);

        // Center unmasked pixel (256, 144) in frame 0 & frame 2 must be (1 - MeanR) / StdR
        var centerIdx = 144 * WasbBallCodec.InputWidth + 256;
        var expectedUnmaskedR = (1.0f - 0.485f) / 0.229f;
        Assert.InRange(tensor[centerIdx], expectedUnmaskedR - 1e-4f, expectedUnmaskedR + 1e-4f);
        Assert.InRange(tensor[6 * WasbBallCodec.PlaneSize + centerIdx], expectedUnmaskedR - 1e-4f, expectedUnmaskedR + 1e-4f);
    }

    [Fact]
    public void ExtractBestCandidate_FindsWeightedSubPixelBlobAndIgnoresMaskedBlob()
    {
        var hm = new float[WasbBallCodec.PlaneSize];

        // Larger blob inside top-left mask -> must be ignored
        hm[10 * WasbBallCodec.InputWidth + 10] = 0.99f;
        hm[10 * WasbBallCodec.InputWidth + 11] = 0.99f;
        hm[11 * WasbBallCodec.InputWidth + 10] = 0.99f;
        hm[11 * WasbBallCodec.InputWidth + 11] = 0.99f;

        // Real ball blob around (256.25, 144.0) on 512x288 -> maps to (640.625, 360.0) on 1280x720
        hm[144 * WasbBallCodec.InputWidth + 256] = 0.90f;
        hm[144 * WasbBallCodec.InputWidth + 257] = 0.30f; // below threshold 0.5 -> excluded
        hm[144 * WasbBallCodec.InputWidth + 255] = 0.60f; // above threshold -> shifts centroid left

        var candidate = WasbBallCodec.ExtractBestCandidate(
            hm,
            srcWidth: 1280,
            srcHeight: 720,
            scoreThreshold: 0.5f,
            overlayMasks: WasbBallCodec.DefaultOverlayMasks);

        Assert.NotNull(candidate);
        var expectedHmX = (255.0 * 0.60 + 256.0 * 0.90) / 1.50;
        var expectedOrigX = expectedHmX * (1280.0 / 512.0);
        Assert.InRange(candidate!.Value.X, expectedOrigX - 1e-4, expectedOrigX + 1e-4);
        Assert.InRange(candidate.Value.Y, 360.0 - 1e-4, 360.0 + 1e-4);
        Assert.Equal(2, candidate.Value.AreaPixels);
    }

    [Fact]
    public void ExtractBestCandidate_ReturnsNullBelowThreshold()
    {
        var hm = new float[WasbBallCodec.PlaneSize];
        hm[100 * WasbBallCodec.InputWidth + 200] = 0.49f;

        Assert.Null(WasbBallCodec.ExtractBestCandidate(hm, 1280, 720));
    }

    // HANDOFF.md section 2: player uploads pass no masks, so a ball inside each broadcast corner still counts;
    // the broadcast masks (benchmark footage only) drop it, both in the input tensor and in the decoded blobs.
    [Theory]
    [InlineData(0.10, 0.07)] // score box
    [InlineData(0.90, 0.20)] // shot card / mini court
    [InlineData(0.92, 0.95)] // logo
    public void BallInBroadcastCorner_SurvivesWithoutMasks(double nx, double ny)
    {
        Assert.Contains(WasbBallCodec.DefaultOverlayMasks, m => m.ContainsNormalized(nx, ny));
        var (hx, hy) = ((int)(nx * WasbBallCodec.InputWidth), (int)(ny * WasbBallCodec.InputHeight));
        var hm = new float[WasbBallCodec.PlaneSize];
        hm[hy * WasbBallCodec.InputWidth + hx] = 0.9f;

        var kept = WasbBallCodec.ExtractBestCandidate(hm, 1280, 720, 0.5f, []);
        Assert.NotNull(kept);
        Assert.Null(WasbBallCodec.ExtractBestCandidate(hm, 1280, 720, 0.5f, WasbBallCodec.DefaultOverlayMasks));

        const int w = 64, h = 36;
        var frame = Enumerable.Repeat((byte)255, w * h * 4).ToArray();
        var tensor = new float[WasbBallCodec.InputTensorLength];
        var idx = hy * WasbBallCodec.InputWidth + hx;
        WasbBallCodec.FillInputTensor(frame, frame, frame, w, h, tensor, []);
        Assert.InRange(tensor[idx], (1.0f - 0.485f) / 0.229f - 1e-3f, (1.0f - 0.485f) / 0.229f + 1e-3f);
        WasbBallCodec.FillInputTensor(frame, frame, frame, w, h, tensor, WasbBallCodec.DefaultOverlayMasks);
        Assert.InRange(tensor[idx], -0.485f / 0.229f - 1e-3f, -0.485f / 0.229f + 1e-3f);
    }
}
