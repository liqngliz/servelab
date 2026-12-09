using ServeLab.Core.Audio;
using ServeLab.Core.Detection;

namespace ServeLab.Core.Tests;

public sealed class ServeDetectionBuildingBlocksTests
{
    [Fact]
    public void MoveNetCodec_GeometryAndRoundTrip_MapsNormalizedCoordsToOriginalPixels()
    {
        var geom = MoveNetCodec.ComputeGeometry(1280, 720, maxSide: 384);
        Assert.Equal(384, geom.TensorWidth);
        Assert.Equal(224, geom.TensorHeight);
        Assert.Equal(0.3, geom.Scale, 6);
        Assert.Equal(0.0, geom.PadX, 6);
        Assert.Equal(4.0, geom.PadY, 6);

        // Place a synthetic person at x=[400..600], y=[300..600] with raised right wrist at (520, 240).
        var output = new float[MoveNetCodec.OutputLength];
        static float ToYNorm(double y, MoveNetGeometry g) => (float)((y * g.Scale + g.PadY) / g.TensorHeight);
        static float ToXNorm(double x, MoveNetGeometry g) => (float)((x * g.Scale + g.PadX) / g.TensorWidth);

        // Person 0: valid server
        output[CocoKeypoint.Nose * 3] = ToYNorm(330, geom);
        output[CocoKeypoint.Nose * 3 + 1] = ToXNorm(500, geom);
        output[CocoKeypoint.Nose * 3 + 2] = 0.8f;

        output[CocoKeypoint.LeftShoulder * 3] = ToYNorm(370, geom);
        output[CocoKeypoint.LeftShoulder * 3 + 1] = ToXNorm(470, geom);
        output[CocoKeypoint.LeftShoulder * 3 + 2] = 0.85f;

        output[CocoKeypoint.RightShoulder * 3] = ToYNorm(370, geom);
        output[CocoKeypoint.RightShoulder * 3 + 1] = ToXNorm(530, geom);
        output[CocoKeypoint.RightShoulder * 3 + 2] = 0.85f;

        output[CocoKeypoint.RightWrist * 3] = ToYNorm(240, geom);
        output[CocoKeypoint.RightWrist * 3 + 1] = ToXNorm(520, geom);
        output[CocoKeypoint.RightWrist * 3 + 2] = 0.75f;

        output[CocoKeypoint.RightAnkle * 3] = ToYNorm(590, geom);
        output[CocoKeypoint.RightAnkle * 3 + 1] = ToXNorm(510, geom);
        output[CocoKeypoint.RightAnkle * 3 + 2] = 0.7f;

        output[51] = ToYNorm(300, geom);
        output[52] = ToXNorm(400, geom);
        output[53] = ToYNorm(600, geom);
        output[54] = ToXNorm(600, geom);
        output[55] = 0.65f;

        // Person 1: sits inside top-left overlay mask -> must be filtered
        var off1 = MoveNetCodec.ValuesPerPerson;
        output[off1 + 51] = ToYNorm(10, geom);
        output[off1 + 52] = ToXNorm(20, geom);
        output[off1 + 53] = ToYNorm(80, geom);
        output[off1 + 54] = ToXNorm(120, geom);
        output[off1 + 55] = 0.90f;

        var people = MoveNetCodec.DecodeOutput(output, geom, overlayMasks: WasbBallCodec.DefaultOverlayMasks);
        Assert.Single(people);

        var p = people[0];
        Assert.InRange(p.BoxX, 399.5, 400.5);
        Assert.InRange(p.BoxY, 299.5, 300.5);
        Assert.InRange(p.BoxWidth, 199.5, 200.5);
        Assert.InRange(p.BoxHeight, 299.5, 300.5);
        Assert.InRange(p.Keypoints[CocoKeypoint.RightWrist].X, 519.5, 520.5);
        Assert.InRange(p.Keypoints[CocoKeypoint.RightWrist].Y, 239.5, 240.5);
        Assert.True(p.ArmRaiseRatio() > 0.35);
        Assert.InRange(p.FootY(), 589.5, 590.5);
    }

    [Fact]
    public void MoveNetCodec_FillInputTensor_MasksOverlayAndPadsTopBottomZero()
    {
        var geom = MoveNetCodec.ComputeGeometry(128, 72, maxSide: 64);
        Assert.Equal(64, geom.TensorWidth);
        Assert.Equal(64, geom.TensorHeight); // ceil(36/32)*32 = 64

        var rgba = new byte[128 * 72 * 4];
        for (var i = 0; i < rgba.Length; i += 4)
        {
            rgba[i] = 200;
            rgba[i + 1] = 100;
            rgba[i + 2] = 50;
            rgba[i + 3] = 255;
        }

        var tensor = new int[geom.TensorLength];
        MoveNetCodec.FillInputTensor(rgba, geom, tensor, WasbBallCodec.DefaultOverlayMasks);

        // Top padded row must be zero
        Assert.Equal(0, tensor[0]);
        Assert.Equal(0, tensor[1]);
        Assert.Equal(0, tensor[2]);

        // Center unmasked pixel should match source RGB (200, 100, 50)
        var centerIdx = ((geom.TensorHeight / 2) * geom.TensorWidth + geom.TensorWidth / 2) * 3;
        Assert.InRange(tensor[centerIdx], 199, 201);
        Assert.InRange(tensor[centerIdx + 1], 99, 101);
        Assert.InRange(tensor[centerIdx + 2], 49, 51);

        // Top-left active pixel (inside score box mask) must be zeroed
        var maskedY = (int)Math.Ceiling(geom.PadY) + 1;
        var maskedIdx = (maskedY * geom.TensorWidth + 2) * 3;
        Assert.Equal(0, tensor[maskedIdx]);
    }

    [Fact]
    public void AudioOnsetDetector_SyntheticRacketPops_DetectsExactTimesAndBracket()
    {
        const int sr = 48000;
        const double duration = 5.0;
        var samples = new float[(int)(sr * duration)];

        // Deterministic low-level ambient hum + 2 sharp 2 kHz damped pops at 1.25 s and 3.40 s
        var rng = new Random(42);
        for (var i = 0; i < samples.Length; i++)
            samples[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * 0.005);

        AddPop(samples, sr, 1.25, 0.45);
        AddPop(samples, sr, 3.40, 0.35);

        var onsets = AudioOnsetDetector.DetectOnsets(samples, sr);
        Assert.Equal(2, onsets.Count);
        Assert.InRange(Math.Abs(onsets[0].TimestampSeconds - 1.25), 0.0, 0.025);
        Assert.InRange(Math.Abs(onsets[1].TimestampSeconds - 3.40), 0.0, 0.025);

        var single = AudioOnsetDetector.FindSingleClearOnsetInBracket(onsets, 1.10, 1.40);
        Assert.NotNull(single);
        Assert.InRange(Math.Abs(single!.Value.TimestampSeconds - 1.25), 0.0, 0.025);

        // Bracket containing both pops must return null (ambiguous)
        Assert.Null(AudioOnsetDetector.FindSingleClearOnsetInBracket(onsets, 1.0, 3.6));
    }

    [Fact]
    public void EditCutDetector_SceneJump_DetectsSingleCutAndIgnoresSlowDrift()
    {
        const int w = 64;
        const int h = 64;
        var sigs = new List<FrameSignature>();

        for (var f = 0; f < 25; f++)
        {
            var rgba = new byte[w * h * 4];
            var baseColor = f < 12 ? (byte)(40 + f) : (byte)(200 - (f - 12));
            for (var i = 0; i < rgba.Length; i += 4)
            {
                rgba[i] = baseColor;
                rgba[i + 1] = baseColor;
                rgba[i + 2] = baseColor;
                rgba[i + 3] = 255;
            }
            sigs.Add(EditCutDetector.ExtractSignature(rgba, w, h, f, f * 0.2));
        }

        var cuts = EditCutDetector.DetectCuts(sigs);
        Assert.Single(cuts);
        Assert.Equal(12, cuts[0].FrameIndex);
        Assert.Equal(2.4, cuts[0].TimestampSeconds, 4);
    }

    [Fact]
    public void EditCutDetector_FixedCameraPlayerTeleport_DetectsIsolatedJumpAndIgnoresContinuousWalk()
    {
        const int w = 80;
        const int h = 48;
        var sigs = new List<FrameSignature>();

        for (var f = 0; f < 30; f++)
        {
            var rgba = new byte[w * h * 4];
            // Static court background = luma 100
            for (var i = 0; i < rgba.Length; i += 4)
            {
                rgba[i] = 100; rgba[i + 1] = 100; rgba[i + 2] = 100; rgba[i + 3] = 255;
            }

            // Small player blob (8x16) slowly drifting 1 px/frame, then teleporting cleanly at f == 15
            var px = f < 15 ? 20 + (f % 3) : 52 + (f % 2);
            for (var y = 16; y < 32; y++)
            {
                for (var x = px; x < px + 8; x++)
                {
                    var p = (y * w + x) * 4;
                    rgba[p] = 230; rgba[p + 1] = 230; rgba[p + 2] = 230;
                }
            }

            sigs.Add(EditCutDetector.ExtractSignature(rgba, w, h, f, f * 0.2));
        }

        var cuts = EditCutDetector.DetectCuts(sigs);
        Assert.Single(cuts);
        Assert.Equal(15, cuts[0].FrameIndex);
    }

    private static void AddPop(float[] samples, int sr, double tSec, double amp)
    {
        var start = (int)(tSec * sr);
        var len = (int)(0.03 * sr);
        for (var k = 0; k < len && start + k < samples.Length; k++)
        {
            var t = (double)k / sr;
            var env = Math.Exp(-t / 0.005);
            samples[start + k] += (float)(amp * env * Math.Sin(2.0 * Math.PI * 2000.0 * t));
        }
    }
}
