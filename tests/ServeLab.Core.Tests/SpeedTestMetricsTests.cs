using ServeLab.Core;

namespace ServeLab.Core.Tests;

public sealed class SpeedTestMetricsTests
{
    [Fact]
    public void ComputeMsPerFrame_AndFps_HandleNormalAndZeroInputs()
    {
        Assert.Equal(5.0, SpeedTestMetrics.ComputeMsPerFrame(320.0, 64), precision: 6);
        Assert.Equal(200.0, SpeedTestMetrics.ComputeFps(320.0, 64), precision: 6);
        Assert.Equal(0.0, SpeedTestMetrics.ComputeMsPerFrame(100.0, 0));
        Assert.Equal(0.0, SpeedTestMetrics.ComputeFps(0.0, 64));
    }

    [Fact]
    public void EstimateTenMinuteAfterServeDetection_MatchesFormula()
    {
        // 10 min @ 30 fps = 18,000 frames; 10% active = 1,800 frames; 5 fps pass 1 = 3,000 frames.
        // Decode = (3,000 + 1,800) * 2 ms = 9.6 s; Inference = 1,800 * 10 ms = 18.0 s; Total = 27.6 s.
        var est = SpeedTestMetrics.EstimateTenMinuteAfterServeDetection(
            decodeMsPerFrame: 2.0,
            inferenceMsPerFrame: 10.0,
            activeServeFraction: 0.10);

        Assert.Equal(1800, est.ActiveFrames);
        Assert.Equal(9.6, est.DecodeSeconds, precision: 6);
        Assert.Equal(18.0, est.InferenceSeconds, precision: 6);
        Assert.Equal(27.6, est.TotalSeconds, precision: 6);
    }
}
