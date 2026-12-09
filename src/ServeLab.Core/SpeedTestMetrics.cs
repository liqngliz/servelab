namespace ServeLab.Core;

public sealed record TenMinuteEstimate(
    double ActiveServeFraction,
    int ActiveFrames,
    double DecodeSeconds,
    double InferenceSeconds,
    double TotalSeconds);

public static class SpeedTestMetrics
{
    public static double ComputeMsPerFrame(double totalMs, int frames) =>
        frames > 0 && totalMs >= 0 ? totalMs / frames : 0.0;

    public static double ComputeFps(double totalMs, int frames) =>
        frames > 0 && totalMs > 0 ? frames / (totalMs / 1000.0) : 0.0;

    /// <summary>
    /// Estimates processing time for a 10-minute 30 fps video (18,000 frames) after serve detection
    /// cuts it down to active serve windows (HANDOFF.md section 3 step 3: roughly 5-10x reduction,
    /// i.e. 10%-20% active frames, plus a 5 fps first-pass decode of 3,000 frames).
    /// </summary>
    public static TenMinuteEstimate EstimateTenMinuteAfterServeDetection(
        double decodeMsPerFrame,
        double inferenceMsPerFrame,
        double activeServeFraction,
        double nominalFps = 30.0,
        double firstPassFps = 5.0)
    {
        const double videoSeconds = 600.0;
        var activeFrames = (int)Math.Round(videoSeconds * nominalFps * activeServeFraction);
        var firstPassDecodeFrames = (int)Math.Round(videoSeconds * firstPassFps);
        var decodeSeconds = (firstPassDecodeFrames + activeFrames) * decodeMsPerFrame / 1000.0;
        var inferenceSeconds = activeFrames * inferenceMsPerFrame / 1000.0;
        return new TenMinuteEstimate(
            ActiveServeFraction: activeServeFraction,
            ActiveFrames: activeFrames,
            DecodeSeconds: decodeSeconds,
            InferenceSeconds: inferenceSeconds,
            TotalSeconds: decodeSeconds + inferenceSeconds);
    }
}
