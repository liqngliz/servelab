using ServeLab.Pipeline;

namespace ServeLab.Validation;

/// <summary>
/// Milestone 2 validation pipeline wiring IVideoSource + native ONNX WASB ball detector
/// to measure real tracking coverage before Milestone 3 adds serve detection, court calibration, and physics fit.
/// </summary>
public sealed class BallTrackingValidationPipeline(OnnxWasbBallDetector ballDetector) : IServeAnalysisPipeline
{
    public async Task<IReadOnlyList<DetectedServe>> DetectServesAsync(
        IVideoSource video,
        IAudioSource? audio,
        CancellationToken cancellationToken = default)
    {
        _ = await video.ProbeAsync(cancellationToken);
        return [];
    }

    public async Task<VideoAnalysisResult> AnalyzeVideoAsync(
        IVideoSource video,
        IAudioSource? audio,
        CancellationToken cancellationToken = default)
    {
        var meta = await video.ProbeAsync(cancellationToken);
        return new VideoAnalysisResult(meta, [], []);
    }

    public async Task<ServeMeasurement> AnalyzeServeClipAsync(
        IVideoSource video,
        IAudioSource? audio,
        CancellationToken cancellationToken = default)
    {
        var meta = await video.ProbeAsync(cancellationToken);
        var stream = await ballDetector.DetectStreamAsync(video, cancellationToken: cancellationToken);

        var serve = new DetectedServe(
            StartSeconds: 0,
            ContactSeconds: meta.DurationSeconds * 0.5,
            EndSeconds: meta.DurationSeconds,
            ServerEnd: CourtEnd.Unknown,
            ServeNumber: ServeNumber.Unknown,
            Confidence: stream.Detections.Count > 0 ? stream.Detections.Average(d => d.Confidence) : 0.0);

        return new ServeMeasurement(
            Serve: serve,
            SpeedKmh: null,
            LaunchAngleDeg: null,
            SpinRpm: null,
            ContactHeightM: null,
            BounceFromNetM: null,
            BounceFromCentreM: null,
            Result: ServeResult.Unknown,
            TrackingCoverage: stream.Coverage,
            CalibrationResidualPx: null);
    }
}
