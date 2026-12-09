namespace ServeLab.Pipeline;

/// <summary>
/// Deterministic stub pipeline used for validation harness TDD baseline before CV/ML stages exist.
/// </summary>
public sealed class StubServeAnalysisPipeline : IServeAnalysisPipeline, IServeDetector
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
        var metadata = await video.ProbeAsync(cancellationToken);
        return new VideoAnalysisResult(metadata, [], []);
    }

    public async Task<ServeMeasurement> AnalyzeServeClipAsync(
        IVideoSource video,
        IAudioSource? audio,
        CancellationToken cancellationToken = default)
    {
        var metadata = await video.ProbeAsync(cancellationToken);
        var serve = new DetectedServe(
            StartSeconds: 0,
            ContactSeconds: metadata.DurationSeconds * 0.5,
            EndSeconds: metadata.DurationSeconds,
            ServerEnd: CourtEnd.Unknown,
            ServeNumber: ServeNumber.Unknown,
            Confidence: 0);

        return new ServeMeasurement(
            Serve: serve,
            SpeedKmh: null,
            LaunchAngleDeg: null,
            SpinRpm: null,
            ContactHeightM: null,
            BounceFromNetM: null,
            BounceFromCentreM: null,
            Result: ServeResult.Unknown,
            TrackingCoverage: 0,
            CalibrationResidualPx: null);
    }
}
