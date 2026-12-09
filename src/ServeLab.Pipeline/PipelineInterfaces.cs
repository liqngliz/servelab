namespace ServeLab.Pipeline;

public interface IVideoSource : IAsyncDisposable
{
    Task<VideoMetadata> ProbeAsync(CancellationToken cancellationToken = default);

    IAsyncEnumerable<VideoFrame> ReadFramesAsync(
        double? startSeconds = null,
        double? endSeconds = null,
        int? targetFps = null,
        CancellationToken cancellationToken = default);
}

public interface IAudioSource : IAsyncDisposable
{
    Task<AudioTrack?> ReadAudioAsync(CancellationToken cancellationToken = default);
}

public interface IServeDetector
{
    Task<IReadOnlyList<DetectedServe>> DetectServesAsync(
        IVideoSource video,
        IAudioSource? audio,
        CancellationToken cancellationToken = default);
}

public interface IBallDetector
{
    Task<IReadOnlyList<BallDetection>> DetectBallAsync(
        IReadOnlyList<VideoFrame> frames,
        CancellationToken cancellationToken = default);
}

public interface ICourtDetector
{
    Task<CourtCalibration> CalibrateAsync(
        VideoFrame frame,
        CancellationToken cancellationToken = default);
}

public interface IPoseDetector
{
    Task<IReadOnlyList<PoseDetection>> DetectPoseAsync(
        IReadOnlyList<VideoFrame> frames,
        CancellationToken cancellationToken = default);
}

public interface IServeAnalysisPipeline
{
    Task<IReadOnlyList<DetectedServe>> DetectServesAsync(
        IVideoSource video,
        IAudioSource? audio,
        CancellationToken cancellationToken = default);

    Task<VideoAnalysisResult> AnalyzeVideoAsync(
        IVideoSource video,
        IAudioSource? audio,
        CancellationToken cancellationToken = default);

    Task<ServeMeasurement> AnalyzeServeClipAsync(
        IVideoSource video,
        IAudioSource? audio,
        CancellationToken cancellationToken = default);
}
