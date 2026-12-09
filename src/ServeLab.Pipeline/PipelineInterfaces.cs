using ServeLab.Core.Calibration;
using ServeLab.Core.Detection;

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

    /// <summary>
    /// Extracts up to maxCandidatesPerFrame ball candidates per frame (and automatically uses
    /// interleaved 30 fps temporal stride on 50-60+ fps streams so every frame gets optimal motion scale).
    /// </summary>
    Task<IReadOnlyList<BallDetection>> DetectBallCandidatesAsync(
        IReadOnlyList<VideoFrame> frames,
        int maxCandidatesPerFrame = 3,
        float? scoreThreshold = null,
        CancellationToken cancellationToken = default) =>
        DetectBallAsync(frames, cancellationToken);

    /// <summary>
    /// Pass-2 / 4K crop detection over a shared normalized crop region for a short frame span.
    /// </summary>
    Task<IReadOnlyList<BallDetection>> DetectBallInCropAsync(
        IReadOnlyList<VideoFrame> frames,
        NormalizedRect cropRegion,
        int maxCandidatesPerFrame = 2,
        float? scoreThreshold = null,
        CancellationToken cancellationToken = default) =>
        DetectBallAsync(frames, cancellationToken);
}

public interface ICourtDetector
{
    Task<CourtCalibration> CalibrateAsync(
        VideoFrame frame,
        CancellationToken cancellationToken = default);
}

public interface ICourtSequenceDetector
{
    Task<CourtSequenceCalibration> CalibrateSequenceAsync(
        IReadOnlyList<VideoFrame> frames,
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
