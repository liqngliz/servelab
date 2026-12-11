using ServeLab.Core.Calibration;
using ServeLab.Core.Detection;
using ServeLab.Pipeline;

namespace ServeLab.Validation;

internal sealed class CachedValidationBallDetector(
    DetectorOutputCache cache, OnnxWasbBallDetector detector, string modelHash) : IBallDetector
{
    public Task<IReadOnlyList<BallDetection>> DetectBallAsync(
        IReadOnlyList<VideoFrame> frames, CancellationToken cancellationToken = default) =>
        cache.GetAsync("ball", new { modelHash, detector.CacheParameters }, frames,
            () => detector.DetectBallAsync(frames, cancellationToken), cancellationToken);

    public Task<IReadOnlyList<BallDetection>> DetectBallCandidatesAsync(
        IReadOnlyList<VideoFrame> frames, int maxCandidatesPerFrame = 3, float? scoreThreshold = null,
        CancellationToken cancellationToken = default) =>
        cache.GetAsync("ball-candidates", new { modelHash, detector.CacheParameters, maxCandidatesPerFrame, scoreThreshold }, frames,
            () => detector.DetectBallCandidatesAsync(frames, maxCandidatesPerFrame, scoreThreshold, cancellationToken), cancellationToken);

    public Task<IReadOnlyList<BallDetection>> DetectBallInCropAsync(
        IReadOnlyList<VideoFrame> frames, NormalizedRect cropRegion, int maxCandidatesPerFrame = 2, float? scoreThreshold = null,
        CancellationToken cancellationToken = default) =>
        cache.GetAsync("ball-crop", new { modelHash, detector.CacheParameters, cropRegion, maxCandidatesPerFrame, scoreThreshold }, frames,
            () => detector.DetectBallInCropAsync(frames, cropRegion, maxCandidatesPerFrame, scoreThreshold, cancellationToken), cancellationToken);

    public Task<BallStreamResult> DetectStreamAsync(
        BufferedValidationClip video, CancellationToken ct) =>
        cache.GetAsync("ball-stream", new { modelHash, detector.CacheParameters }, video.Frames,
            async () => (await detector.DetectStreamAsync(video, cancellationToken: ct)) with { ElapsedMs = 0.0 }, ct);
}

internal sealed class CachedValidationPoseDetector(
    DetectorOutputCache cache, OnnxMoveNetPoseDetector detector, string modelHash) : IPoseDetector
{
    public Task<IReadOnlyList<PoseDetection>> DetectPoseAsync(
        IReadOnlyList<VideoFrame> frames, CancellationToken cancellationToken = default) =>
        cache.GetAsync("pose", new { modelHash, detector.CacheParameters }, frames,
            () => detector.DetectPoseAsync(frames, cancellationToken), cancellationToken);
}

internal sealed class CachedValidationCourtDetector(DetectorOutputCache cache) : ICourtSequenceDetector
{
    private const int RedetectInterval = 15;
    private static readonly IReadOnlyList<NormalizedRect> Masks = WasbBallCodec.DefaultOverlayMasks;
    private static readonly object Parameters = new { Masks, RedetectInterval };
    private readonly CourtDetector _detector = new(Masks, RedetectInterval);

    public Task<CourtSequenceCalibration> CalibrateSequenceAsync(
        IReadOnlyList<VideoFrame> frames, CancellationToken cancellationToken = default) =>
        cache.GetAsync("court-sequence", Parameters, frames,
            () => _detector.CalibrateSequenceAsync(frames, cancellationToken), cancellationToken);

    public Task<CourtCalibration> CalibrateSingleFrameAsync(VideoFrame frame, CancellationToken ct) =>
        cache.GetAsync("court-frame", Parameters, [frame], () => new CourtDetector(Masks, RedetectInterval).CalibrateAsync(frame, ct), ct);
}
