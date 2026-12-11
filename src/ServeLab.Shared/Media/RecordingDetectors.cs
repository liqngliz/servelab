using ServeLab.Core.Detection;
using ServeLab.Pipeline;

namespace ServeLab.Shared.Media;

/// <summary>One detector call as the pipeline made it: inputs (frame times, arguments) and outputs.</summary>
public sealed record DetectorCall(
    string Kind,
    double[] Timestamps,
    NormalizedRect? Crop,
    int MaxCandidates,
    float? Threshold,
    IReadOnlyList<BallDetection>? Ball,
    IReadOnlyList<PoseDetection>? Pose);

/// <summary>Diagnostics: records every call to the wrapped detectors so a native run can replay them.</summary>
public sealed class DetectorRecorder
{
    public List<DetectorCall> Calls { get; } = [];

    public IBallDetector Wrap(IBallDetector inner) => new Ball(this, inner);

    public IPoseDetector Wrap(IPoseDetector inner) => new Pose(this, inner);

    private static double[] Times(IReadOnlyList<VideoFrame> frames) => frames.Select(f => f.TimestampSeconds).ToArray();

    private sealed class Ball(DetectorRecorder r, IBallDetector inner) : IBallDetector
    {
        public async Task<IReadOnlyList<BallDetection>> DetectBallAsync(IReadOnlyList<VideoFrame> frames, CancellationToken ct = default)
        {
            var d = await inner.DetectBallAsync(frames, ct);
            r.Calls.Add(new("ball", Times(frames), null, 0, null, d, null));
            return d;
        }

        public async Task<IReadOnlyList<BallDetection>> DetectBallCandidatesAsync(
            IReadOnlyList<VideoFrame> frames, int maxCandidatesPerFrame = 3, float? scoreThreshold = null, CancellationToken ct = default)
        {
            var d = await inner.DetectBallCandidatesAsync(frames, maxCandidatesPerFrame, scoreThreshold, ct);
            r.Calls.Add(new("candidates", Times(frames), null, maxCandidatesPerFrame, scoreThreshold, d, null));
            return d;
        }

        public async Task<IReadOnlyList<BallDetection>> DetectBallInCropAsync(
            IReadOnlyList<VideoFrame> frames, NormalizedRect cropRegion, int maxCandidatesPerFrame = 2, float? scoreThreshold = null, CancellationToken ct = default)
        {
            var d = await inner.DetectBallInCropAsync(frames, cropRegion, maxCandidatesPerFrame, scoreThreshold, ct);
            r.Calls.Add(new("crop", Times(frames), cropRegion, maxCandidatesPerFrame, scoreThreshold, d, null));
            return d;
        }
    }

    private sealed class Pose(DetectorRecorder r, IPoseDetector inner) : IPoseDetector
    {
        public async Task<IReadOnlyList<PoseDetection>> DetectPoseAsync(IReadOnlyList<VideoFrame> frames, CancellationToken ct = default)
        {
            var d = await inner.DetectPoseAsync(frames, ct);
            r.Calls.Add(new("pose", Times(frames), null, 0, null, null, d));
            return d;
        }
    }
}
