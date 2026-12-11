using System.Text.Json;
using ServeLab.Core.Detection;
using ServeLab.Pipeline;

namespace ServeLab.E2E;

/// <summary>
/// Replays detector calls recorded in the browser (/diagnostics/pipeline?trace=1) inside a native run.
/// Calls are matched on kind, frame times (microseconds) and crop; an unmatched call runs the native detector.
/// </summary>
internal sealed class ReplayDetectors(JsonElement calls, IBallDetector nativeBall, IPoseDetector nativePose) : IBallDetector, IPoseDetector
{
    private static readonly JsonSerializerOptions Json = new();
    private readonly Dictionary<string, JsonElement> _byKey = calls.EnumerateArray()
        .GroupBy(c => Key(c.GetProperty("Kind").GetString()!, c.GetProperty("Timestamps").EnumerateArray().Select(t => t.GetDouble()), Crop(c)))
        .ToDictionary(g => g.Key, g => g.First());

    public bool ReplayBall { get; init; }
    public bool ReplayPose { get; init; }
    public int Replayed { get; private set; }
    public int Missed { get; private set; }

    public Task<IReadOnlyList<BallDetection>> DetectBallAsync(IReadOnlyList<VideoFrame> frames, CancellationToken ct = default) =>
        Ball("ball", frames, null, () => nativeBall.DetectBallAsync(frames, ct));

    public Task<IReadOnlyList<BallDetection>> DetectBallCandidatesAsync(IReadOnlyList<VideoFrame> frames, int max = 3, float? threshold = null, CancellationToken ct = default) =>
        Ball("candidates", frames, null, () => nativeBall.DetectBallCandidatesAsync(frames, max, threshold, ct));

    public Task<IReadOnlyList<BallDetection>> DetectBallInCropAsync(IReadOnlyList<VideoFrame> frames, NormalizedRect crop, int max = 2, float? threshold = null, CancellationToken ct = default) =>
        Ball("crop", frames, crop, () => nativeBall.DetectBallInCropAsync(frames, crop, max, threshold, ct));

    public async Task<IReadOnlyList<PoseDetection>> DetectPoseAsync(IReadOnlyList<VideoFrame> frames, CancellationToken ct = default)
    {
        if (ReplayPose && _byKey.TryGetValue(Key("pose", frames.Select(f => f.TimestampSeconds), null), out var c))
        {
            Replayed++;
            return c.GetProperty("Pose").Deserialize<List<PoseDetection>>(Json)!;
        }
        if (ReplayPose) Missed++;
        return await nativePose.DetectPoseAsync(frames, ct);
    }

    private async Task<IReadOnlyList<BallDetection>> Ball(string kind, IReadOnlyList<VideoFrame> frames, NormalizedRect? crop, Func<Task<IReadOnlyList<BallDetection>>> native)
    {
        if (ReplayBall && _byKey.TryGetValue(Key(kind, frames.Select(f => f.TimestampSeconds), crop), out var c))
        {
            Replayed++;
            return c.GetProperty("Ball").Deserialize<List<BallDetection>>(Json)!;
        }
        if (ReplayBall) Missed++;
        return await native();
    }

    private static NormalizedRect? Crop(JsonElement c) =>
        c.GetProperty("Crop").ValueKind == JsonValueKind.Object ? c.GetProperty("Crop").Deserialize<NormalizedRect>(Json) : null;

    private static string Key(string kind, IEnumerable<double> times, NormalizedRect? crop) =>
        $"{kind}|{string.Join(",", times.Select(t => Math.Round(t * 1e6)))}|{(crop is { } r ? $"{r.X:F4},{r.Y:F4},{r.Width:F4},{r.Height:F4}" : "")}";
}

internal sealed class ReplayAudioSource(string base64) : IAudioSource
{
    public Task<AudioTrack?> ReadAudioAsync(CancellationToken cancellationToken = default)
    {
        var bytes = Convert.FromBase64String(base64);
        var samples = new float[bytes.Length / 4];
        Buffer.BlockCopy(bytes, 0, samples, 0, samples.Length * 4);
        return Task.FromResult<AudioTrack?>(new AudioTrack(48000, 1, samples));
    }

    public ValueTask DisposeAsync() => ValueTask.CompletedTask;
}
