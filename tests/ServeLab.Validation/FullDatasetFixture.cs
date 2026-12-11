using System.Diagnostics;
using System.Runtime.CompilerServices;
using ServeLab.Pipeline;

namespace ServeLab.Validation;

[CollectionDefinition(Name, DisableParallelization = true)]
public sealed class FullDatasetCollection : ICollectionFixture<FullDatasetFixture>
{
    public const string Name = "FullDataset";
}

public sealed class FullDatasetFixture
{
    internal const int MaxWorkers = 4;

    private readonly Lazy<FullDatasetInputs> _inputs = new(CreateInputs);
    private readonly Lazy<Task<FullDatasetClipResults>> _clips;

    public FullDatasetFixture()
    {
        _clips = new(() => TrackClipsAsync(Inputs));
    }

    internal FullDatasetInputs Inputs => _inputs.Value;

    internal Task<FullDatasetClipResults> GetClipsAsync() => _clips.Value;

    private static FullDatasetInputs CreateInputs()
    {
        var paths = ValidationPaths.Discover();
        var index = ValidationDataset.LoadServeIndexWithCorrections(paths.ServeIndexCsvPath, paths.CorrectionsCsvPath);
        var shots = ValidationDataset.LoadShotTimesWithCorrections(paths.ShotTimesCsvPath, paths.CorrectionsCsvPath);
        var manifest = ValidationDataset.StageBlindMedia(paths, index, shots);
        return new(paths, index, shots, manifest);
    }

    private static async Task<FullDatasetClipResults> TrackClipsAsync(FullDatasetInputs inputs)
    {
        var paths = inputs.Paths;
        var clips = inputs.Manifest.Clips;
        var sw = Stopwatch.StartNew();
        var ballHash = DetectorOutputCache.HashFileAsync(paths.WasbOnnxModelPath);
        var poseHash = DetectorOutputCache.HashFileAsync(paths.MoveNetOnnxModelPath);
        await Task.WhenAll(ballHash, poseHash);
        var results = new FullDatasetClipResult[clips.Count];

        await Parallel.ForEachAsync(Enumerable.Range(0, MaxWorkers),
            new ParallelOptions { MaxDegreeOfParallelism = MaxWorkers }, async (worker, ct) =>
            {
                using var ball = new OnnxWasbBallDetector(paths.WasbOnnxModelPath);
                using var pose = new OnnxMoveNetPoseDetector(paths.MoveNetOnnxModelPath);
                for (var i = worker; i < clips.Count; i += MaxWorkers)
                {
                    var clip = clips[i];
                    await using var source = new FfprobeVideoSource(clip.NeutralId, clip.NeutralPath);
                    await using var audioSource = new FfmpegAudioSource(clip.NeutralPath);
                    var sourceHash = await DetectorOutputCache.HashFileAsync(clip.NeutralPath, ct);
                    var cache = new DetectorOutputCache(paths.DetectorCacheRoot, sourceHash);
                    var cachedBall = new CachedValidationBallDetector(cache, ball, await ballHash);
                    var cachedPose = new CachedValidationPoseDetector(cache, pose, await poseHash);
                    var tracker = new ServeWindowTracker(new CachedValidationCourtDetector(cache), cachedBall, cachedPose);
                    await using var video = await BufferedValidationClip.ReadAsync(source, ct);
                    var audio = await audioSource.ReadAudioAsync(ct);

                    // The historical ball sweep uses consecutive triples. The tracker interleaves at high FPS.
                    // At ordinary frame rates their matching triples can share inference, then decode at each threshold.
                    ball.SetFullFrameInferenceReuse(video.Metadata.NominalFps <= 45);
                    try
                    {
                        var rawBall = await cachedBall.DetectStreamAsync(video, ct);
                        var tracked = await tracker.TrackServeWindowAsync(video, audio, cancellationToken: ct);
                        results[i] = new(clip.NeutralId, rawBall, tracked);
                    }
                    finally
                    {
                        ball.SetFullFrameInferenceReuse(false);
                    }
                }
            });

        return new(results.ToDictionary(result => result.NeutralId, StringComparer.Ordinal), sw.Elapsed);
    }
}

internal sealed record FullDatasetInputs(
    ValidationPaths Paths, IReadOnlyList<ServeIndexRow> Index, IReadOnlyList<ShotTimeRow> Shots, BlindManifest Manifest);

internal sealed record FullDatasetClipResult(string NeutralId, BallStreamResult RawBall, TrackedServeWindow Tracked);

internal sealed record FullDatasetClipResults(IReadOnlyDictionary<string, FullDatasetClipResult> ById, TimeSpan Elapsed);

// Only the short neutral benchmark clips are buffered. Seeked reads still use the original decoder.
internal sealed class BufferedValidationClip(
    IVideoSource source, VideoMetadata metadata, IReadOnlyList<VideoFrame> frames) : IVideoSource
{
    public VideoMetadata Metadata { get; } = metadata;
    public IReadOnlyList<VideoFrame> Frames { get; } = frames;

    public static async Task<BufferedValidationClip> ReadAsync(IVideoSource source, CancellationToken ct)
    {
        var metadata = await source.ProbeAsync(ct);
        var frames = new List<VideoFrame>();
        await foreach (var frame in source.ReadFramesAsync(cancellationToken: ct))
            frames.Add(frame);
        return new(source, metadata, frames);
    }

    public Task<VideoMetadata> ProbeAsync(CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return Task.FromResult(Metadata);
    }

    public async IAsyncEnumerable<VideoFrame> ReadFramesAsync(
        double? startSeconds = null, double? endSeconds = null, int? targetFps = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        if (startSeconds.HasValue || endSeconds.HasValue || targetFps.HasValue)
        {
            await foreach (var frame in source.ReadFramesAsync(startSeconds, endSeconds, targetFps, cancellationToken))
                yield return frame;
            yield break;
        }

        foreach (var frame in Frames)
        {
            cancellationToken.ThrowIfCancellationRequested();
            yield return frame;
        }
    }

    public ValueTask DisposeAsync() => ValueTask.CompletedTask;
}
