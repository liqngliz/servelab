using System.Runtime.CompilerServices;
using ServeLab.Pipeline;

namespace ServeLab.Validation;

public sealed class NearBaselineAnalysisTests
{
    [Theory]
    [InlineData(false, 1, 2)]
    [InlineData(true, 3, 0)]
    public async Task VideoAnalysisTracksNearServesByDefaultAndLetsValidationMeasureBothEnds(
        bool includeOtherServerEnds, int analyzedCount, int excludedCount)
    {
        var input = new RecordingInput(
            new DetectedServe(0, 0.25, 0.5, CourtEnd.Near, ServeNumber.First, 0.9),
            new DetectedServe(1, 1.25, 1.5, CourtEnd.Far, ServeNumber.First, 0.9),
            new DetectedServe(2, 2.25, 2.5, CourtEnd.Unknown, ServeNumber.First, 0.9));
        var pipeline = new ServeAnalysisPipeline(input, new CourtDetector(), input, input,
            includeOtherServerEnds: includeOtherServerEnds);

        var detected = await pipeline.DetectServesAsync(input, audio: null);
        var result = await pipeline.AnalyzeVideoAsync(input, audio: null);

        Assert.Equal(3, detected.Count);
        Assert.Equal(excludedCount, result.SkippedNonNearServeCount);
        Assert.Equal(detected.Take(analyzedCount), result.DetectedServes);
        Assert.Equal(result.DetectedServes.Select(serve => serve.ServerEnd), result.Measurements.Select(m => m.Serve.ServerEnd));
        Assert.Equal(result.DetectedServes.Select(serve => (double?)serve.StartSeconds), input.ReadStarts);
    }

    [Fact]
    public async Task UnconfirmedSingleClipReturnsTheNearBaselineRequirement()
    {
        var input = new RecordingInput();
        var pipeline = new ServeAnalysisPipeline(input, new CourtDetector(), input, input);

        var result = await pipeline.AnalyzeServeClipAsync(input, audio: null);

        Assert.Equal(CourtEnd.Unknown, result.Serve.ServerEnd);
        Assert.Equal(ServeResult.Unknown, result.Result);
        Assert.Null(result.SpeedKmh);
        Assert.Equal("Serve from the baseline closest to the camera.", result.CallDetail);
    }

    private sealed class RecordingInput(params DetectedServe[] serves) : IVideoSource, IServeDetector, IBallDetector, IPoseDetector
    {
        public List<double?> ReadStarts { get; } = [];

        public Task<VideoMetadata> ProbeAsync(CancellationToken cancellationToken = default) =>
            Task.FromResult(new VideoMetadata("test", 1280, 720, 30, 3, "h264", 0, 0, 0, true));

        public async IAsyncEnumerable<VideoFrame> ReadFramesAsync(
            double? startSeconds = null, double? endSeconds = null, int? targetFps = null,
            [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            cancellationToken.ThrowIfCancellationRequested();
            ReadStarts.Add(startSeconds);
            await Task.CompletedTask;
            yield break;
        }

        public Task<IReadOnlyList<DetectedServe>> DetectServesAsync(
            IVideoSource video, IAudioSource? audio, CancellationToken cancellationToken = default) =>
            Task.FromResult<IReadOnlyList<DetectedServe>>(serves);

        public Task<IReadOnlyList<BallDetection>> DetectBallAsync(
            IReadOnlyList<VideoFrame> frames, CancellationToken cancellationToken = default) =>
            Task.FromResult<IReadOnlyList<BallDetection>>([]);

        public Task<IReadOnlyList<PoseDetection>> DetectPoseAsync(
            IReadOnlyList<VideoFrame> frames, CancellationToken cancellationToken = default) =>
            Task.FromResult<IReadOnlyList<PoseDetection>>([]);

        public ValueTask DisposeAsync() => ValueTask.CompletedTask;
    }
}
