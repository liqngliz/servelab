using System.Runtime.CompilerServices;
using ServeLab.Pipeline;

namespace ServeLab.Validation;

public sealed class ValidationSkeletonTests
{
    [Fact]
    public async Task StubPipeline_ReturnsEmptyDetectionsAndUnknownClipMeasurement()
    {
        var pipeline = new StubServeAnalysisPipeline();
        await using var source = new FakeVideoSource("serve-001", durationSeconds: 2.4);

        var serves = await pipeline.DetectServesAsync(source, audio: null);
        var measurement = await pipeline.AnalyzeServeClipAsync(source, audio: null);

        Assert.Empty(serves);
        Assert.Equal(ServeResult.Unknown, measurement.Result);
        Assert.Null(measurement.SpeedKmh);
        Assert.Equal(0, measurement.TrackingCoverage);
    }

    private sealed class FakeVideoSource(string mediaId, double durationSeconds) : IVideoSource
    {
        public Task<VideoMetadata> ProbeAsync(CancellationToken cancellationToken = default) =>
            Task.FromResult(new VideoMetadata(
                MediaId: mediaId,
                Width: 1280,
                Height: 720,
                NominalFps: 30,
                DurationSeconds: durationSeconds,
                VideoCodec: "avc1",
                RotationDegrees: 0,
                AudioSampleRateHz: 44100,
                AudioChannels: 2,
                IsCodecSupported: true));

        public async IAsyncEnumerable<VideoFrame> ReadFramesAsync(
            double? startSeconds = null,
            double? endSeconds = null,
            int? targetFps = null,
            [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            await Task.CompletedTask;
            yield break;
        }

        public ValueTask DisposeAsync() => ValueTask.CompletedTask;
    }
}
