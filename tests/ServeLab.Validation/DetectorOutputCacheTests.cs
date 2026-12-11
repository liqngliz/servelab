using ServeLab.Pipeline;

namespace ServeLab.Validation;

public sealed class DetectorOutputCacheTests
{
    [Fact]
    public async Task DetectorOutputsReuseOnlyMatchingInputsAndParameters()
    {
        var root = Directory.CreateTempSubdirectory();
        try
        {
            var path = Path.Combine(root.FullName, "source");
            await File.WriteAllBytesAsync(path, [1]);
            var originalSource = await DetectorOutputCache.HashFileAsync(path);
            await File.WriteAllBytesAsync(path, [2]);
            var changedSource = await DetectorOutputCache.HashFileAsync(path);
            var frame = new VideoFrame(0, 0.0, 1, 1, new byte[] { 1, 2, 3, 255 });
            var anotherFrame = frame with { RgbaPixels = new byte[] { 1, 2, 4, 255 } };
            var calls = 0;
            Task<string[]> Calculate() => Task.FromResult(new[] { (++calls).ToString() });
            Task<string[]> Get(string source, string model, float threshold, VideoFrame input) =>
                new DetectorOutputCache(root.FullName, source).GetAsync(
                    "ball", new { model, threshold }, [input], Calculate, CancellationToken.None);

            Assert.Equal(["1"], await Get(originalSource, "model-a", 0.5f, frame));
            Assert.Equal(["1"], await Get(originalSource, "model-a", 0.5f, frame));
            Assert.Equal(["2"], await Get(changedSource, "model-a", 0.5f, frame));
            Assert.Equal(["3"], await Get(originalSource, "model-b", 0.5f, frame));
            Assert.Equal(["4"], await Get(originalSource, "model-a", 0.4f, frame));
            Assert.Equal(["5"], await Get(originalSource, "model-a", 0.5f, anotherFrame));
        }
        finally
        {
            root.Delete(recursive: true);
        }
    }
}
