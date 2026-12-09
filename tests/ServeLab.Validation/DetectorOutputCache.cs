using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Serialization;
using ServeLab.Core.Calibration;
using ServeLab.Pipeline;

namespace ServeLab.Validation;

internal sealed class DetectorOutputCache(string root, string sourceHash)
{
    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        NumberHandling = JsonNumberHandling.AllowNamedFloatingPointLiterals
    };

    // Assembly identities invalidate entries when preprocessing, inference, or calibration code changes.
    private static readonly object Implementation = new
    {
        Validation = typeof(DetectorOutputCache).Module.ModuleVersionId,
        Pipeline = typeof(ServeWindowTracker).Module.ModuleVersionId,
        Core = typeof(CameraModel).Module.ModuleVersionId,
        NativeRuntime = typeof(Microsoft.ML.OnnxRuntime.InferenceSession).Module.ModuleVersionId,
        RuntimeInformation.OSDescription,
        RuntimeInformation.ProcessArchitecture,
        RuntimeInformation.FrameworkDescription
    };

    private readonly ConditionalWeakTable<VideoFrame, FrameKey> _frameKeys = new();

    public static async Task<string> HashFileAsync(string path, CancellationToken ct = default)
    {
        await using var stream = File.OpenRead(path);
        return Convert.ToHexString(await SHA256.HashDataAsync(stream, ct));
    }

    public async Task<T> GetAsync<T>(
        string operation,
        object parameters,
        IReadOnlyList<VideoFrame> frames,
        Func<Task<T>> calculate,
        CancellationToken ct) where T : class
    {
        ct.ThrowIfCancellationRequested();
        var bytes = JsonSerializer.SerializeToUtf8Bytes(new
        {
            Implementation,
            Operation = operation,
            Parameters = parameters,
            Frames = frames.Select(frame => _frameKeys.GetValue(frame, static f => new FrameKey(
                f.Index, f.TimestampSeconds, f.Width, f.Height, Convert.ToHexString(SHA256.HashData(f.RgbaPixels.Span)))))
        }, JsonOptions);
        var key = Convert.ToHexString(SHA256.HashData(bytes));
        var directory = Path.Combine(root, sourceHash);
        var path = Path.Combine(directory, key + ".json");

        try
        {
            await using var input = File.OpenRead(path);
            if (await JsonSerializer.DeserializeAsync<T>(input, JsonOptions, ct) is { } cached)
                return cached;
        }
        catch (Exception e) when (e is FileNotFoundException or DirectoryNotFoundException or JsonException)
        {
            // Missing or invalid entries can be recomputed from the local input.
        }

        var result = await calculate();
        Directory.CreateDirectory(directory);
        var tempPath = Path.Combine(directory, Guid.NewGuid().ToString("N") + ".tmp");
        try
        {
            await using (var output = File.Create(tempPath))
                await JsonSerializer.SerializeAsync(output, result, JsonOptions, ct);
            File.Move(tempPath, path, overwrite: true);
        }
        finally
        {
            File.Delete(tempPath);
        }
        return result;
    }

    private sealed record FrameKey(int Index, double Timestamp, int Width, int Height, string Pixels);
}
