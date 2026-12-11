namespace ServeLab.Pipeline;

/// <summary>What the browser (or a native host) found in a picked video file before decoding it.</summary>
public sealed record MediaFileInfo(
    string FileName,
    long FileSizeBytes,
    bool Supported,
    string? Error,
    string Codec,
    int Width,
    int Height,
    int DisplayWidth,
    int DisplayHeight,
    int RotationDegrees,
    int FrameCount,
    double NominalFps,
    double DurationSeconds,
    int AudioSampleRateHz,
    int AudioChannels,
    string? AudioCodec);

/// <param name="MaxPixelWidth">Frames are downscaled to at most this display width; 0 keeps full size.</param>
/// <param name="FramesPerBatch">Frames per interop call.</param>
/// <param name="InferenceBackend">onnxruntime-web execution provider: "webgpu" or "wasm".</param>
public sealed record MediaReadOptions(int MaxPixelWidth = 0, int FramesPerBatch = 16, int AudioSampleRateHz = 48000, string InferenceBackend = "webgpu");

/// <summary>An opened video file: frames (IVideoSource) and its audio track (IAudioSource), mono float PCM.</summary>
public interface IMediaFileSession : IVideoSource, IAudioSource
{
    MediaFileInfo Info { get; }

    /// <summary>Ball detector that runs on this file's frames at full resolution, whatever MaxPixelWidth the frames carry.</summary>
    IBallDetector CreateBallDetector(float scoreThreshold = 0.5f, IReadOnlyList<ServeLab.Core.Detection.NormalizedRect>? overlayMasks = null);

    /// <summary>Pose detector that runs on this file's frames at full resolution.</summary>
    IPoseDetector CreatePoseDetector(IReadOnlyList<ServeLab.Core.Detection.NormalizedRect>? overlayMasks = null);
}

public interface IMediaFileOpener
{
    /// <summary>Opens the file selected in the given file input element. Nothing leaves the device.</summary>
    Task<IMediaFileSession> OpenAsync(string fileInputElementId, MediaReadOptions options, CancellationToken cancellationToken = default);
}
