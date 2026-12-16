namespace ServeLab.Pipeline;

/// <summary>What the browser (or a native host) found in a picked video file before decoding it.</summary>
/// <remarks>NominalFps is the rate the analysis sees; SourceFps the file's own rate when a cap (phones: 30 fps) drops
/// frames, else 0.</remarks>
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
    string? AudioCodec,
    double SourceFps = 0);

/// <param name="MaxPixelWidth">Frames are downscaled to at most this display width; 0 keeps full size.</param>
/// <param name="FramesPerBatch">Frames per interop call.</param>
/// <param name="InferenceBackend">onnxruntime-web execution provider: "webgpu" or "wasm".</param>
/// <param name="FullRatePixels">false: reads at the native frame rate (no target fps) return frame handles with empty
/// pixels and decode nothing; the session's detectors decode the frames they need. Reads with a target fps keep pixels.</param>
public sealed record MediaReadOptions(
    int MaxPixelWidth = 0,
    int FramesPerBatch = 16,
    int AudioSampleRateHz = 48000,
    string InferenceBackend = "webgpu",
    bool FullRatePixels = true,
    bool WasbReuse = true);

/// <summary>An opened video file: frames (IVideoSource) and its audio track (IAudioSource), mono float PCM.</summary>
public interface IMediaFileSession : IVideoSource, IAudioSource
{
    MediaFileInfo Info { get; }

    /// <summary>Ball detector that runs on this file's frames at full resolution, whatever MaxPixelWidth the frames carry.</summary>
    IBallDetector CreateBallDetector(float scoreThreshold = 0.5f, IReadOnlyList<ServeLab.Core.Detection.NormalizedRect>? overlayMasks = null);

    /// <summary>Pose detector that runs on this file's frames at full resolution.</summary>
    IPoseDetector CreatePoseDetector(IReadOnlyList<ServeLab.Core.Detection.NormalizedRect>? overlayMasks = null);

    /// <summary>Court detector that decodes full-size pixels for frames that carry none or downscaled ones.</summary>
    ICourtSequenceDetector CreateCourtDetector(IReadOnlyList<ServeLab.Core.Detection.NormalizedRect>? overlayMasks = null);

    /// <summary>Frames at the given presentation times (as earlier reads returned them), full size, in time order.</summary>
    IAsyncEnumerable<VideoFrame> ReadFramesAtAsync(IReadOnlyList<double> timestampsSeconds, CancellationToken cancellationToken = default);
}

public interface IMediaFileOpener
{
    /// <summary>Opens the file selected in the given file input element. Nothing leaves the device.</summary>
    Task<IMediaFileSession> OpenAsync(string fileInputElementId, MediaReadOptions options, CancellationToken cancellationToken = default);
}
