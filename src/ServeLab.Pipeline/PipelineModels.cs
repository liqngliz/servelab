using ServeLab.Core.Analysis;
using ServeLab.Core.Calibration;
using ServeLab.Core.Detection;
using ServeLab.Core.Physics;

namespace ServeLab.Pipeline;

public enum CourtEnd
{
    Unknown,
    Near,
    Far
}

public enum ServeNumber
{
    Unknown,
    First,
    Second
}

public enum ServeResult
{
    Unknown,
    In,
    Fault
}

public sealed record VideoMetadata(
    string MediaId,
    int Width,
    int Height,
    double NominalFps,
    double DurationSeconds,
    string VideoCodec,
    int RotationDegrees,
    int AudioSampleRateHz,
    int AudioChannels,
    bool IsCodecSupported,
    string? UnsupportedReason = null)
{
    private bool Rotated90 => Math.Abs(RotationDegrees) % 180 == 90;

    /// <summary>Upright frame width: Width and Height are the stored (coded) size; decoders apply the rotation.</summary>
    public int DisplayWidth => Rotated90 ? Height : Width;

    /// <summary>Upright frame height.</summary>
    public int DisplayHeight => Rotated90 ? Width : Height;

    /// <summary>Orientation as the player sees it, from the stored size and rotation.</summary>
    public bool IsPortrait => DisplayHeight > DisplayWidth;
}

/// <param name="Width">Display width: the pixel space of every coordinate derived from this frame.</param>
/// <param name="Height">Display height.</param>
/// <param name="RgbaPixels">RGBA pixels of size PixelWidth x PixelHeight; empty when the source holds the pixels (browser frame handle).</param>
/// <param name="PixelWidth">Width of RgbaPixels when downscaled; 0 = Width.</param>
/// <param name="PixelHeight">Height of RgbaPixels when downscaled; 0 = Height.</param>
public sealed record VideoFrame(
    int Index,
    double TimestampSeconds,
    int Width,
    int Height,
    ReadOnlyMemory<byte> RgbaPixels,
    int PixelWidth = 0,
    int PixelHeight = 0)
{
    public int BufferWidth => PixelWidth > 0 ? PixelWidth : Width;
    public int BufferHeight => PixelHeight > 0 ? PixelHeight : Height;
    public bool HasFullSizePixels => !RgbaPixels.IsEmpty && BufferWidth == Width && BufferHeight == Height;
}

/// <summary>Progress of a running analysis. Fraction covers the whole run, 0 to 1.</summary>
public sealed record AnalysisProgress(string Stage, double Fraction);

public sealed record AudioTrack(
    int SampleRateHz,
    int Channels,
    float[] Samples);

public sealed record DetectedServe(
    double StartSeconds,
    double ContactSeconds,
    double EndSeconds,
    CourtEnd ServerEnd,
    ServeNumber ServeNumber,
    double Confidence,
    string? ServerLabel = null);

public sealed record BallDetection(
    int FrameIndex,
    double TimestampSeconds,
    double X,
    double Y,
    double Confidence,
    double? StreakAngleRad = null);

public sealed record CourtCalibration(
    int FrameIndex,
    double ReprojectionResidualPx,
    bool IsValid,
    CameraModel? Camera = null,
    double? NetResidualPx = null,
    int DetectedGroundLines = 0,
    int NetInlierCount = 0,
    bool UsedFastTracking = false,
    string? Diagnostic = null);

public sealed record PoseDetection(
    int FrameIndex,
    double TimestampSeconds,
    double Confidence,
    IReadOnlyList<PersonPose>? People = null);

public sealed record ServeMeasurement(
    DetectedServe Serve,
    double? SpeedKmh,
    double? LaunchAngleDeg,
    double? SpinRpm,
    double? ContactHeightM,
    double? BounceFromNetM,
    double? BounceFromCentreM,
    ServeResult Result,
    double TrackingCoverage,
    double? CalibrationResidualPx,
    double? SpeedErrorBarKmh = null,
    double? LaunchAngleErrorBarDeg = null,
    double? SpinErrorBarRpm = null,
    double? TopspinRpm = null,
    double? SidespinRpm = null,
    double? ContactHeightErrorBarM = null,
    bool IsNetFault = false,
    string? CallDetail = null,
    double? ReprojectionRmsPx = null,
    bool AudioContactAccepted = false,
    bool AudioBounceAccepted = false,
    IReadOnlyList<Vec3>? FittedPathWorld = null,
    double? FlightAverageSpeedKmh = null,
    double? FlightEndSpeedKmh = null,
    double? BounceSigmaNetM = null,
    double? BounceSigmaCentreM = null,
    bool IsCloseCall = false,
    ServeOverlay? Overlay = null,
    bool CameraDisputed = false,
    string? NotMeasuredReason = null,
    string? SpinNotMeasuredReason = null,
    bool ContactHeightUnreliable = false,
    string? ContactHeightNote = null);

/// <summary>Pixel point (display pixels of the source video) at a time in seconds.</summary>
public readonly record struct OverlayPoint(double T, double X, double Y);

/// <summary>A projected court line as a polyline in display pixels.</summary>
public sealed record OverlayLine(IReadOnlyList<(double X, double Y)> Points);

/// <summary>
/// What the serve review player draws over the video: court lines from the court calibration, ball detections the
/// tracker kept, and the fitted 3D path projected through the same camera. Coordinates are display pixels of a
/// <see cref="ImageWidth"/> x <see cref="ImageHeight"/> frame.
/// </summary>
public sealed record ServeOverlay(
    int ImageWidth,
    int ImageHeight,
    IReadOnlyList<OverlayLine> CourtLines,
    IReadOnlyList<OverlayPoint> Ball,
    IReadOnlyList<OverlayPoint> FittedPath,
    IReadOnlyList<OverlayCourtFrame>? CourtFrames = null,
    OverlayCamera? Camera = null);

/// <summary>Court lines through one frame's own camera (the camera can move or zoom during a serve).</summary>
public sealed record OverlayCourtFrame(double T, IReadOnlyList<OverlayLine> Lines);

/// <summary>Representative camera, for diagnostics: focal length (px) and position (m, court coordinates).</summary>
public sealed record OverlayCamera(double FocalLengthPx, double X, double Y, double Z);

public sealed record VideoAnalysisResult(
    VideoMetadata Metadata,
    IReadOnlyList<DetectedServe> DetectedServes,
    IReadOnlyList<ServeMeasurement> Measurements,
    SessionStats? Session = null,
    UploadQualityScore? Quality = null,
    int SkippedNonNearServeCount = 0);
