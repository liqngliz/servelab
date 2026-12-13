using ServeLab.Core.Calibration;

namespace ServeLab.Pipeline;

/// <summary>
/// One camera for every frame: a player-assisted calibration (ManualCourtCalibration) applied to a stationary view.
/// A pan, zoom or cut makes it wrong; the player calibrates one uninterrupted view at a time.
/// </summary>
public sealed class FixedCourtSequenceDetector(CameraModel camera, double residualPx) : ICourtSequenceDetector
{
    public CameraModel Camera { get; } = camera;

    public Task<CourtSequenceCalibration> CalibrateSequenceAsync(IReadOnlyList<VideoFrame> frames, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        var sample = new CourtDetectionResult(Camera, Camera.ComputeGroundHomography(), residualPx, null, 0, 0, false, true, "manual");
        return Task.FromResult(new CourtSequenceCalibration(frames.Select(_ => sample).ToArray(), residualPx, 0, false));
    }
}
