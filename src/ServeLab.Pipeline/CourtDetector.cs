using ServeLab.Core.Calibration;
using ServeLab.Core.Detection;

namespace ServeLab.Pipeline;

/// <summary>
/// Pure C# ICourtDetector wrapping CourtLineDetector with stateful per-frame line-following
/// and periodic full re-detection (HANDOFF.md section 3 step 4).
/// </summary>
public sealed class CourtDetector(
    IReadOnlyList<NormalizedRect>? overlayMasks = null,
    int fullRedetectIntervalFrames = 15) : ICourtDetector, ICourtSequenceDetector
{
    private readonly IReadOnlyList<NormalizedRect> _overlayMasks = overlayMasks ?? WasbBallCodec.DefaultOverlayMasks;
    private CameraModel? _lastCamera;
    private int _framesSinceFullDetect;

    public void ResetTracking()
    {
        _lastCamera = null;
        _framesSinceFullDetect = 0;
    }

    public Task<CourtCalibration> CalibrateAsync(
        VideoFrame frame,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();

        var usePrior = _lastCamera is not null && _framesSinceFullDetect < fullRedetectIntervalFrames;
        var result = CourtLineDetector.DetectCourt(
            frame.RgbaPixels.Span,
            frame.Width,
            frame.Height,
            priorCamera: usePrior ? _lastCamera : null,
            overlayMasks: _overlayMasks);

        if (result.IsValid && result.Camera is not null)
        {
            _lastCamera = result.Camera;
            _framesSinceFullDetect = result.UsedFastTracking ? _framesSinceFullDetect + 1 : 0;
        }
        else
        {
            _lastCamera = null;
            _framesSinceFullDetect = 0;
        }

        return Task.FromResult(new CourtCalibration(
            FrameIndex: frame.Index,
            ReprojectionResidualPx: result.GroundResidualPx,
            IsValid: result.IsValid,
            Camera: result.Camera,
            NetResidualPx: result.NetResidualPx,
            DetectedGroundLines: result.DetectedGroundLines,
            NetInlierCount: result.NetInlierCount,
            UsedFastTracking: result.UsedFastTracking,
            Diagnostic: result.Diagnostic));
    }

    /// <summary>
    /// Calibrates a sequence of frames (e.g. a serve window) and checks static-point jitter for stabilisation.
    /// If frame 0 has a player occluding court lines (high residual or fewer lines), probes middle/end frames
    /// to pick a clean initial anchor before fast-tracking the sequence.
    /// </summary>
    public async Task<CourtSequenceCalibration> CalibrateSequenceAsync(
        IReadOnlyList<VideoFrame> frames,
        CancellationToken cancellationToken = default)
    {
        ResetTracking();
        if (frames.Count == 0)
            return new CourtSequenceCalibration([], double.NaN, 0.0, false);

        // Probe frame 0 first; if partly occluded (high residual or <7 lines), check middle/last frame for a cleaner anchor.
        var anchor = await CalibrateAsync(frames[0], cancellationToken);
        var scaleTol = frames[0].Width / 1280.0;
        if (frames.Count >= 3 && (!anchor.IsValid || anchor.DetectedGroundLines < 7 || anchor.ReprojectionResidualPx > 2.0 * scaleTol))
        {
            foreach (var probeIdx in new[] { frames.Count / 2, frames.Count - 1 })
            {
                ResetTracking();
                var cand = await CalibrateAsync(frames[probeIdx], cancellationToken);
                if (IsBetterAnchor(cand, anchor))
                    anchor = cand;
            }
        }

        var results = new List<CourtDetectionResult>(frames.Count);
        _lastCamera = anchor.IsValid ? anchor.Camera : null;
        _framesSinceFullDetect = 0;

        for (var i = 0; i < frames.Count; i++)
        {
            var cal = frames[i].Index == anchor.FrameIndex && anchor.IsValid
                ? anchor
                : await CalibrateAsync(frames[i], cancellationToken);
            results.Add(new CourtDetectionResult(
                cal.Camera,
                cal.Camera?.ComputeGroundHomography(),
                cal.ReprojectionResidualPx,
                cal.NetResidualPx,
                cal.DetectedGroundLines,
                cal.NetInlierCount,
                cal.UsedFastTracking,
                cal.IsValid,
                cal.Diagnostic));
        }

        var validResiduals = results
            .Where(r => r.IsValid && double.IsFinite(r.GroundResidualPx))
            .Select(r => r.GroundResidualPx)
            .OrderBy(v => v)
            .ToList();

        var medRes = validResiduals.Count > 0 ? validResiduals[validResiduals.Count / 2] : double.NaN;
        var (jitterPx, isStab) = CourtLineDetector.EstimateStabilizationJitter(results);
        return new CourtSequenceCalibration(results, medRes, jitterPx, isStab);
    }

    private static bool IsBetterAnchor(CourtCalibration cand, CourtCalibration cur)
    {
        if (!cand.IsValid) return false;
        if (!cur.IsValid) return true;
        var candScore = cand.DetectedGroundLines * 2.0 - cand.ReprojectionResidualPx * 2.5 - (cand.NetResidualPx ?? 8.0);
        var curScore = cur.DetectedGroundLines * 2.0 - cur.ReprojectionResidualPx * 2.5 - (cur.NetResidualPx ?? 8.0);
        return candScore > curScore;
    }
}
