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
        if (!frame.HasFullSizePixels)
            throw new ArgumentException($"Court detection needs full-size pixels (frame {frame.Index} at {frame.TimestampSeconds:F3} s has {frame.BufferWidth}x{frame.BufferHeight} of {frame.Width}x{frame.Height}).", nameof(frame));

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

        // Probe frame 0 first; if partly occluded or suspicious lens/position, check middle/last frame for a cleaner anchor.
        var anchor = await CalibrateAsync(frames[0], cancellationToken);
        var scaleTol = frames[0].Width / 1280.0;
        var suspiciousAnchor = anchor.Camera is null ||
                               anchor.Camera.FocalLengthPx < HomographySolver.FocalScalePx(frames[0].Width, frames[0].Height) * 0.58 ||
                               anchor.Camera.Position.X > -4.5;
        if (frames.Count >= 3 && (!anchor.IsValid || anchor.DetectedGroundLines < 7 || anchor.ReprojectionResidualPx > 2.0 * scaleTol || suspiciousAnchor))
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

        // Filter wild single-frame homography jumps within the same 3 s serve clip (a camera lens cannot
        // jump >12% in focal length or >1.5 m in position mid-serve). Prefer the best consistent cluster.
        var validCams = results.Where(r => r.IsValid && r.Camera is not null).ToList();
        if (validCams.Count >= 3)
        {
            var bestAnchor = validCams
                .OrderByDescending(c =>
                {
                    var neighbors = validCams.Count(o =>
                        Math.Abs(o.Camera!.FocalLengthPx - c.Camera!.FocalLengthPx) <= c.Camera!.FocalLengthPx * 0.10 &&
                        (o.Camera!.Position - c.Camera!.Position).Length() <= 1.2);
                    var plausibleF = c.Camera!.FocalLengthPx >= HomographySolver.FocalScalePx(frames[0].Width, frames[0].Height) * 0.55 ? 2.0 : -3.0;
                    return neighbors * 3.0 + plausibleF - c.GroundResidualPx * 1.5;
                })
                .First();

            var refCam = bestAnchor.Camera!;
            for (var i = 0; i < results.Count; i++)
            {
                var r = results[i];
                if (r.IsValid && r.Camera is { } cam &&
                    (Math.Abs(cam.FocalLengthPx - refCam.FocalLengthPx) > refCam.FocalLengthPx * 0.12 ||
                     (cam.Position - refCam.Position).Length() > 1.5))
                {
                    results[i] = bestAnchor;
                }
            }
        }

        var medRes = validResiduals.Count > 0 ? validResiduals[validResiduals.Count / 2] : double.NaN;
        var (jitterPx, isStab) = CourtLineDetector.EstimateStabilizationJitter(results);
        return new CourtSequenceCalibration(results, medRes, jitterPx, isStab);
    }

    private static bool IsBetterAnchor(CourtCalibration cand, CourtCalibration cur)
    {
        if (!cand.IsValid) return false;
        if (!cur.IsValid) return true;
        static double Score(CourtCalibration c)
        {
            var plausible = c.Camera is { } cam && cam.FocalLengthPx >= HomographySolver.FocalScalePx(cam.ImageWidth, cam.ImageHeight) * 0.58 && cam.Position.X <= -4.5 ? 4.0 : -4.0;
            return c.DetectedGroundLines * 2.0 - c.ReprojectionResidualPx * 2.5 - (c.NetResidualPx ?? 8.0) + plausible;
        }
        return Score(cand) > Score(cur);
    }
}
