using ServeLab.Core.Calibration;
using ServeLab.Core.Physics;

namespace ServeLab.Core.Analysis;

public enum QualityTier
{
    Low,
    Medium,
    High
}

public sealed record UploadQualityInput(
    int Width,
    int Height,
    double NominalFps,
    CameraModel? RepresentativeCamera,
    double? MedianCalibrationResidualPx,
    bool IsStabilizedOrHandheld,
    double MeanTrackingCoverage,
    double AudioContactAcceptedRate,
    double AudioBounceAcceptedRate,
    double? MedianSpinSigmaRpm);

public sealed record UploadQualityScore(
    int Score,
    QualityTier Tier,
    bool ShowSpinAsCategoryOnly,
    double? EstimatedBallPixelsAtNet,
    IReadOnlyList<string> Limitations,
    IReadOnlyList<string> FilmingTips);

/// <summary>
/// Per-upload quality score built from resolution, fps, ball pixel size, tracking coverage,
/// calibration residual, audio status, and camera view (HANDOFF.md section 3 step 12).
/// </summary>
public static class QualityScorer
{
    private const double BallDiameterM = 2.0 * PhysicsConstants.Radius; // 0.067 m

    /// <summary>
    /// Closest tested camera distance behind the near baseline (m): every validated recording sits 5.9-6.7 m back,
    /// and the court detector already treats a camera nearer than this as suspicious (owner decision 13 Dec 2026:
    /// film at a minimum distance instead of supporting close placement).
    /// </summary>
    public const double MinCameraDistanceBehindBaselineM = 4.5;

    public const string CameraDistanceTip = "Put the tripod about 6 m behind the baseline, slightly off-centre.";

    /// <summary>
    /// Supported camera height range (m). Owner decision 14 Dec 2026: valid from 1.2 m. Validated footage spans 1.5-2.9 m;
    /// 1.2 m rests on the reference/camera_heights.py simulation (HANDOFF.md section 6), not on footage.
    /// </summary>
    public const double MinCameraHeightM = 1.2;
    public const double MaxCameraHeightM = 3.8;

    public const string CameraHeightTip = "Put the camera 1.2-3 m high on a tripod.";

    /// <summary>True when a calibrated camera stands closer to the near baseline than the tested minimum.</summary>
    public static bool IsCameraTooClose(double cameraXMetres) => cameraXMetres > -MinCameraDistanceBehindBaselineM;

    public static string SpinCategory(double topspinRpm) => topspinRpm switch
    {
        < 600.0 => "Flat",
        < 1600.0 => "Medium",
        _ => "Heavy"
    };

    public static UploadQualityScore Score(UploadQualityInput input)
    {
        var score = 100.0;
        var limitations = new List<string>();
        var tips = new List<string>();

        // 1. Resolution
        var minDim = Math.Min(input.Width, input.Height);
        if (minDim < 720)
        {
            score -= 22.0;
            limitations.Add($"Low video resolution ({input.Width}x{input.Height}).");
            tips.Add("Record at 1080p or higher so the ball spans more pixels.");
        }
        else if (minDim < 1080)
        {
            score -= 8.0;
            limitations.Add($"720p video ({input.Width}x{input.Height}) limits spin precision.");
            tips.Add("Use 1080p30 or 1080p60 when available.");
        }

        // 2. Frame rate
        if (input.NominalFps < 24.0)
        {
            score -= 22.0;
            limitations.Add($"Low frame rate ({input.NominalFps:F0} fps).");
            tips.Add("Record at 30 fps or 60 fps.");
        }
        else if (input.NominalFps < 50.0)
        {
            score -= 4.0;
        }

        // 3. Ball pixel size at the net + 7. Camera view (HANDOFF.md step 10)
        double? ballPxAtNet = null;
        if (input.RepresentativeCamera is { } cam)
        {
            var netCenter = new Vec3(CourtGeometry.XNet, 0.0, 1.3);
            var dist = (netCenter - cam.Position).Length();
            if (dist > 1.0)
                ballPxAtNet = cam.FocalLengthPx * BallDiameterM / dist;

            if (ballPxAtNet is < 4.0)
            {
                score -= 18.0;
                limitations.Add($"Ball is small at the net ({ballPxAtNet:F1} px).");
                tips.Add("Record at 1080p or higher and avoid the ultra-wide lens.");
            }
            else if (ballPxAtNet is < 5.5)
            {
                score -= 6.0;
            }

            if (cam.Position.X < -6.5)
            {
                score -= 8.0;
                limitations.Add($"Camera is far behind baseline ({-cam.Position.X:F1} m).");
                tips.Add(CameraDistanceTip);
            }
            else if (IsCameraTooClose(cam.Position.X))
            {
                score -= 15.0;
                limitations.Add($"Camera is {Math.Max(0.0, -cam.Position.X):F1} m behind the baseline; closer than {MinCameraDistanceBehindBaselineM:F1} m is untested.");
                tips.Add(CameraDistanceTip);
            }

            if (cam.Position.Z < MinCameraHeightM || cam.Position.Z > MaxCameraHeightM)
            {
                score -= 8.0;
                limitations.Add($"Camera height ({cam.Position.Z:F1} m) is outside the supported {MinCameraHeightM:F1}-{MaxCameraHeightM:F1} m range.");
                tips.Add(CameraHeightTip);
            }
        }
        else
        {
            score -= 25.0;
            limitations.Add("Court calibration failed on this clip.");
            tips.Add("Keep both baselines, sidelines, and net posts unobstructed in frame.");
        }

        // 4. Tracking coverage
        if (input.MeanTrackingCoverage < 0.55)
        {
            score -= 22.0;
            limitations.Add($"Low ball tracking coverage ({input.MeanTrackingCoverage:P0}).");
            tips.Add("Film in good light with contrast behind the server and avoid heavy video compression.");
        }
        else if (input.MeanTrackingCoverage < 0.80)
        {
            score -= 10.0;
            limitations.Add($"Partial ball tracking coverage ({input.MeanTrackingCoverage:P0}).");
        }

        // 5. Court calibration residual + stabilization
        if (input.MedianCalibrationResidualPx is { } resPx && double.IsFinite(resPx))
        {
            var res720 = resPx * (720.0 / Math.Max(1, input.Height));
            if (res720 > 3.0)
            {
                score -= 14.0;
                limitations.Add($"Court line calibration residual is high ({res720:F1} px@720p).");
                tips.Add("Keep court lines clear of shadows/glare and use a steady tripod.");
            }
            else if (res720 > 1.8)
            {
                score -= 5.0;
            }
        }

        if (input.IsStabilizedOrHandheld)
        {
            score -= 8.0;
            limitations.Add("Handheld motion or digital video stabilization detected.");
            tips.Add("Use a steady tripod and disable electronic stabilization if possible.");
        }

        // 6. Audio status
        if (input.AudioContactAcceptedRate < 0.25 && input.AudioBounceAcceptedRate < 0.25)
        {
            score -= 10.0;
            limitations.Add("Hit/bounce audio transients unavailable or blunted (using frames-only timing).");
            tips.Add("Keep phone microphone uncovered and disable aggressive noise cancellation if possible.");
        }
        else if (input.AudioBounceAcceptedRate < 0.25)
        {
            score -= 4.0;
        }

        var clamped = Math.Clamp((int)Math.Round(score), 0, 100);
        var tier = clamped >= 75 ? QualityTier.High : clamped >= 50 ? QualityTier.Medium : QualityTier.Low;
        var spinAsCategory = tier == QualityTier.Low || (input.MedianSpinSigmaRpm is > 650.0);

        if (spinAsCategory && limitations.Count == 0)
            limitations.Add("Spin uncertainty is high for this camera/format; showing flat/medium/heavy category.");
        if (tips.Count == 0)
            tips.Add("Good filming setup (steady back view, clear lines, high coverage).");

        return new UploadQualityScore(
            Score: clamped,
            Tier: tier,
            ShowSpinAsCategoryOnly: spinAsCategory,
            EstimatedBallPixelsAtNet: ballPxAtNet,
            Limitations: limitations,
            FilmingTips: tips);
    }
}
