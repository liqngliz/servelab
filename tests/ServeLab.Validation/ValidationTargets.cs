namespace ServeLab.Validation;

/// <summary>
/// Starting validation targets fixed from HANDOFF.md section 5 for TDD.
/// </summary>
public static class ValidationTargets
{
    // Full-video serve detection and splitting (HANDOFF.md section 5)
    public const double ContactMatchToleranceSeconds = 0.30;
    public const double MinServeRecall = 0.95;
    public const double MinServePrecision = 0.95;
    public const double MaxMedianContactErrorSeconds = 0.10;

    // Serve-clip and end-to-end measurement (HANDOFF.md section 5 + 10 Dec 2026 owner update)
    public const double SpeedAgreementToleranceKmh = 8.0;
    public const double SpeedReleaseToleranceFraction = 0.15;
    public const double MaxSingleServeSpeedErrorFraction = 0.30;
    // Label audit F027 (owner decision 11 Dec 2026, one-way correction): practice reference depths read 0.45 m too deep.
    // Scoring moves practice reference bounce depth 0.45 m toward the net and sets practice net faults to 0.00 m.
    public const double PracticeLabelDepthBiasMeters = 0.45;
    public const double MinSpeedAgreementRate = 0.80;
    public const double MinInFaultAgreementRate = 0.90;
    // Owner decision 11 Dec 2026: 0.50 -> 0.75 m. Bounce feeds landing scatter and Serve Lab seeding, not close line calls.
    public const double MaxMedianBounceErrorMeters = 0.75;

    public static IReadOnlyList<string> CheckDetectionTargets(DetectionScoreReport report)
    {
        var failures = new List<string>();
        if (report.Recall < MinServeRecall)
            failures.Add($"Recall {report.Recall:P1} < target {MinServeRecall:P0} ({report.TruePositives}/{report.TotalTruthServes})");
        if (report.Precision < MinServePrecision)
            failures.Add($"Precision {report.Precision:P1} < target {MinServePrecision:P0} ({report.TruePositives}/{report.TruePositives + report.FalsePositives})");
        if (report.MedianContactErrorSeconds is null || report.MedianContactErrorSeconds > MaxMedianContactErrorSeconds)
            failures.Add($"Median contact error {(report.MedianContactErrorSeconds?.ToString("F3") ?? "N/A")} s > target {MaxMedianContactErrorSeconds:F2} s");
        return failures;
    }

    public static IReadOnlyList<string> CheckMeasurementTargets(MeasurementScoreReport report)
    {
        var failures = new List<string>();
        if (report.ComparableSpeedCount == 0 || report.SpeedAgreementRate < MinSpeedAgreementRate)
            failures.Add($"Speed agreement (±{SpeedAgreementToleranceKmh:F0} km/h) {report.SpeedAgreementRate:P1} < target {MinSpeedAgreementRate:P0} ({report.SpeedWithinToleranceCount}/{report.ComparableSpeedCount})");
        if (report.ComparableInFaultCount == 0 || report.InFaultAgreementRate < MinInFaultAgreementRate)
            failures.Add($"In/fault agreement {report.InFaultAgreementRate:P1} < target {MinInFaultAgreementRate:P0} ({report.InFaultAgreementCount}/{report.ComparableInFaultCount})");
        if (report.ComparableBounceCount == 0 || report.MedianBounceErrorMeters is null || report.MedianBounceErrorMeters > MaxMedianBounceErrorMeters)
            failures.Add($"Median bounce error {(report.MedianBounceErrorMeters?.ToString("F3") ?? "N/A")} m > target {MaxMedianBounceErrorMeters:F2} m ({report.ComparableBounceCount} comparable)");
        return failures;
    }

    public static IReadOnlyList<string> CheckReleaseMeasurementTargets(MeasurementScoreReport report)
    {
        var failures = new List<string>();
        if (report.SpeedEligibleCount == 0 || report.SpeedWithin15PctRate < MinSpeedAgreementRate)
            failures.Add($"Speed release (±{SpeedReleaseToleranceFraction:P0}, missing=miss) {report.SpeedWithin15PctRate:P1} < target {MinSpeedAgreementRate:P0} ({report.SpeedWithin15PctCount}/{report.SpeedEligibleCount}, missing={report.SpeedMissingCount})");
        if (report.SpeedOver30PctCount > 0)
            failures.Add($"Speed outlier cap (>{MaxSingleServeSpeedErrorFraction:P0}) violated on {report.SpeedOver30PctCount} serve(s)");
        if (report.ComparableInFaultCount == 0 || report.InFaultAgreementRate < MinInFaultAgreementRate)
            failures.Add($"In/fault agreement {report.InFaultAgreementRate:P1} < target {MinInFaultAgreementRate:P0} ({report.InFaultAgreementCount}/{report.ComparableInFaultCount})");
        if (report.ComparableBounceCount == 0 || report.AdjustedMedianBounceErrorMeters is null || report.AdjustedMedianBounceErrorMeters > MaxMedianBounceErrorMeters)
            failures.Add($"Adjusted median bounce error {(report.AdjustedMedianBounceErrorMeters?.ToString("F3") ?? "N/A")} m > target {MaxMedianBounceErrorMeters:F2} m (raw={(report.MedianBounceErrorMeters?.ToString("F3") ?? "N/A")} m, n={report.ComparableBounceCount})");
        return failures;
    }
}
