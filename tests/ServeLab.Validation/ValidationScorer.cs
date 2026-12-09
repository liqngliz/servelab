using System.Text;
using ServeLab.Pipeline;

namespace ServeLab.Validation;

public sealed record MatchedServePair(
    ShotTimeRow Truth,
    DetectedServe Detected,
    double ContactErrorSeconds,
    bool CoversHitAndBounce);

public sealed record FarEndDetectionMetrics(
    int TotalFarEndServes,
    int MatchedFarEndServes,
    double Recall,
    double? MedianContactErrorSeconds);

public sealed record DetectionScoreReport(
    int TotalTruthServes,
    int TruePositives,
    int FalsePositives,
    int FalseNegatives,
    double Recall,
    double Precision,
    double? MedianContactErrorSeconds,
    int WindowsCoveringHitAndBounce,
    double WindowCoverageRate,
    IReadOnlyDictionary<string, int> FalsePositivesByShotType,
    int MatchServesComparedForEnd,
    int ServerEndMatches,
    double ServerEndAgreementRate,
    int MatchServesComparedForNumber,
    int ServeNumberMatches,
    double ServeNumberAgreementRate,
    FarEndDetectionMetrics FarEnd,
    IReadOnlyList<MatchedServePair> Matches,
    IReadOnlyList<string> TargetFailures)
{
    public bool MeetsTargets => TargetFailures.Count == 0;
}

public sealed record GroupMeasurementMetrics(
    string RecordingGroup,
    int TotalServes,
    int ProcessedServes,
    int FailedServes,
    double MeanTrackingCoverage,
    int ComparableSpeedCount,
    int SpeedWithinToleranceCount,
    int ComparableInFaultCount,
    int InFaultAgreementCount,
    int ComparableBounceCount,
    double? MedianBounceErrorMeters);

public sealed record MeasurementScoreReport(
    string ReferenceName,
    int TotalExpectedServes,
    int ProcessedCount,
    int DoubtfulSpeedExcludedCount,
    int ComparableSpeedCount,
    int SpeedWithinToleranceCount,
    double SpeedAgreementRate,
    int ComparableInFaultCount,
    int InFaultAgreementCount,
    double InFaultAgreementRate,
    int ComparableBounceCount,
    double? MedianBounceErrorMeters,
    double? MedianContactErrorSeconds,
    IReadOnlyDictionary<string, GroupMeasurementMetrics> ByRecordingGroup,
    IReadOnlyList<string> TargetFailures)
{
    public bool MeetsTargets => TargetFailures.Count == 0;
}

public static class ValidationScorer
{
    /// <summary>
    /// Scores full-video serve detections against validation/serve_shot_times.csv.
    /// </summary>
    public static DetectionScoreReport ScoreVideoDetections(
        IReadOnlyDictionary<string, IReadOnlyList<DetectedServe>> detectionsByVideoFileName,
        IReadOnlyList<ShotTimeRow> allShotRows,
        double toleranceSeconds = ValidationTargets.ContactMatchToleranceSeconds)
    {
        var matches = new List<MatchedServePair>();
        var fpByShot = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        var totalTruthServes = 0;
        var totalFalsePositives = 0;

        var videos = allShotRows.Select(r => r.VideoFileName).Distinct(StringComparer.Ordinal).OrderBy(v => v, StringComparer.Ordinal);
        foreach (var video in videos)
        {
            var videoRows = allShotRows.Where(r => r.VideoFileName == video).ToList();
            var truthServes = videoRows.Where(r => r.IsServe).ToList();
            var nonServes = videoRows.Where(r => !r.IsServe).ToList();
            totalTruthServes += truthServes.Count;

            var detected = detectionsByVideoFileName.TryGetValue(video, out var list) ? list : [];

            // Greedy 1-to-1 matching by smallest |contact delta| within tolerance.
            var candidates = new List<(int TruthIdx, int DetIdx, double Err)>();
            for (var ti = 0; ti < truthServes.Count; ti++)
            {
                for (var di = 0; di < detected.Count; di++)
                {
                    var err = Math.Abs(detected[di].ContactSeconds - truthServes[ti].ContactSeconds);
                    if (err <= toleranceSeconds)
                        candidates.Add((ti, di, err));
                }
            }

            candidates.Sort((a, b) => a.Err.CompareTo(b.Err));
            var usedTruth = new HashSet<int>();
            var usedDet = new HashSet<int>();

            foreach (var (ti, di, err) in candidates)
            {
                if (!usedTruth.Add(ti) || !usedDet.Add(di))
                    continue;

                var truth = truthServes[ti];
                var det = detected[di];
                var coversHitAndBounce =
                    det.StartSeconds <= truth.ContactSeconds &&
                    det.EndSeconds >= (truth.ServeWindowEndSeconds ?? truth.ContactSeconds + 1.3);

                matches.Add(new MatchedServePair(truth, det, err, coversHitAndBounce));
            }

            for (var di = 0; di < detected.Count; di++)
            {
                if (usedDet.Contains(di))
                    continue;

                totalFalsePositives++;
                var detContact = detected[di].ContactSeconds;
                var nearestNonServe = nonServes
                    .Select(r => (Row: r, Err: Math.Abs(detContact - r.ContactSeconds)))
                    .Where(x => x.Err <= toleranceSeconds)
                    .OrderBy(x => x.Err)
                    .FirstOrDefault();

                var label = nearestNonServe.Row?.Shot ?? "Other";
                fpByShot[label] = fpByShot.GetValueOrDefault(label) + 1;
            }
        }

        var tp = matches.Count;
        var fn = totalTruthServes - tp;
        var recall = totalTruthServes > 0 ? (double)tp / totalTruthServes : 0.0;
        var precision = (tp + totalFalsePositives) > 0 ? (double)tp / (tp + totalFalsePositives) : 0.0;
        var medianContactErr = Median(matches.Select(m => m.ContactErrorSeconds));
        var windowsCovering = matches.Count(m => m.CoversHitAndBounce);
        var windowRate = tp > 0 ? (double)windowsCovering / tp : 0.0;

        // Server end and 1st/2nd agreement on match serves (rows carrying first_or_second in serve_shot_times.csv).
        var matchServes = matches.Where(m => m.Truth.ServeNumber != ServeNumber.Unknown).ToList();
        var endMatches = matchServes.Count(m => m.Detected.ServerEnd == m.Truth.ServerEnd);
        var numMatches = matchServes.Count(m => m.Detected.ServeNumber == m.Truth.ServeNumber);

        var totalFarEnd = allShotRows.Count(r => r.IsServe && r.ServerEnd == CourtEnd.Far);
        var farMatches = matches.Where(m => m.Truth.ServerEnd == CourtEnd.Far).ToList();
        var farMetrics = new FarEndDetectionMetrics(
            TotalFarEndServes: totalFarEnd,
            MatchedFarEndServes: farMatches.Count,
            Recall: totalFarEnd > 0 ? (double)farMatches.Count / totalFarEnd : 0.0,
            MedianContactErrorSeconds: Median(farMatches.Select(m => m.ContactErrorSeconds)));

        var prelim = new DetectionScoreReport(
            TotalTruthServes: totalTruthServes,
            TruePositives: tp,
            FalsePositives: totalFalsePositives,
            FalseNegatives: fn,
            Recall: recall,
            Precision: precision,
            MedianContactErrorSeconds: medianContactErr,
            WindowsCoveringHitAndBounce: windowsCovering,
            WindowCoverageRate: windowRate,
            FalsePositivesByShotType: fpByShot,
            MatchServesComparedForEnd: matchServes.Count,
            ServerEndMatches: endMatches,
            ServerEndAgreementRate: matchServes.Count > 0 ? (double)endMatches / matchServes.Count : 0.0,
            MatchServesComparedForNumber: matchServes.Count,
            ServeNumberMatches: numMatches,
            ServeNumberAgreementRate: matchServes.Count > 0 ? (double)numMatches / matchServes.Count : 0.0,
            FarEnd: farMetrics,
            Matches: matches,
            TargetFailures: []);

        return prelim with { TargetFailures = ValidationTargets.CheckDetectionTargets(prelim) };
    }

    /// <summary>
    /// Scores per-serve measurements (keyed by NeutralId for clips, or ClipId for end-to-end) against serve_index.csv.
    /// </summary>
    public static MeasurementScoreReport ScoreServeMeasurements(
        IReadOnlyDictionary<string, ServeMeasurement> measurementsByKey,
        IReadOnlyList<ServeIndexRow> indexRows,
        bool keyIsClipId = false,
        bool useClipRelativeContact = true,
        string referenceName = "serve_index.csv")
    {
        var processed = 0;
        var doubtfulExcluded = 0;
        var speedComparable = 0;
        var speedWithin = 0;
        var inFaultComparable = 0;
        var inFaultAgreed = 0;
        var bounceErrors = new List<double>();
        var contactErrors = new List<double>();

        var byGroup = new Dictionary<string, GroupMeasurementMetrics>(StringComparer.Ordinal);
        foreach (var grp in indexRows.GroupBy(r => r.RecordingGroup).OrderBy(g => g.Key, StringComparer.Ordinal))
        {
            var gTotal = 0;
            var gProcessed = 0;
            var gFailed = 0;
            var gCoverageSum = 0.0;
            var gSpeedComp = 0;
            var gSpeedOk = 0;
            var gInComp = 0;
            var gInOk = 0;
            var gBounceErrs = new List<double>();

            foreach (var row in grp)
            {
                gTotal++;
                var key = keyIsClipId ? row.ClipId : row.NeutralId;
                if (!measurementsByKey.TryGetValue(key, out var m))
                {
                    gFailed++;
                    continue;
                }

                processed++;
                gProcessed++;
                gCoverageSum += m.TrackingCoverage;

                var hasAnyEstimate = m.SpeedKmh.HasValue || m.Result != ServeResult.Unknown || m.BounceFromNetM.HasValue;
                if (!hasAnyEstimate)
                    gFailed++;

                var expectedContact = useClipRelativeContact ? row.ClipRelativeContactSeconds : row.ContactSeconds;
                contactErrors.Add(Math.Abs(m.Serve.ContactSeconds - expectedContact));

                if (row.IsSpeedDoubtful)
                {
                    doubtfulExcluded++;
                }
                else if (row.SpeedKmh.HasValue && m.SpeedKmh.HasValue)
                {
                    speedComparable++;
                    gSpeedComp++;
                    if (Math.Abs(m.SpeedKmh.Value - row.SpeedKmh.Value) <= ValidationTargets.SpeedAgreementToleranceKmh)
                    {
                        speedWithin++;
                        gSpeedOk++;
                    }
                }

                if (row.Result != ServeResult.Unknown && m.Result != ServeResult.Unknown)
                {
                    inFaultComparable++;
                    gInComp++;
                    if (m.Result == row.Result)
                    {
                        inFaultAgreed++;
                        gInOk++;
                    }
                }

                if (row.HasBouncePosition && m.BounceFromNetM.HasValue && m.BounceFromCentreM.HasValue)
                {
                    var dx = m.BounceFromNetM.Value - row.BounceFromNetM!.Value;
                    var dy = m.BounceFromCentreM.Value - row.BounceFromCentreM!.Value;
                    var dist = Math.Sqrt(dx * dx + dy * dy);
                    bounceErrors.Add(dist);
                    gBounceErrs.Add(dist);
                }
            }

            byGroup[grp.Key] = new GroupMeasurementMetrics(
                RecordingGroup: grp.Key,
                TotalServes: gTotal,
                ProcessedServes: gProcessed,
                FailedServes: gFailed,
                MeanTrackingCoverage: gProcessed > 0 ? gCoverageSum / gProcessed : 0.0,
                ComparableSpeedCount: gSpeedComp,
                SpeedWithinToleranceCount: gSpeedOk,
                ComparableInFaultCount: gInComp,
                InFaultAgreementCount: gInOk,
                ComparableBounceCount: gBounceErrs.Count,
                MedianBounceErrorMeters: Median(gBounceErrs));
        }

        var prelim = new MeasurementScoreReport(
            ReferenceName: referenceName,
            TotalExpectedServes: indexRows.Count,
            ProcessedCount: processed,
            DoubtfulSpeedExcludedCount: doubtfulExcluded,
            ComparableSpeedCount: speedComparable,
            SpeedWithinToleranceCount: speedWithin,
            SpeedAgreementRate: speedComparable > 0 ? (double)speedWithin / speedComparable : 0.0,
            ComparableInFaultCount: inFaultComparable,
            InFaultAgreementCount: inFaultAgreed,
            InFaultAgreementRate: inFaultComparable > 0 ? (double)inFaultAgreed / inFaultComparable : 0.0,
            ComparableBounceCount: bounceErrors.Count,
            MedianBounceErrorMeters: Median(bounceErrors),
            MedianContactErrorSeconds: Median(contactErrors),
            ByRecordingGroup: byGroup,
            TargetFailures: []);

        return prelim with { TargetFailures = ValidationTargets.CheckMeasurementTargets(prelim) };
    }

    public static string FormatReport(DetectionScoreReport detection, MeasurementScoreReport clips)
    {
        var sb = new StringBuilder();
        sb.AppendLine("=== Full-Video Detection (ref: validation/serve_shot_times.csv) ===");
        sb.AppendLine($"TP={detection.TruePositives} FP={detection.FalsePositives} FN={detection.FalseNegatives} | Recall={detection.Recall:P1} Precision={detection.Precision:P1} | Median contact err={(detection.MedianContactErrorSeconds?.ToString("F3") ?? "N/A")} s");
        sb.AppendLine($"Windows covering hit+bounce: {detection.WindowsCoveringHitAndBounce}/{detection.TruePositives} ({detection.WindowCoverageRate:P1})");
        sb.AppendLine($"Far-end serves: {detection.FarEnd.MatchedFarEndServes}/{detection.FarEnd.TotalFarEndServes} ({detection.FarEnd.Recall:P1})");
        sb.AppendLine($"Match agreement (n={detection.MatchServesComparedForEnd}): end={detection.ServerEndAgreementRate:P1}, 1st/2nd={detection.ServeNumberAgreementRate:P1}");
        sb.AppendLine($"Targets met: {detection.MeetsTargets}");
        foreach (var f in detection.TargetFailures)
            sb.AppendLine($"  FAIL: {f}");

        sb.AppendLine();
        sb.AppendLine($"=== Serve Clips Measurement (ref: {clips.ReferenceName}) ===");
        sb.AppendLine($"Processed={clips.ProcessedCount}/{clips.TotalExpectedServes} (doubtful speeds excluded={clips.DoubtfulSpeedExcludedCount})");
        sb.AppendLine($"Speed (±8 km/h): {clips.SpeedWithinToleranceCount}/{clips.ComparableSpeedCount} ({clips.SpeedAgreementRate:P1})");
        sb.AppendLine($"In/Fault agreement: {clips.InFaultAgreementCount}/{clips.ComparableInFaultCount} ({clips.InFaultAgreementRate:P1})");
        sb.AppendLine($"Bounce median err: {(clips.MedianBounceErrorMeters?.ToString("F3") ?? "N/A")} m (n={clips.ComparableBounceCount})");
        foreach (var g in clips.ByRecordingGroup.Values)
            sb.AppendLine($"  Group {g.RecordingGroup}: processed={g.ProcessedServes}/{g.TotalServes}, failed={g.FailedServes}, coverage={g.MeanTrackingCoverage:P0}");
        sb.AppendLine($"Targets met: {clips.MeetsTargets}");
        foreach (var f in clips.TargetFailures)
            sb.AppendLine($"  FAIL: {f}");

        return sb.ToString();
    }

    private static double? Median(IEnumerable<double> values)
    {
        var sorted = values.OrderBy(v => v).ToList();
        if (sorted.Count == 0)
            return null;
        var mid = sorted.Count / 2;
        return sorted.Count % 2 == 1
            ? sorted[mid]
            : 0.5 * (sorted[mid - 1] + sorted[mid]);
    }
}
