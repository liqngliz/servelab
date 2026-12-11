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

public sealed record SetSpeedCheck(
    string SetId,
    string RecordingGroup,
    string ServeType,
    IReadOnlyList<string> ClipIds,
    int TotalInCohort,
    int EligibleCount,
    int MeasuredCount,
    double? MedianMeasuredKmh,
    double? MedianReferenceKmh,
    double? DiffKmh,
    double? DiffPct,
    int LandingPairs = 0,
    double? LandingDepthDiffM = null,
    double? LandingLateralDiffM = null,
    double? LandingOffsetM = null);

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
    double? MedianBounceErrorMeters,
    int SpeedEligibleCount = 0,
    int SpeedWithin15PctCount = 0,
    int SpeedOver30PctCount = 0,
    double? AdjustedMedianBounceErrorMeters = null);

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
    IReadOnlyList<string> TargetFailures,
    int SpeedEligibleCount = 0,
    int SpeedMissingCount = 0,
    int SpeedWithin15PctCount = 0,
    double SpeedWithin15PctRate = 0.0,
    int SpeedOver30PctCount = 0,
    double? AdjustedMedianBounceErrorMeters = null,
    IReadOnlyList<SetSpeedCheck>? SetChecks = null,
    IReadOnlyList<string>? ReleaseTargetFailures = null)
{
    public bool MeetsTargets => TargetFailures.Count == 0;
    public bool MeetsReleaseTargets => (ReleaseTargetFailures ?? TargetFailures).Count == 0;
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
        string referenceName = "serve_index.csv",
        Func<ServeMeasurement, double?>? selectSpeed = null)
    {
        selectSpeed ??= static measurement => measurement.SpeedKmh;
        var processed = 0;
        var doubtfulExcluded = 0;
        var speedEligible = 0;
        var speedMissing = 0;
        var speedComparable = 0;
        var speedWithin = 0;
        var speedWithin15Pct = 0;
        var speedOver30Pct = 0;
        var inFaultComparable = 0;
        var inFaultAgreed = 0;
        var bounceErrors = new List<double>();
        var adjustedBounceErrors = new List<double>();
        var contactErrors = new List<double>();
        var measuredSpeedByClipId = new Dictionary<string, double>(StringComparer.OrdinalIgnoreCase);
        var measuredLandingByClipId = new Dictionary<string, (double Depth, double Lateral)>(StringComparer.OrdinalIgnoreCase);

        var byGroup = new Dictionary<string, GroupMeasurementMetrics>(StringComparer.Ordinal);
        foreach (var grp in indexRows.GroupBy(r => r.RecordingGroup).OrderBy(g => g.Key, StringComparer.Ordinal))
        {
            var gTotal = 0;
            var gProcessed = 0;
            var gFailed = 0;
            var gCoverageSum = 0.0;
            var gSpeedEligible = 0;
            var gSpeedComp = 0;
            var gSpeedOk = 0;
            var gSpeed15 = 0;
            var gSpeedOver30 = 0;
            var gInComp = 0;
            var gInOk = 0;
            var gBounceErrs = new List<double>();
            var gAdjBounceErrs = new List<double>();

            foreach (var row in grp)
            {
                gTotal++;
                var key = keyIsClipId ? row.ClipId : row.NeutralId;
                if (!measurementsByKey.TryGetValue(key, out var m))
                {
                    gFailed++;
                    if (row.IsSpeedDoubtful)
                    {
                        doubtfulExcluded++;
                    }
                    else if (row.SpeedKmh.HasValue)
                    {
                        speedEligible++;
                        gSpeedEligible++;
                        speedMissing++;
                    }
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
                else if (row.SpeedKmh is { } referenceSpeed)
                {
                    speedEligible++;
                    gSpeedEligible++;
                    if (selectSpeed(m) is { } measuredSpeed)
                    {
                        measuredSpeedByClipId[row.ClipId] = measuredSpeed;
                        speedComparable++;
                        gSpeedComp++;
                        var absErr = Math.Abs(measuredSpeed - referenceSpeed);
                        if (absErr <= ValidationTargets.SpeedAgreementToleranceKmh)
                        {
                            speedWithin++;
                            gSpeedOk++;
                        }

                        var relErr = referenceSpeed > 0 ? absErr / referenceSpeed : double.PositiveInfinity;
                        if (relErr <= ValidationTargets.SpeedReleaseToleranceFraction)
                        {
                            speedWithin15Pct++;
                            gSpeed15++;
                        }
                        if (relErr > ValidationTargets.MaxSingleServeSpeedErrorFraction)
                        {
                            speedOver30Pct++;
                            gSpeedOver30++;
                        }
                    }
                    else
                    {
                        speedMissing++;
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
                    var adjDx = m.BounceFromNetM.Value - CorrectedReferenceDepth(row);
                    measuredLandingByClipId[row.ClipId] = (m.BounceFromNetM.Value, m.BounceFromCentreM.Value);
                    var adjDist = Math.Sqrt(adjDx * adjDx + dy * dy);
                    bounceErrors.Add(dist);
                    adjustedBounceErrors.Add(adjDist);
                    gBounceErrs.Add(dist);
                    gAdjBounceErrs.Add(adjDist);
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
                MedianBounceErrorMeters: Median(gBounceErrs),
                SpeedEligibleCount: gSpeedEligible,
                SpeedWithin15PctCount: gSpeed15,
                SpeedOver30PctCount: gSpeedOver30,
                AdjustedMedianBounceErrorMeters: Median(gAdjBounceErrs));
        }

        var setChecks = ComputeSetChecks(indexRows, measuredSpeedByClipId, measuredLandingByClipId);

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
            TargetFailures: [],
            SpeedEligibleCount: speedEligible,
            SpeedMissingCount: speedMissing,
            SpeedWithin15PctCount: speedWithin15Pct,
            SpeedWithin15PctRate: speedEligible > 0 ? (double)speedWithin15Pct / speedEligible : 0.0,
            SpeedOver30PctCount: speedOver30Pct,
            AdjustedMedianBounceErrorMeters: Median(adjustedBounceErrors),
            SetChecks: setChecks,
            ReleaseTargetFailures: []);

        return prelim with
        {
            TargetFailures = ValidationTargets.CheckMeasurementTargets(prelim),
            ReleaseTargetFailures = ValidationTargets.CheckReleaseMeasurementTargets(prelim)
        };
    }

    // One-way practice depth correction (label audit F027): reference depth minus 0.45 m, practice net faults at 0.00 m.
    public static double CorrectedReferenceDepth(ServeIndexRow row)
    {
        var depth = row.BounceFromNetM!.Value;
        if (!string.Equals(row.RecordingGroup, "practice", StringComparison.OrdinalIgnoreCase))
            return depth;

        var netFault = row.Result == ServeResult.Fault && string.Equals(row.Detail, "net", StringComparison.OrdinalIgnoreCase);
        return netFault ? 0.0 : depth - ValidationTargets.PracticeLabelDepthBiasMeters;
    }

    private static readonly (string SetId, string Group, string ServeType, string[] ClipIds)[] ApprovedSetDefinitions =
    [
        ("S01", "practice", "Slice", ["sv050", "sv051", "sv052", "sv053", "sv054"]),
        ("S02", "practice", "Flat", ["sv076", "sv077", "sv078", "sv079", "sv080"]),
        ("R08", "rec-match", "Flat", ["sv007", "sv008", "sv009", "sv010", "sv011"]),
        ("R12", "rec-match", "Flat", ["sv017", "sv018", "sv019", "sv020", "sv021", "sv022"]),
    ];

    private static IReadOnlyList<SetSpeedCheck> ComputeSetChecks(
        IReadOnlyList<ServeIndexRow> indexRows,
        IReadOnlyDictionary<string, double> measuredSpeedByClipId,
        IReadOnlyDictionary<string, (double Depth, double Lateral)> measuredLandingByClipId)
    {
        var byClip = indexRows.ToDictionary(r => r.ClipId, StringComparer.OrdinalIgnoreCase);
        var checks = new List<SetSpeedCheck>(ApprovedSetDefinitions.Length);
        foreach (var (setId, group, serveType, clipIds) in ApprovedSetDefinitions)
        {
            var inCohort = clipIds.Where(byClip.ContainsKey).Select(id => byClip[id]).ToList();
            var eligible = inCohort.Where(r => !r.IsSpeedDoubtful && r.SpeedKmh.HasValue).ToList();
            var measured = eligible.Where(r => measuredSpeedByClipId.ContainsKey(r.ClipId)).ToList();

            var medRef = Median(eligible.Select(r => r.SpeedKmh!.Value));
            var medMeas = Median(measured.Select(r => measuredSpeedByClipId[r.ClipId]));
            double? diffKmh = medMeas.HasValue && medRef.HasValue ? medMeas.Value - medRef.Value : null;
            double? diffPct = diffKmh.HasValue && medRef is > 0 ? diffKmh.Value / medRef.Value * 100.0 : null;

            // Set median landing point (Serve Lab target seed) vs reference set median, on the same serves.
            // Reference depth uses the one-way practice correction. Report only, no target.
            var landing = inCohort.Where(r => r.HasBouncePosition && measuredLandingByClipId.ContainsKey(r.ClipId)).ToList();
            var depthDiff = Median(landing.Select(r => measuredLandingByClipId[r.ClipId].Depth)) - Median(landing.Select(CorrectedReferenceDepth));
            var lateralDiff = Median(landing.Select(r => measuredLandingByClipId[r.ClipId].Lateral)) - Median(landing.Select(r => r.BounceFromCentreM!.Value));
            double? landingOffset = depthDiff.HasValue && lateralDiff.HasValue ? Math.Sqrt(depthDiff.Value * depthDiff.Value + lateralDiff.Value * lateralDiff.Value) : null;

            checks.Add(new SetSpeedCheck(
                SetId: setId,
                RecordingGroup: group,
                ServeType: serveType,
                ClipIds: clipIds,
                TotalInCohort: inCohort.Count,
                EligibleCount: eligible.Count,
                MeasuredCount: measured.Count,
                MedianMeasuredKmh: medMeas,
                MedianReferenceKmh: medRef,
                DiffKmh: diffKmh,
                DiffPct: diffPct,
                LandingPairs: landing.Count,
                LandingDepthDiffM: depthDiff,
                LandingLateralDiffM: lateralDiff,
                LandingOffsetM: landingOffset));
        }

        return checks;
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
