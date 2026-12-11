using ServeLab.Pipeline;
using Xunit.Abstractions;

namespace ServeLab.Validation;

public sealed class ValidationHarnessTests(ITestOutputHelper output)
{
    private static readonly string[] ForbiddenLabelTokens =
    [
        "flat", "kick", "slice", "fault", "mph", "rec-match", "d1-match", "practice"
    ];

    [Fact]
    public void DetectionScorer_PerfectPredictions_MeetsAllTargets()
    {
        var paths = ValidationPaths.Discover();
        var shots = ValidationDataset.LoadShotTimes(paths.ShotTimesCsvPath);

        var detections = shots
            .Where(r => r.IsServe)
            .GroupBy(r => r.VideoFileName)
            .ToDictionary(
                g => g.Key,
                g => (IReadOnlyList<DetectedServe>)g.Select(r => new DetectedServe(
                    StartSeconds: r.ServeWindowStartSeconds ?? r.ContactSeconds - 1.5,
                    ContactSeconds: r.ContactSeconds + 0.04,
                    EndSeconds: r.ServeWindowEndSeconds ?? r.ContactSeconds + 1.3,
                    ServerEnd: r.ServerEnd,
                    ServeNumber: r.ServeNumber,
                    Confidence: 0.99)).ToList());

        var report = ValidationScorer.ScoreVideoDetections(detections, shots);

        Assert.True(report.MeetsTargets, string.Join("; ", report.TargetFailures));
        Assert.Equal(89, report.TotalTruthServes);
        Assert.Equal(89, report.TruePositives);
        Assert.Equal(0, report.FalsePositives);
        Assert.Equal(0, report.FalseNegatives);
        Assert.Equal(1.0, report.Recall);
        Assert.Equal(1.0, report.Precision);
        Assert.NotNull(report.MedianContactErrorSeconds);
        Assert.InRange(report.MedianContactErrorSeconds!.Value, 0.039, 0.041);
        Assert.Equal(1.0, report.WindowCoverageRate);
        Assert.Equal(16, report.FarEnd.TotalFarEndServes);
        Assert.Equal(1.0, report.FarEnd.Recall);
        Assert.Equal(34, report.MatchServesComparedForNumber);
        Assert.Equal(1.0, report.ServerEndAgreementRate);
        Assert.Equal(1.0, report.ServeNumberAgreementRate);
    }

    [Fact]
    public void DetectionScorer_ShiftedContactsAndNonServeFalsePositives_FailsTargetsAndCategorizesShotTypes()
    {
        var paths = ValidationPaths.Discover();
        var shots = ValidationDataset.LoadShotTimes(paths.ShotTimesCsvPath);
        var video = shots[0].VideoFileName;
        var videoRows = shots.Where(r => r.VideoFileName == video).ToList();
        var firstServe = videoRows.First(r => r.IsServe);
        var firstForehand = videoRows.First(r => r.Shot == "Forehand");
        var firstBackhand = videoRows.First(r => r.Shot == "Backhand");

        var detections = new Dictionary<string, IReadOnlyList<DetectedServe>>
        {
            [video] =
            [
                // Outside +-0.30 s match tolerance -> FN for truth serve + FP ("Other")
                new DetectedServe(0, firstServe.ContactSeconds + 0.45, firstServe.ContactSeconds + 2.0, CourtEnd.Near, ServeNumber.First, 0.8),
                // Matches non-serve shots -> categorized FP by shot type
                new DetectedServe(firstForehand.ContactSeconds - 1, firstForehand.ContactSeconds, firstForehand.ContactSeconds + 1, CourtEnd.Near, ServeNumber.Unknown, 0.7),
                new DetectedServe(firstBackhand.ContactSeconds - 1, firstBackhand.ContactSeconds, firstBackhand.ContactSeconds + 1, CourtEnd.Near, ServeNumber.Unknown, 0.7)
            ]
        };

        var report = ValidationScorer.ScoreVideoDetections(detections, videoRows);

        Assert.False(report.MeetsTargets);
        Assert.Equal(0, report.TruePositives);
        Assert.Equal(3, report.FalsePositives);
        Assert.Equal(1, report.FalsePositivesByShotType["Forehand"]);
        Assert.Equal(1, report.FalsePositivesByShotType["Backhand"]);
        Assert.Equal(1, report.FalsePositivesByShotType["Other"]);
        Assert.Equal(3, report.TargetFailures.Count);
    }

    [Fact]
    public void MeasurementScorer_PerfectPredictions_ExcludesDoubtfulSpeedsAndMeetsAllTargets()
    {
        var paths = ValidationPaths.Discover();
        var index = ValidationDataset.LoadServeIndex(paths.ServeIndexCsvPath);

        var predictions = index.ToDictionary(
            row => row.NeutralId,
            row => new ServeMeasurement(
                Serve: new DetectedServe(0, row.ClipRelativeContactSeconds + 0.02, row.ClipEndSeconds - row.ClipStartSeconds, row.ServerEnd, row.ServeNumber, 0.95),
                SpeedKmh: row.SpeedKmh.HasValue ? row.SpeedKmh.Value + 2.5 : null,
                LaunchAngleDeg: -2.0,
                SpinRpm: 1200,
                ContactHeightM: 2.4,
                BounceFromNetM: row.BounceFromNetM.HasValue ? row.BounceFromNetM.Value + 0.12 : null,
                BounceFromCentreM: row.BounceFromCentreM.HasValue ? row.BounceFromCentreM.Value - 0.16 : null,
                Result: row.Result,
                TrackingCoverage: 0.92,
                CalibrationResidualPx: 1.4));

        var report = ValidationScorer.ScoreServeMeasurements(predictions, index);

        Assert.True(report.MeetsTargets, string.Join("; ", report.TargetFailures));
        Assert.Equal(89, report.ProcessedCount);
        Assert.Equal(2, report.DoubtfulSpeedExcludedCount);
        Assert.Equal(87, report.ComparableSpeedCount);
        Assert.Equal(1.0, report.SpeedAgreementRate);
        Assert.Equal(89, report.ComparableInFaultCount);
        Assert.Equal(1.0, report.InFaultAgreementRate);
        Assert.Equal(87, report.ComparableBounceCount);
        Assert.NotNull(report.MedianBounceErrorMeters);
        Assert.InRange(report.MedianBounceErrorMeters!.Value, 0.19, 0.21); // hypot(0.12, 0.16) = 0.20 m
        Assert.Equal(3, report.ByRecordingGroup.Count);
    }

    [Fact]
    public void MeasurementScorer_DegradedEstimates_FailsAllThreeMeasurementTargets()
    {
        var paths = ValidationPaths.Discover();
        var index = ValidationDataset.LoadServeIndex(paths.ServeIndexCsvPath);

        var predictions = index.ToDictionary(
            row => row.NeutralId,
            row => new ServeMeasurement(
                Serve: new DetectedServe(0, row.ClipRelativeContactSeconds, 2.5, CourtEnd.Unknown, ServeNumber.Unknown, 0.5),
                SpeedKmh: row.SpeedKmh.HasValue ? row.SpeedKmh.Value + 12.0 : null,
                LaunchAngleDeg: 0,
                SpinRpm: 0,
                ContactHeightM: 2.3,
                BounceFromNetM: row.BounceFromNetM.HasValue ? row.BounceFromNetM.Value + 0.9 : null,
                BounceFromCentreM: row.BounceFromCentreM,
                Result: row.Result == ServeResult.In ? ServeResult.Fault : ServeResult.In,
                TrackingCoverage: 0.4,
                CalibrationResidualPx: 6.0));

        var report = ValidationScorer.ScoreServeMeasurements(predictions, index);

        Assert.False(report.MeetsTargets);
        Assert.Equal(0.0, report.SpeedAgreementRate);
        Assert.Equal(0.0, report.InFaultAgreementRate);
        Assert.True(report.MedianBounceErrorMeters > ValidationTargets.MaxMedianBounceErrorMeters);
        Assert.Equal(3, report.TargetFailures.Count);
    }

    [Fact]
    public void DatasetIntegrity_AndBlindStaging_MatchesSpecCountsAndLeaksNoLabels()
    {
        var paths = ValidationPaths.Discover();
        var index = ValidationDataset.LoadServeIndex(paths.ServeIndexCsvPath);
        var shots = ValidationDataset.LoadShotTimes(paths.ShotTimesCsvPath);

        // Spec counts from HANDOFF.md section 5
        Assert.Equal(89, index.Count);
        Assert.Equal(2, index.Count(r => r.IsSpeedDoubtful));
        Assert.Equal(87, index.Count(r => r.HasBouncePosition));
        Assert.Equal(25, index.Count(r => r.RecordingGroup == "rec-match"));
        Assert.Equal(55, index.Count(r => r.RecordingGroup == "practice"));
        Assert.Equal(9, index.Count(r => r.RecordingGroup == "d1-match"));

        var serveRows = shots.Where(r => r.IsServe).ToList();
        Assert.Equal(89, serveRows.Count);
        Assert.Equal(154, shots.Count(r => !r.IsServe));
        Assert.Equal(81, shots.Count(r => r.Shot == "Backhand"));
        Assert.Equal(69, shots.Count(r => r.Shot == "Forehand"));
        Assert.Equal(3, shots.Count(r => r.Shot == "Overhead"));
        Assert.Equal(1, shots.Count(r => r.Shot == "Lob"));
        Assert.Equal(16, serveRows.Count(r => r.ServerEnd == CourtEnd.Far));
        Assert.Equal(34, serveRows.Count(r => r.ServeNumber != ServeNumber.Unknown));

        // Verify clip_id join (svNNN = data row NNN of serve_index.csv)
        var indexByClipId = index.ToDictionary(r => r.ClipId);
        foreach (var s in serveRows)
        {
            Assert.NotNull(s.ClipId);
            Assert.True(indexByClipId.TryGetValue(s.ClipId!, out var idxRow));
            Assert.InRange(Math.Abs(s.ContactSeconds - idxRow!.ContactSeconds), 0, 1e-6);
        }

        // Verify exact 1:1 clip files on disk
        var diskClips = Directory.GetFiles(paths.ClipsBlurredDir)
            .Select(Path.GetFileName)
            .Where(n => n is not null && !n.StartsWith('.'))
            .ToHashSet(StringComparer.Ordinal);
        Assert.Equal(89, diskClips.Count);
        Assert.All(index, row => Assert.Contains(row.ClipFileName, diskClips));

        // Blind neutral-ID staging outside Git
        var manifest = ValidationDataset.StageBlindMedia(paths, index, shots);
        Assert.Equal(89, manifest.Clips.Count);
        Assert.Equal(3, manifest.FullVideos.Count);
        Assert.False(manifest.Clips[0].NeutralPath.StartsWith(paths.RepoRoot, StringComparison.Ordinal));

        foreach (var item in manifest.Clips.Concat(manifest.FullVideos))
        {
            Assert.True(File.Exists(item.NeutralPath));
            var fileName = Path.GetFileName(item.NeutralPath).ToLowerInvariant();
            foreach (var token in ForbiddenLabelTokens)
                Assert.DoesNotContain(token, fileName);
        }
    }

    [Fact]
    public async Task FfprobeVideoSource_FullVideosAndSampleClips_DecodeWithStrictlyIncreasingTimestamps()
    {
        var paths = ValidationPaths.Discover();
        var index = ValidationDataset.LoadServeIndex(paths.ServeIndexCsvPath);
        var shots = ValidationDataset.LoadShotTimes(paths.ShotTimesCsvPath);
        var manifest = ValidationDataset.StageBlindMedia(paths, index, shots);

        // Probe all 3 full videos
        foreach (var video in manifest.FullVideos)
        {
            await using var source = new FfprobeVideoSource(video.NeutralId, video.NeutralPath);
            var meta = await source.ProbeAsync();
            Assert.Equal(1280, meta.Width);
            Assert.Equal(720, meta.Height);
            Assert.Equal("h264", meta.VideoCodec);
            Assert.True(meta.DurationSeconds > 100);
            Assert.True(meta.NominalFps >= 29);
        }

        // Verify full frame decoding + monotonic timestamps across one clip from each recording group
        var sampleIds = index
            .GroupBy(r => r.RecordingGroup)
            .Select(g => g.First().NeutralId)
            .ToHashSet(StringComparer.Ordinal);

        foreach (var clip in manifest.Clips.Where(c => sampleIds.Contains(c.NeutralId)))
        {
            await using var source = new FfprobeVideoSource(clip.NeutralId, clip.NeutralPath);
            var meta = await source.ProbeAsync();
            var ts = await source.VerifyFrameTimestampsAsync();

            Assert.Equal(1280, meta.Width);
            Assert.Equal(720, meta.Height);
            Assert.True(ts.FrameCount > 30);
            Assert.True(ts.StrictlyIncreasing, $"Non-increasing timestamps in {clip.NeutralId}");
        }
    }

    [Fact]
    public async Task ProductionFormatConverter_AllSevenPresets_ProduceExpectedFormatsAndHitCache()
    {
        var paths = ValidationPaths.Discover();
        var index = ValidationDataset.LoadServeIndex(paths.ServeIndexCsvPath);
        var shots = ValidationDataset.LoadShotTimes(paths.ShotTimesCsvPath);
        var manifest = ValidationDataset.StageBlindMedia(paths, index, shots);
        var converter = new ProductionFormatConverter(paths.ConvertedRoot);

        // Pick a 30 fps clip (rec-match) so h264-1080p30 is also a true 1080p30 clip for Task 2.
        var recMatchRow = index.First(r => r.RecordingGroup == "rec-match");
        var sourceItem = manifest.Clips.First(c => c.NeutralId == recMatchRow.NeutralId);
        await using var origSource = new FfprobeVideoSource(sourceItem.NeutralId, sourceItem.NeutralPath);
        var origTs = await origSource.VerifyFrameTimestampsAsync();
        var origSize = new FileInfo(sourceItem.SourcePath).Length;

        foreach (var preset in Enum.GetValues<ProductionPreset>())
        {
            var (convertedPath, _) = await converter.ConvertAsync(sourceItem, preset);
            Assert.True(File.Exists(convertedPath));
            Assert.False(convertedPath.StartsWith(paths.RepoRoot, StringComparison.Ordinal));

            // Second call must hit cache without re-encoding
            var (cachedPath, cacheHit) = await converter.ConvertAsync(sourceItem, preset);
            Assert.True(cacheHit, $"Preset {preset} did not hit cache on second call");
            Assert.Equal(convertedPath, cachedPath);

            await using var probe = new FfprobeVideoSource(sourceItem.NeutralId, convertedPath);
            var meta = await probe.ProbeAsync();
            var ts = await probe.VerifyFrameTimestampsAsync();
            Assert.True(ts.FrameCount > 20);
            Assert.True(ts.StrictlyIncreasing, $"Non-increasing timestamps in preset {preset}");

            switch (preset)
            {
                case ProductionPreset.H2641080p30:
                    Assert.Equal(1920, meta.Width);
                    Assert.Equal(1080, meta.Height);
                    Assert.Equal("h264", meta.VideoCodec);
                    Assert.Equal(48000, meta.AudioSampleRateHz);
                    break;
                case ProductionPreset.H2644k30:
                    Assert.Equal(3840, meta.Width);
                    Assert.Equal(2160, meta.Height);
                    Assert.Equal("h264", meta.VideoCodec);
                    break;
                case ProductionPreset.Hevc1080pMov:
                    Assert.Equal(1920, meta.Width);
                    Assert.Equal(1080, meta.Height);
                    Assert.Equal("hevc", meta.VideoCodec);
                    Assert.EndsWith(".mov", convertedPath, StringComparison.Ordinal);
                    break;
                case ProductionPreset.Rotated:
                    Assert.Equal(720, meta.Width);
                    Assert.Equal(1280, meta.Height);
                    Assert.Equal(90, Math.Abs(meta.RotationDegrees));
                    break;
                case ProductionPreset.Vfr:
                    Assert.True(ts.FrameCount < origTs.FrameCount);
                    Assert.True(ts.HasVariableFrameIntervals);
                    break;
                case ProductionPreset.LowBitrate:
                    Assert.True(new FileInfo(convertedPath).Length < origSize);
                    break;
                case ProductionPreset.Audio48kMono:
                    Assert.Equal(48000, meta.AudioSampleRateHz);
                    Assert.Equal(1, meta.AudioChannels);
                    break;
            }
        }
    }

    [Fact]
    public async Task StubPipeline_BlindBaselineRun_ProducesExpectedRedTddReport()
    {
        var paths = ValidationPaths.Discover();
        var index = ValidationDataset.LoadServeIndex(paths.ServeIndexCsvPath);
        var shots = ValidationDataset.LoadShotTimes(paths.ShotTimesCsvPath);
        var manifest = ValidationDataset.StageBlindMedia(paths, index, shots);

        IServeAnalysisPipeline pipeline = new StubServeAnalysisPipeline();

        // 1. Run blind full-video serve detection
        var detectionsByVideo = new Dictionary<string, IReadOnlyList<DetectedServe>>(StringComparer.Ordinal);
        foreach (var video in manifest.FullVideos)
        {
            await using var source = new FfprobeVideoSource(video.NeutralId, video.NeutralPath);
            var detected = await pipeline.DetectServesAsync(source, audio: null);
            var origVideoName = Path.GetFileName(video.SourcePath);
            detectionsByVideo[origVideoName] = detected;
        }

        // 2. Run blind per-serve clip analysis across all 89 clips
        var clipMeasurements = new System.Collections.Concurrent.ConcurrentDictionary<string, ServeMeasurement>(StringComparer.Ordinal);
        await Parallel.ForEachAsync(
            manifest.Clips,
            new ParallelOptions { MaxDegreeOfParallelism = 8 },
            async (clip, ct) =>
            {
                await using var source = new FfprobeVideoSource(clip.NeutralId, clip.NeutralPath);
                var result = await pipeline.AnalyzeServeClipAsync(source, audio: null, ct);
                clipMeasurements[clip.NeutralId] = result;
            });

        var detectionReport = ValidationScorer.ScoreVideoDetections(detectionsByVideo, shots);
        var clipReport = ValidationScorer.ScoreServeMeasurements(clipMeasurements, index);
        var reportText = ValidationScorer.FormatReport(detectionReport, clipReport);
        output.WriteLine(reportText);

        // TDD red baseline assertions: every file processed blindly, zero targets met by stub
        Assert.Equal(89, detectionReport.TotalTruthServes);
        Assert.Equal(0, detectionReport.TruePositives);
        Assert.False(detectionReport.MeetsTargets);
        Assert.NotEmpty(detectionReport.TargetFailures);

        Assert.Equal(89, clipReport.ProcessedCount);
        Assert.Equal(0, clipReport.ComparableSpeedCount);
        Assert.Equal(0, clipReport.ComparableInFaultCount);
        Assert.Equal(0, clipReport.ComparableBounceCount);
        Assert.False(clipReport.MeetsTargets);
        Assert.Equal(3, clipReport.TargetFailures.Count);
    }

    [Fact]
    public void AuditCorrections_AndReleaseScorer_AppliesAuditFixesAndSetChecks()
    {
        var paths = ValidationPaths.Discover();
        Assert.True(File.Exists(paths.CorrectionsCsvPath), $"Missing corrections.csv at {paths.CorrectionsCsvPath}");

        var rawIndex = ValidationDataset.LoadServeIndex(paths.ServeIndexCsvPath);
        var correctedIndex = ValidationDataset.LoadServeIndexWithCorrections(paths.ServeIndexCsvPath, paths.CorrectionsCsvPath);
        var correctedShots = ValidationDataset.LoadShotTimesWithCorrections(paths.ShotTimesCsvPath, paths.CorrectionsCsvPath);

        Assert.Equal(89, correctedIndex.Count);
        Assert.Equal(CourtEnd.Far, correctedIndex.Single(r => r.ClipId == "sv020").ServerEnd);
        Assert.False(correctedIndex.Single(r => r.ClipId == "sv077").HasBouncePosition);
        Assert.True(correctedIndex.Single(r => r.ClipId == "sv008").IsSpeedDoubtful);
        // All 89 contact times moved later than raw index (Check D 89/89 negative offset).
        Assert.All(rawIndex.Zip(correctedIndex), pair => Assert.True(pair.Second.ContactSeconds > pair.First.ContactSeconds));
        // Two missing full-video serves added to serve_shot_times overlay (89 + 2 = 91 serves).
        Assert.Equal(91, correctedShots.Count(r => r.IsServe));

        // Verify release targets: +-15%, >30% cap, missing=miss, one-way practice depth correction, and 4 set checks.
        var preds = correctedIndex.ToDictionary(
            row => row.NeutralId,
            row => new ServeMeasurement(
                Serve: new DetectedServe(0, row.ClipRelativeContactSeconds, 2.0, row.ServerEnd, row.ServeNumber, 0.9),
                SpeedKmh: row.SpeedKmh.HasValue ? row.SpeedKmh.Value * 1.10 : null, // +10% (passes +-15%, fails +-8 km/h!)
                LaunchAngleDeg: -1.0,
                SpinRpm: 1000,
                ContactHeightM: 2.4,
                BounceFromNetM: row.HasBouncePosition
                    ? ValidationScorer.CorrectedReferenceDepth(row) + 0.20 // 0.20 m from the corrected reference
                    : row.BounceFromNetM,
                BounceFromCentreM: row.BounceFromCentreM,
                Result: row.Result,
                TrackingCoverage: 0.9,
                CalibrationResidualPx: 1.5));

        var okReport = ValidationScorer.ScoreServeMeasurements(preds, correctedIndex);
        Assert.True(okReport.MeetsReleaseTargets, string.Join("; ", okReport.ReleaseTargetFailures ?? []));
        Assert.Equal(87, okReport.SpeedEligibleCount);
        Assert.Equal(0, okReport.SpeedMissingCount);
        Assert.Equal(0, okReport.SpeedOver30PctCount);
        Assert.True(okReport.AdjustedMedianBounceErrorMeters <= 0.30);
        // A practice prediction on the raw (0.45 m too deep) label is 0.45 m off after the one-way correction.
        var rawDepthPreds = preds.ToDictionary(p => p.Key, p =>
        {
            var row = correctedIndex.Single(r => r.NeutralId == p.Key);
            return p.Value with { BounceFromNetM = row.BounceFromNetM };
        });
        var practiceRaw = ValidationScorer.ScoreServeMeasurements(rawDepthPreds, correctedIndex).ByRecordingGroup["practice"];
        Assert.True(practiceRaw.AdjustedMedianBounceErrorMeters >= 0.40, $"practice one-way median {practiceRaw.AdjustedMedianBounceErrorMeters}");
        Assert.Equal(4, okReport.SetChecks!.Count);
        Assert.Contains(okReport.SetChecks, s => s.SetId == "S01" && s.MeasuredCount == 4); // sv051 doubtful
        Assert.Contains(okReport.SetChecks, s => s.SetId == "S02" && s.MeasuredCount == 5);
        Assert.Contains(okReport.SetChecks, s => s.SetId == "R08" && s.MeasuredCount == 4); // sv008 doubtful
        Assert.Contains(okReport.SetChecks, s => s.SetId == "R12" && s.MeasuredCount == 6);

        // Missing speed counts as miss, and >30% single serve fails release target.
        preds["serve-001"] = preds["serve-001"] with { SpeedKmh = null };
        preds["serve-002"] = preds["serve-002"] with { SpeedKmh = correctedIndex[1].SpeedKmh!.Value * 1.35 };
        var failReport = ValidationScorer.ScoreServeMeasurements(preds, correctedIndex);
        Assert.False(failReport.MeetsReleaseTargets);
        Assert.Equal(1, failReport.SpeedMissingCount);
        Assert.Equal(1, failReport.SpeedOver30PctCount);
    }
}
