using System.Collections.Concurrent;
using System.Diagnostics;
using ServeLab.Pipeline;
using Xunit.Abstractions;

namespace ServeLab.Validation;

[Collection(FullDatasetCollection.Name)]
public sealed class FullVideoDetectionTests(ITestOutputHelper output, FullDatasetFixture fixture)
{
    [Fact]
    public async Task ServeDetector_SampleClipsAcrossAllGroups_DetectsSingleServePerClip()
    {
        var paths = ValidationPaths.Discover();
        Assert.True(File.Exists(paths.WasbOnnxModelPath), $"Missing {paths.WasbOnnxModelPath}");
        Assert.True(File.Exists(paths.MoveNetOnnxModelPath), $"Missing {paths.MoveNetOnnxModelPath}");

        var index = ValidationDataset.LoadServeIndex(paths.ServeIndexCsvPath);
        var shots = ValidationDataset.LoadShotTimes(paths.ShotTimesCsvPath);
        var manifest = ValidationDataset.StageBlindMedia(paths, index, shots);

        var sampleRows = new[]
        {
            index.First(r => r.RecordingGroup == "d1-match" && r.ServerEnd == CourtEnd.Near),
            index.First(r => r.RecordingGroup == "practice"),
            index.First(r => r.RecordingGroup == "rec-match" && r.ServerEnd == CourtEnd.Near),
            index.First(r => r.RecordingGroup == "rec-match" && r.ServerEnd == CourtEnd.Far),
        };

        using var pose = new OnnxMoveNetPoseDetector(paths.MoveNetOnnxModelPath, maxSide: 384);
        using var ball = new OnnxWasbBallDetector(paths.WasbOnnxModelPath);
        var detector = new ServeDetector(pose, ball);

        foreach (var row in sampleRows)
        {
            var clip = manifest.Clips.First(c => c.NeutralId == row.NeutralId);
            await using var video = new FfprobeVideoSource(clip.NeutralId, clip.NeutralPath);
            await using var audio = new FfmpegAudioSource(clip.NeutralPath);

            var detected = await detector.DetectServesAsync(video, audio);
            var err = detected.Count > 0
                ? Math.Abs(detected[0].ContactSeconds - row.ClipRelativeContactSeconds)
                : double.NaN;

            output.WriteLine(
                $"Clip {clip.NeutralId} ({row.RecordingGroup,-9}, truth={row.ServerEnd,-4}@{row.ClipRelativeContactSeconds:F2}s): " +
                $"detected={detected.Count} -> {(detected.Count > 0 ? $"{detected[0].ServerEnd}@{detected[0].ContactSeconds:F2}s (err={err:F3}s, c={detected[0].Confidence:F2})" : "NONE")}");

            var serve = Assert.Single(detected);
            Assert.Equal(row.ServerEnd, serve.ServerEnd);
            Assert.True(err <= ValidationTargets.ContactMatchToleranceSeconds,
                $"Contact error {err:F3}s > {ValidationTargets.ContactMatchToleranceSeconds:F2}s on {clip.NeutralId}");
        }
    }

    [Fact]
    [Trait("Category", "FullDataset")]
    public async Task ServeDetector_AllThreeFullVideos_BlindValidationAgainstShotTimesCsv()
    {
        var (paths, _, shotRows, manifest) = fixture.Inputs;
        var ballHash = DetectorOutputCache.HashFileAsync(paths.WasbOnnxModelPath);
        var poseHash = DetectorOutputCache.HashFileAsync(paths.MoveNetOnnxModelPath);
        await Task.WhenAll(ballHash, poseHash);

        var t0 = Stopwatch.GetTimestamp();
        var detectionsByVideo = new ConcurrentDictionary<string, IReadOnlyList<DetectedServe>>(StringComparer.Ordinal);
        var wallByVideo = new ConcurrentDictionary<string, double>(StringComparer.Ordinal);
        var diagByVideo = new ConcurrentDictionary<string, ServeDetectionDiagnostics>(StringComparer.Ordinal);

        await Parallel.ForEachAsync(
            manifest.FullVideos,
            new ParallelOptions { MaxDegreeOfParallelism = FullDatasetFixture.MaxWorkers },
            async (item, ct) =>
            {
                // Strictly blind: pipeline sees only neutral ID and neutral file path.
                var vt0 = Stopwatch.GetTimestamp();
                using var pose = new OnnxMoveNetPoseDetector(paths.MoveNetOnnxModelPath, maxSide: 384, intraOpThreads: 3);
                using var ball = new OnnxWasbBallDetector(paths.WasbOnnxModelPath, intraOpThreads: 3);
                var sourceHash = await DetectorOutputCache.HashFileAsync(item.NeutralPath, ct);
                var cache = new DetectorOutputCache(paths.DetectorCacheRoot, sourceHash);
                // SERVELAB_PASS2_FPS: candidate-check frame rate trial (HANDOFF.md 1B.4); default 30.
                var pass2Fps = double.TryParse(Environment.GetEnvironmentVariable("SERVELAB_PASS2_FPS"), System.Globalization.CultureInfo.InvariantCulture, out var p2) ? p2 : 30.0;
                var detector = new ServeDetector(new CachedValidationPoseDetector(cache, pose, await poseHash),
                    new CachedValidationBallDetector(cache, ball, await ballHash), pass2Fps: pass2Fps);

                await using var video = new FfprobeVideoSource(item.NeutralId, item.NeutralPath);
                await using var audio = new FfmpegAudioSource(item.NeutralPath);

                var res = await detector.DetectServesWithDiagnosticsAsync(video, audio, ct);
                var origFileName = Path.GetFileName(item.SourcePath);
                detectionsByVideo[origFileName] = res.Serves;
                diagByVideo[origFileName] = res.Diagnostics;
                wallByVideo[origFileName] = Stopwatch.GetElapsedTime(vt0).TotalSeconds;
            });

        var totalElapsed = Stopwatch.GetElapsedTime(t0).TotalSeconds;
        var report = ValidationScorer.ScoreVideoDetections(detectionsByVideo, shotRows);

        output.WriteLine("=== Milestone 3 Stage 1: Full-Video Serve Detection Report (ref: validation/serve_shot_times.csv) ===");
        output.WriteLine($"Wall time (3 parallel videos): {totalElapsed:F1} s");
        output.WriteLine($"OVERALL: TP={report.TruePositives}/{report.TotalTruthServes} FP={report.FalsePositives} FN={report.FalseNegatives} | Recall={report.Recall:P1} Precision={report.Precision:P1} | Median contact err={(report.MedianContactErrorSeconds?.ToString("F3") ?? "N/A")} s");
        output.WriteLine($"Windows covering hit+bounce: {report.WindowsCoveringHitAndBounce}/{report.TruePositives} ({report.WindowCoverageRate:P1})");
        output.WriteLine($"Far-end serves: {report.FarEnd.MatchedFarEndServes}/{report.FarEnd.TotalFarEndServes} ({report.FarEnd.Recall:P1}) | median err={(report.FarEnd.MedianContactErrorSeconds?.ToString("F3") ?? "N/A")} s");
        output.WriteLine($"Match agreement (n={report.MatchServesComparedForEnd}): server_end={report.ServerEndMatches}/{report.MatchServesComparedForEnd} ({report.ServerEndAgreementRate:P1}), 1st/2nd={report.ServeNumberMatches}/{report.MatchServesComparedForNumber} ({report.ServeNumberAgreementRate:P1})");
        output.WriteLine($"FP by shot type: {(report.FalsePositivesByShotType.Count == 0 ? "none" : string.Join(", ", report.FalsePositivesByShotType.OrderByDescending(kv => kv.Value).Select(kv => $"{kv.Key}={kv.Value}")))}");
        output.WriteLine($"Targets met: {report.MeetsTargets}");
        foreach (var f in report.TargetFailures)
            output.WriteLine($"  TARGET MISS: {f}");

        // Per-video breakdown for error analysis (joined strictly after blind inference).
        foreach (var videoName in shotRows.Select(r => r.VideoFileName).Distinct().OrderBy(v => v))
        {
            var vRows = shotRows.Where(r => r.VideoFileName == videoName).ToList();
            var vDet = detectionsByVideo.GetValueOrDefault(videoName) ?? [];
            var vReport = ValidationScorer.ScoreVideoDetections(
                new Dictionary<string, IReadOnlyList<DetectedServe>> { [videoName] = vDet },
                vRows);

            var signedErrs = vReport.Matches
                .Select(m => m.Detected.ContactSeconds - m.Truth.ContactSeconds)
                .OrderBy(e => e)
                .ToList();
            var medianSigned = signedErrs.Count > 0 ? signedErrs[signedErrs.Count / 2] : double.NaN;

            var d = diagByVideo.GetValueOrDefault(videoName);
            output.WriteLine(
                $"  {videoName,-30} ({wallByVideo.GetValueOrDefault(videoName),5:F1}s): " +
                $"TP={vReport.TruePositives,2}/{vReport.TotalTruthServes,2} FP={vReport.FalsePositives,2} FN={vReport.FalseNegatives,2} | " +
                $"R={vReport.Recall,5:P1} P={vReport.Precision,5:P1} | med|err|={(vReport.MedianContactErrorSeconds?.ToString("F3") ?? "N/A")}s (signed={medianSigned:+0.000;-0.000;0.000}s) | " +
                $"far={vReport.FarEnd.MatchedFarEndServes}/{vReport.FarEnd.TotalFarEndServes} | end={vReport.ServerEndAgreementRate:P0} 1st/2nd={vReport.ServeNumberAgreementRate:P0}");
            if (d is not null)
            {
                output.WriteLine($"    Diag: p1Frames={d.Pass1Frames} cuts={d.EditCuts} audio={d.AudioOnsets} cands={d.Pass1Candidates} spans={d.Pass2Spans} p2Frames={d.Pass2Frames} p2Confirmed={d.Pass2Confirmed}");
                if (d.CutTimestamps is { Count: > 0 })
                    output.WriteLine($"    Cuts: {string.Join(", ", d.CutTimestamps.Select(t => $"{t:F1}s"))}");
                if (d.FinalizeTraces is { Count: > 0 })
                    output.WriteLine($"    FinalizeDrops: {string.Join(" | ", d.FinalizeTraces.Where(x => !x.StartsWith("nms-drop")).Take(15))}");
            }

            // List missed serves and false positives for diagnosis.
            var matchedTruths = vReport.Matches.Select(m => m.Truth).ToHashSet();
            var missed = vRows.Where(r => r.IsServe && !matchedTruths.Contains(r)).ToList();
            if (missed.Count > 0)
            {
                output.WriteLine($"    Missed ({missed.Count}): " + string.Join(", ",
                    missed.Take(12).Select(m => $"{m.ContactSeconds:F1}s({m.ServerEnd},{m.ServeNumber})")));
                if (d?.CandidateTraces is { Count: > 0 })
                {
                    foreach (var m in missed.Take(6))
                    {
                        var nearTraces = d.CandidateTraces
                            .Where(tr =>
                            {
                                var at = tr.IndexOf('@');
                                var sIdx = tr.IndexOf('s', at + 1);
                                return at >= 0 && sIdx > at &&
                                       double.TryParse(tr[(at + 1)..sIdx], System.Globalization.CultureInfo.InvariantCulture, out var ct) &&
                                       Math.Abs(ct - m.ContactSeconds) <= 2.0;
                            })
                            .ToList();
                        output.WriteLine($"      Miss@{m.ContactSeconds:F1}s traces: {(nearTraces.Count == 0 ? "NO PASS1 CAND" : string.Join(" | ", nearTraces))}");
                        // Session finalisation can drop a confirmed candidate: "<rule> <contact>(...)".
                        var drops = (d.FinalizeTraces ?? []).Where(tr =>
                        {
                            var parts = tr.Split(' ', 3);
                            var num = parts.Length > 1 ? parts[1].Split('(')[0] : "";
                            return double.TryParse(num, System.Globalization.CultureInfo.InvariantCulture, out var ct) && Math.Abs(ct - m.ContactSeconds) <= 0.5;
                        }).ToList();
                        if (drops.Count > 0)
                            output.WriteLine($"      Miss@{m.ContactSeconds:F1}s dropped by: {string.Join(" | ", drops)}");
                    }
                }
            }

            var matchedDets = vReport.Matches.Select(m => m.Detected).ToHashSet();
            var fps = vDet.Where(d => !matchedDets.Contains(d)).ToList();
            if (fps.Count > 0)
            {
                output.WriteLine($"    FPs ({fps.Count}): " + string.Join(", ",
                    fps.Take(12).Select(fp =>
                    {
                        var nearRow = vRows.OrderBy(r => Math.Abs(r.ContactSeconds - fp.ContactSeconds)).FirstOrDefault();
                        var nearDesc = nearRow is not null && Math.Abs(nearRow.ContactSeconds - fp.ContactSeconds) <= 0.6
                            ? $"{nearRow.Shot}@{nearRow.ContactSeconds:F1}s"
                            : "no-row";
                        return $"{fp.ContactSeconds:F1}s({fp.ServerEnd},c={fp.Confidence:F2},{nearDesc})";
                    })));
            }
        }

        Assert.True(report.MeetsTargets, string.Join(" | ", report.TargetFailures));
    }
}
