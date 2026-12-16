using ServeLab.Core.Audio;
using ServeLab.Core.Detection;

namespace ServeLab.Pipeline;

public sealed record ServeDetectionDiagnostics(
    int Pass1Frames,
    int EditCuts,
    int AudioOnsets,
    int Pass1Candidates,
    int Pass2Spans,
    int Pass2Frames,
    int Pass2Confirmed,
    IReadOnlyList<string>? CandidateTraces = null,
    IReadOnlyList<string>? FinalizeTraces = null,
    IReadOnlyList<double>? CutTimestamps = null);

public sealed record ServeDetectionRunResult(
    IReadOnlyList<DetectedServe> Serves,
    ServeDetectionDiagnostics Diagnostics);

/// <summary>
/// Two-pass full-video serve detector (HANDOFF.md section 3 step 3):
/// Pass 1 streams 5 fps frames for edit cuts + pose (IPoseDetector) plus full audio onsets;
/// Pass 2 coalesces candidate windows into disjoint spans and confirms at ~30 fps with IBallDetector.
/// </summary>
public sealed class ServeDetector(
    IPoseDetector poseDetector,
    IBallDetector ballDetector,
    IReadOnlyList<NormalizedRect>? overlayMasks = null,
    IProgress<AnalysisProgress>? progress = null,
    bool practiceSet = false,
    double pass2Fps = 30.0) : IServeDetector
{
    private const int Pass1Fps = 5;
    private const int Pass1BatchSize = 8;

    // Share of a full-video analysis spent in pass 1 and pass 2 (ServeAnalysisPipeline reports the rest).
    internal const double Pass1Share = 0.45;
    internal const double Pass2Share = 0.15;
    private readonly IReadOnlyList<NormalizedRect> _overlayMasks = overlayMasks ?? WasbBallCodec.DefaultOverlayMasks;

    public async Task<IReadOnlyList<DetectedServe>> DetectServesAsync(
        IVideoSource video,
        IAudioSource? audio,
        CancellationToken cancellationToken = default) =>
        (await DetectServesWithDiagnosticsAsync(video, audio, cancellationToken)).Serves;

    public async Task<ServeDetectionRunResult> DetectServesWithDiagnosticsAsync(
        IVideoSource video,
        IAudioSource? audio,
        CancellationToken cancellationToken = default)
    {
        var meta = await video.ProbeAsync(cancellationToken);

        // 1. Decode audio once and detect transient onsets (racket pops / bounces).
        IReadOnlyList<AudioOnset> audioOnsets = [];
        if (audio is not null)
        {
            var track = await audio.ReadAudioAsync(cancellationToken);
            if (track is { Samples.Length: > 0 })
                audioOnsets = AudioOnsetDetector.DetectOnsets(track.Samples, track.SampleRateHz, track.Channels);
        }

        // 2. Pass 1: stream whole video at 5 fps in small batches for edit-cut signatures + pose.
        var signatures = new List<FrameSignature>();
        var framePoses = new List<FramePose>();
        var batch = new List<VideoFrame>(Pass1BatchSize);
        var displayWidth = meta.DisplayWidth;
        var displayHeight = meta.DisplayHeight;
        var lastTimestamp = meta.DurationSeconds;

        await foreach (var frame in video.ReadFramesAsync(targetFps: Pass1Fps, cancellationToken: cancellationToken))
        {
            displayWidth = frame.Width;
            displayHeight = frame.Height;
            lastTimestamp = Math.Max(lastTimestamp, frame.TimestampSeconds);

            signatures.Add(EditCutDetector.ExtractSignature(
                frame.RgbaPixels.Span, frame.BufferWidth, frame.BufferHeight, frame.Index, frame.TimestampSeconds, _overlayMasks));

            batch.Add(frame);
            if (batch.Count >= Pass1BatchSize)
            {
                await FlushPoseBatchAsync(batch, framePoses, cancellationToken);
                batch.Clear();
                if (meta.DurationSeconds > 0)
                    progress?.Report(new AnalysisProgress("Finding serves", Pass1Share * Math.Clamp(frame.TimestampSeconds / meta.DurationSeconds, 0, 1)));
            }
        }

        if (batch.Count > 0)
        {
            await FlushPoseBatchAsync(batch, framePoses, cancellationToken);
            batch.Clear();
        }

        var cuts = EditCutDetector.DetectCuts(signatures);
        var duration = lastTimestamp > 0 ? lastTimestamp : meta.DurationSeconds;

        // 3. Propose candidate windows from pose + edit cuts + audio onsets.
        var candidates = ServeCandidateScorer.ProposeCandidates(framePoses, cuts, audioOnsets, duration);
        if (candidates.Count == 0)
        {
            return new ServeDetectionRunResult([], new ServeDetectionDiagnostics(
                signatures.Count, cuts.Count, audioOnsets.Count, 0, 0, 0, 0));
        }

        // 4. Coalesce overlapping Pass 2 windows into disjoint spans so no frame is decoded or inferred twice.
        var spans = new List<(double Start, double End, List<ServeCandidateWindow> Members)>();
        foreach (var cand in candidates.OrderBy(c => c.WindowStartSeconds))
        {
            if (spans.Count > 0 && cand.WindowStartSeconds <= spans[^1].End + 0.25)
            {
                var prev = spans[^1];
                prev.Members.Add(cand);
                spans[^1] = (prev.Start, Math.Max(prev.End, cand.WindowEndSeconds), prev.Members);
            }
            else
            {
                spans.Add((cand.WindowStartSeconds, cand.WindowEndSeconds, [cand]));
            }
        }

        // Subsample 59/60 fps videos by 2 (~30 fps) to match WASB-SBDT's 30 fps training motion scale and halve compute.
        // pass2Fps below 30 (HANDOFF.md 1B.4 trial) thins the candidate check further.
        var frameStride = pass2Fps >= 30.0
            ? (meta.NominalFps >= 45.0 ? 2 : 1)
            : Math.Max(1, (int)Math.Round(Math.Max(1.0, meta.NominalFps) / pass2Fps));
        var confirmed = new List<ConfirmedServeCandidate>(candidates.Count);
        var traces = new List<string>(candidates.Count);
        var totalPass2Frames = 0;
        // Progress inside this stage moves per 30-frame chunk: on a phone one span can take minutes.
        var fps = meta.NominalFps > 0 ? meta.NominalFps : 30.0;
        var expectedPass2Frames = Math.Max(1.0, spans.Sum(s => (s.End - s.Start) * fps / frameStride));
        void ReportPass2(int spanIndex) => progress?.Report(new AnalysisProgress(
            $"Checking serve candidates ({spanIndex + 1} of {spans.Count})",
            Pass1Share + Pass2Share * Math.Min(1.0, totalPass2Frames / expectedPass2Frames)));

        for (var spanIndex = 0; spanIndex < spans.Count; spanIndex++)
        {
            var (spanStart, spanEnd, members) = spans[spanIndex];
            cancellationToken.ThrowIfCancellationRequested();
            ReportPass2(spanIndex);

            // Stream each span in small chunks of 30 frames to keep memory bounded on long spans.
            var spanBallPoints = new List<BallPoint>();
            var chunk = new List<VideoFrame>(30);
            var rawIdx = 0;

            await foreach (var frame in video.ReadFramesAsync(
                startSeconds: spanStart,
                endSeconds: spanEnd,
                targetFps: null,
                cancellationToken: cancellationToken))
            {
                displayWidth = frame.Width;
                displayHeight = frame.Height;
                if (rawIdx % frameStride == 0)
                {
                    chunk.Add(frame);
                    totalPass2Frames++;
                    if (chunk.Count >= 30)
                    {
                        await FlushBallChunkAsync(chunk, spanBallPoints, cancellationToken);
                        chunk.Clear();
                        ReportPass2(spanIndex);
                    }
                }
                rawIdx++;
            }

            if (chunk.Count > 0)
            {
                await FlushBallChunkAsync(chunk, spanBallPoints, cancellationToken);
                chunk.Clear();
            }

            foreach (var cand in members)
            {
                var windowBalls = spanBallPoints
                    .Where(b => b.TimestampSeconds >= cand.WindowStartSeconds - 0.05 &&
                                b.TimestampSeconds <= cand.WindowEndSeconds + 0.05)
                    .ToList();

                var ok = ServeCandidateScorer.ConfirmCandidate(
                    cand, windowBalls, framePoses, audioOnsets, displayWidth, displayHeight, duration, out var reason);

                traces.Add($"cand@{cand.ApproxContactSeconds:F2}s[{cand.WindowStartSeconds:F1}..{cand.WindowEndSeconds:F1},{cand.SourceTag}] -> {reason}");
                if (ok is not null)
                    confirmed.Add(ok);
            }
        }

        // 5. Session-level finalization: rally suppression, dedup, A/V offset refinement, 1st/2nd serve assignment.
        var finalizeTraces = new List<string>();
        var hasOpponent = ServeCandidateScorer.HasOpponentOnCourt(framePoses);
        var finalized = ServeCandidateScorer.FinalizeServes(confirmed, cuts, audioOnsets, duration, hasOpponent, finalizeTraces, practiceSet);

        var serves = finalized.Select(s => new DetectedServe(
            StartSeconds: s.StartSeconds,
            ContactSeconds: s.ContactSeconds,
            EndSeconds: s.EndSeconds,
            ServerEnd: s.ServerEnd switch
            {
                DetectedCourtEnd.Near => CourtEnd.Near,
                DetectedCourtEnd.Far => CourtEnd.Far,
                _ => CourtEnd.Unknown
            },
            ServeNumber: s.ServeNumber switch
            {
                DetectedServeNumber.First => ServeNumber.First,
                DetectedServeNumber.Second => ServeNumber.Second,
                _ => ServeNumber.Unknown
            },
            Confidence: s.Confidence)).ToList();

        return new ServeDetectionRunResult(
            serves,
            new ServeDetectionDiagnostics(
                Pass1Frames: signatures.Count,
                EditCuts: cuts.Count,
                AudioOnsets: audioOnsets.Count,
                Pass1Candidates: candidates.Count,
                Pass2Spans: spans.Count,
                Pass2Frames: totalPass2Frames,
                Pass2Confirmed: confirmed.Count,
                CandidateTraces: traces,
                FinalizeTraces: finalizeTraces,
                CutTimestamps: cuts.Select(c => c.TimestampSeconds).ToList()));
    }

    private async Task FlushPoseBatchAsync(
        List<VideoFrame> batch,
        List<FramePose> destination,
        CancellationToken cancellationToken)
    {
        var detections = await poseDetector.DetectPoseAsync(batch, cancellationToken);
        for (var i = 0; i < detections.Count && i < batch.Count; i++)
        {
            var d = detections[i];
            var f = batch[i];
            destination.Add(new FramePose(
                f.Index,
                d.TimestampSeconds,
                f.Width,
                f.Height,
                d.People ?? []));
        }
    }

    private async Task FlushBallChunkAsync(
        List<VideoFrame> chunk,
        List<BallPoint> destination,
        CancellationToken cancellationToken)
    {
        var detections = await ballDetector.DetectBallAsync(chunk, cancellationToken);
        foreach (var bd in detections)
            destination.Add(new BallPoint(bd.FrameIndex, bd.TimestampSeconds, bd.X, bd.Y, bd.Confidence));
    }
}
