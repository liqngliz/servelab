using ServeLab.Core.Audio;

namespace ServeLab.Core.Detection;

public enum DetectedCourtEnd
{
    Unknown,
    Near,
    Far
}

public enum DetectedServeNumber
{
    Unknown,
    First,
    Second
}

public readonly record struct BallPoint(
    int FrameIndex,
    double TimestampSeconds,
    double X,
    double Y,
    double Confidence);

public sealed record ServeCandidateWindow(
    double ApproxContactSeconds,
    double WindowStartSeconds,
    double WindowEndSeconds,
    double CutBeforeSeconds,
    double CutAfterSeconds,
    DetectedCourtEnd EndHint,
    double PriorScore,
    string SourceTag);

public sealed record ConfirmedServeCandidate(
    double StartSeconds,
    double ContactSeconds,
    double EndSeconds,
    DetectedCourtEnd ServerEnd,
    double? ServerXNorm,
    bool HasFollowingRally,
    double Confidence,
    double? VisualToAudioDeltaSeconds,
    bool HasVisualContactKink,
    bool HasPoseSupport);

public sealed record ScoredServe(
    double StartSeconds,
    double ContactSeconds,
    double EndSeconds,
    DetectedCourtEnd ServerEnd,
    DetectedServeNumber ServeNumber,
    double Confidence);

/// <summary>
/// Pure C# two-pass serve candidate generation, ball/pose/audio confirmation, rally rejection,
/// and 1st/2nd serve assignment (HANDOFF.md section 3 step 3).
/// </summary>
public static class ServeCandidateScorer
{
    /// <summary>Edit cuts are found on the 5 fps pass-1 samples: a cut lies up to one sample (0.2 s) before its time.</summary>
    public const double CutTimeUncertaintySeconds = 0.2;

    public const double MinServeSpacingSeconds = 2.2;
    public const double DefaultPreContactWindowSeconds = 1.6;
    public const double DefaultPostContactWindowSeconds = 1.5;

    /// <summary>
    /// Pass 1: Combine 5 fps pose arm-raise peaks, edit cuts, and audio onsets into candidate windows
    /// for full-resolution Pass 2 confirmation.
    /// </summary>
    public static IReadOnlyList<ServeCandidateWindow> ProposeCandidates(
        IReadOnlyList<FramePose> poses,
        IReadOnlyList<EditCut> cuts,
        IReadOnlyList<AudioOnset> audioOnsets,
        double durationSeconds)
    {
        if (durationSeconds <= 0.5)
            return [];

        var raw = new List<(double Time, DetectedCourtEnd Hint, double Score, string Tag, bool IsPose)>();

        // 1. Pose-based serve candidates: near or far player raising hitting arm above head/shoulders.
        var nearArmSeries = new List<(double T, double Raise, double Score)>(poses.Count);
        var farArmSeries = new List<(double T, double Raise, double Score)>(poses.Count);

        foreach (var fp in poses)
        {
            if (fp.FrameHeight <= 0 || fp.People.Count == 0)
            {
                nearArmSeries.Add((fp.TimestampSeconds, -1.0, 0.0));
                farArmSeries.Add((fp.TimestampSeconds, -1.0, 0.0));
                continue;
            }

            var bestNearRaise = -1.0;
            var bestNearScore = 0.0;
            var bestFarRaise = -1.0;
            var bestFarScore = 0.0;

            foreach (var person in fp.People)
            {
                var cyNorm = person.CenterY / fp.FrameHeight;
                var hNorm = person.BoxHeight / fp.FrameHeight;
                var raise = person.ArmRaiseRatio();
                if (double.IsNaN(raise))
                    continue;

                var isNear = cyNorm >= 0.40 && hNorm >= 0.14;
                if (isNear)
                {
                    if (raise > bestNearRaise)
                    {
                        bestNearRaise = raise;
                        bestNearScore = person.Score;
                    }
                }
                else if (cyNorm >= 0.12 && cyNorm < 0.44 && hNorm >= 0.04)
                {
                    if (raise > bestFarRaise)
                    {
                        bestFarRaise = raise;
                        bestFarScore = person.Score;
                    }
                }
            }

            nearArmSeries.Add((fp.TimestampSeconds, bestNearRaise, bestNearScore));
            farArmSeries.Add((fp.TimestampSeconds, bestFarRaise, bestFarScore));
        }

        AddArmRaisePeaks(nearArmSeries, minRaise: 0.10, DetectedCourtEnd.Near, "pose-near", raw);
        AddArmRaisePeaks(farArmSeries, minRaise: 0.08, DetectedCourtEnd.Far, "pose-far", raw);

        // 2. Edit-cut segment start candidates: in highlight videos, each cut begins a new point (near or far).
        var segmentStarts = new List<double> { 0.0 };
        foreach (var c in cuts)
            segmentStarts.Add(c.TimestampSeconds);

        for (var s = 0; s < segmentStarts.Count; s++)
        {
            var segStart = segmentStarts[s];
            var segEnd = s + 1 < segmentStarts.Count ? segmentStarts[s + 1] : durationSeconds;
            if (segEnd - segStart < 1.2)
                continue;

            // Scan all clear audio transients in the opening 5.5 s after a cut (ball bounces before toss can precede contact)
            // and propose up to the top 2 strongest well-spaced transients.
            var searchLo = segStart + 0.45;
            var searchHi = Math.Min(segEnd - 0.35, segStart + 5.5);
            var segOnsets = new List<AudioOnset>();
            foreach (var o in audioOnsets)
            {
                if (o.TimestampSeconds < searchLo) continue;
                if (o.TimestampSeconds > searchHi) break;
                if (o.LocalSnr >= 4.0)
                    segOnsets.Add(o);
            }

            if (segOnsets.Count > 0)
            {
                var orderedSeg = segOnsets.OrderByDescending(o => o.LocalSnr).ToList();
                var strongest = orderedSeg[0];
                raw.Add((Math.Max(segStart + 0.3, strongest.TimestampSeconds - 0.12), DetectedCourtEnd.Unknown, 0.72, "cut+audio", false));
                var second = orderedSeg.Skip(1).FirstOrDefault(o => Math.Abs(o.TimestampSeconds - strongest.TimestampSeconds) >= 0.9);
                if (second.LocalSnr > 0)
                    raw.Add((Math.Max(segStart + 0.3, second.TimestampSeconds - 0.12), DetectedCourtEnd.Unknown, 0.58, "cut+audio2", false));
            }
            else if (segEnd - segStart >= 1.8)
            {
                raw.Add((Math.Min(segStart + 1.5, segEnd - 0.8), DetectedCourtEnd.Unknown, 0.45, "cut-probe", false));
            }
        }

        // 3. Quiet-gap audio onsets: handles unedited matches / far serves / practice reps without cuts.
        for (var i = 0; i < audioOnsets.Count; i++)
        {
            var o = audioOnsets[i];
            if (o.LocalSnr < 3.5)
                continue;

            var prevOnsetT = i > 0 ? audioOnsets[i - 1].TimestampSeconds : double.NegativeInfinity;
            var cutBefore = FindLastCutBefore(cuts, o.TimestampSeconds);
            var gapFromPrev = o.TimestampSeconds - prevOnsetT;
            var afterCut = cutBefore > 0 && o.TimestampSeconds - cutBefore <= 5.5 && prevOnsetT < cutBefore;

            if (gapFromPrev >= 2.0 || afterCut)
            {
                raw.Add((Math.Max(0.2, o.TimestampSeconds - 0.12), DetectedCourtEnd.Unknown, 0.65, "quiet-audio", false));
            }
        }

        // Merge nearby raw proposals within 1.10 s; prefer pose peak time while avoiding pulling in prior serves' bounces.
        raw.Sort((a, b) => a.Time.CompareTo(b.Time));
        var merged = new List<(double Time, double MinTime, double MaxTime, DetectedCourtEnd Hint, double Score, string Tag, bool IsPose)>();
        foreach (var item in raw)
        {
            if (merged.Count > 0 && item.Time - merged[^1].MaxTime <= 1.10)
            {
                var prev = merged[^1];
                var pickItemTime = (item.IsPose && !prev.IsPose) || (item.IsPose == prev.IsPose && item.Score > prev.Score);
                var bestTime = pickItemTime ? item.Time : prev.Time;
                var bestHint = prev.Hint != DetectedCourtEnd.Unknown ? prev.Hint : item.Hint;
                if (item.Hint != DetectedCourtEnd.Unknown && pickItemTime)
                    bestHint = item.Hint;
                var combinedScore = Math.Min(1.0, Math.Max(prev.Score, item.Score) + 0.15);
                var tag = prev.Tag.Contains(item.Tag, StringComparison.Ordinal) ? prev.Tag : $"{prev.Tag}+{item.Tag}";
                merged[^1] = (bestTime, Math.Min(prev.MinTime, item.Time), Math.Max(prev.MaxTime, item.Time), bestHint, combinedScore, tag, prev.IsPose || item.IsPose);
            }
            else
            {
                merged.Add((item.Time, item.Time, item.Time, item.Hint, item.Score, item.Tag, item.IsPose));
            }
        }

        var windows = new List<ServeCandidateWindow>(merged.Count);
        foreach (var m in merged)
        {
            var cutBefore = FindLastCutBefore(cuts, m.Time);
            var cutAfter = FindNextCutAfter(cuts, m.Time, durationSeconds);

            var anchorStart = m.IsPose ? Math.Max(m.MinTime, m.Time - 0.35) : m.MinTime;
            var winStart = Math.Max(cutBefore, Math.Max(0.0, anchorStart - 1.15));
            var winEnd = Math.Min(cutAfter, Math.Min(durationSeconds, m.MaxTime + 1.55));
            if (winEnd - winStart < 0.7)
                continue;

            windows.Add(new ServeCandidateWindow(
                ApproxContactSeconds: m.Time,
                WindowStartSeconds: winStart,
                WindowEndSeconds: winEnd,
                CutBeforeSeconds: cutBefore,
                CutAfterSeconds: cutAfter,
                EndHint: m.Hint,
                PriorScore: m.Score,
                SourceTag: m.Tag));
        }

        return windows;
    }

    /// <summary>
    /// Pass 2: Confirm a candidate window using full-resolution ball detections, 5 fps poses, and audio onsets.
    /// Rejects aborted tosses, rally groundstrokes/overheads, and empty windows; refines contact time and server end.
    /// </summary>
    public static ConfirmedServeCandidate? ConfirmCandidate(
        ServeCandidateWindow candidate,
        IReadOnlyList<BallPoint> rawBalls,
        IReadOnlyList<FramePose> allPoses,
        IReadOnlyList<AudioOnset> allAudioOnsets,
        int frameWidth,
        int frameHeight,
        double durationSeconds) =>
        ConfirmCandidate(candidate, rawBalls, allPoses, allAudioOnsets, frameWidth, frameHeight, durationSeconds, out _);

    public static ConfirmedServeCandidate? ConfirmCandidate(
        ServeCandidateWindow candidate,
        IReadOnlyList<BallPoint> rawBalls,
        IReadOnlyList<FramePose> allPoses,
        IReadOnlyList<AudioOnset> allAudioOnsets,
        int frameWidth,
        int frameHeight,
        double durationSeconds,
        out string reason)
    {
        reason = "ok";
        if (frameWidth <= 0 || frameHeight <= 0)
        {
            reason = "bad-dims";
            return null;
        }

        // Filter single-frame outlier jumps from ball detections before trajectory analysis.
        var balls = FilterBallOutliers(rawBalls, frameWidth, frameHeight);
        if (balls.Count < 3)
        {
            reason = $"few-balls(raw={rawBalls.Count},filt={balls.Count})";
            return null;
        }

        // Inspect poses around candidate window.
        var nearArmPeak = FindBestArmRaiseInWindow(allPoses, candidate.WindowStartSeconds, candidate.WindowEndSeconds, frameHeight, wantNear: true);
        var farArmPeak = FindBestArmRaiseInWindow(allPoses, candidate.WindowStartSeconds, candidate.WindowEndSeconds, frameHeight, wantNear: false);

        // Search for best serve contact transition in the ball trajectory.
        var ballEvent = FindBestServeLaunchInBallTrack(balls, candidate, frameWidth, frameHeight, allPoses, allAudioOnsets);
        if (ballEvent is null)
        {
            reason = $"no-launch(raw={rawBalls.Count},filt={balls.Count},nearArm={nearArmPeak.MaxRaise:F2})";
            return null;
        }

        var ev = ballEvent.Value;

        // Re-evaluate poses around the detected contact event (allow 1.15 s look-behind when toss leaves top of frame)
        // and require spatial alignment (X proximity and upper-body contact height) so adjacent-court balls or
        // low 2nd bounces never borrow the near server's pose.
        var localNearArm = FindBestArmRaiseInWindow(allPoses, ev.ContactSeconds - 1.15, ev.ContactSeconds + 0.35, frameHeight, wantNear: true);
        var localFarArm = FindBestArmRaiseInWindow(allPoses, ev.ContactSeconds - 1.00, ev.ContactSeconds + 0.35, frameHeight, wantNear: false);
        var nearSpatiallyAligned =
            (!localNearArm.PersonCenterX.HasValue || Math.Abs(ev.ContactX - localNearArm.PersonCenterX.Value) <= frameWidth * 0.24) &&
            (!localNearArm.PersonYNorm.HasValue || ev.ContactY / frameHeight < Math.Min(0.42, localNearArm.PersonYNorm.Value - 0.04));
        var effectiveNearArm = nearSpatiallyAligned
            ? localNearArm
            : new ArmPeak(double.NaN, -1.0, null, null, null, null);

        // Reject if strong incoming cross-court rally trajectory precedes contact (groundstroke/volley/overhead).
        if (ev.HasIncomingCrossCourtBall && !ev.HasVerticalToss && effectiveNearArm.MaxRaise < 0.14)
        {
            reason = $"incoming-rally(t={ev.ContactSeconds:F2},nearArm={effectiveNearArm.MaxRaise:F2})";
            return null;
        }

        // Classify server end using spatially-aligned local pose + ball perspective kinematics.
        var serverEnd = ClassifyServerEnd(ev, effectiveNearArm, localFarArm, frameWidth, frameHeight);

        // Back-project contact time when the toss kink wasn't directly observed (e.g. toss above frame in low-angle camera)
        // and the first post-contact detection is already below/away from the near server's overhead reach.
        var contactSec = ev.ContactSeconds;
        if (!ev.HasVerticalToss && serverEnd == DetectedCourtEnd.Near)
        {
            contactSec = BackProjectNearContact(ev, effectiveNearArm, frameWidth, frameHeight);
        }

        // Check for nearby audio pop (racket hit occurs near or shortly after visual contact; allow small look-behind
        // when first ball detection was delayed after contact).
        AudioOnset? matchedAudio = null;
        var maxAudioDelay = serverEnd == DetectedCourtEnd.Far ? 0.35 : 0.28;
        foreach (var o in allAudioOnsets)
        {
            var dt = o.TimestampSeconds - contactSec;
            if (dt >= -0.18 && dt <= maxAudioDelay && o.LocalSnr >= 3.5)
            {
                if (matchedAudio is null || o.LocalSnr > matchedAudio.Value.LocalSnr)
                    matchedAudio = o;
            }
        }

        // Require sufficient multi-cue evidence so noise/rally clips are rejected.
        var hasPoseSupport = serverEnd == DetectedCourtEnd.Near
            ? effectiveNearArm.MaxRaise >= 0.10
            : localFarArm.MaxRaise >= 0.08;
        var hasAudioSupport = matchedAudio is not null;
        var isPostCutStart = candidate.CutBeforeSeconds >= 0 &&
                             contactSec - candidate.CutBeforeSeconds is >= 0.35 and <= 5.2;

        var confidence = 0.0;
        confidence += Math.Min(0.45, ev.LaunchScore * 0.45);
        if (ev.HasVerticalToss) confidence += 0.25;
        if (ev.HasBounceReversal) confidence += 0.08;
        if (hasPoseSupport) confidence += 0.22;
        if (hasAudioSupport) confidence += 0.15;
        if (isPostCutStart) confidence += 0.08;
        if (ev.HasIncomingCrossCourtBall && effectiveNearArm.MaxRaise < 0.16) confidence -= 0.35;

        // Must have strong flight + at least one corroborating cue (toss, pose, or audio)
        if (confidence < 0.44)
        {
            reason = $"low-conf({confidence:F2},t={contactSec:F2},end={serverEnd},ls={ev.LaunchScore:F2},toss={ev.HasVerticalToss},pose={hasPoseSupport},aud={hasAudioSupport})";
            return null;
        }
        if (!ev.HasVerticalToss && !hasPoseSupport && !hasAudioSupport)
        {
            reason = $"no-cue(t={contactSec:F2})";
            return null;
        }

        // Detect if a return/rally follows this serve (used for rally suppression and 1st/2nd serve assignment).
        var hasFollowingRally = DetectFollowingRally(contactSec, candidate.CutAfterSeconds, allAudioOnsets, balls, frameHeight);

        // Serve window covers toss prep through bounce (~1.5 s after contact), clamped to edit cuts.
        // A cut's time is the first pass-1 sample of the new shot, so the shot can change up to one sample earlier:
        // end the window one sample before the cut, so court calibration never sees the next shot's framing.
        var startSec = Math.Max(candidate.CutBeforeSeconds, Math.Max(0.0, contactSec - DefaultPreContactWindowSeconds));
        var cutEnd = candidate.CutAfterSeconds < durationSeconds ? candidate.CutAfterSeconds - CutTimeUncertaintySeconds : candidate.CutAfterSeconds;
        var endSec = Math.Min(durationSeconds, Math.Min(cutEnd, contactSec + DefaultPostContactWindowSeconds));
        if (endSec < contactSec + 0.5)
        {
            reason = $"short-end(t={contactSec:F2},cutAfter={candidate.CutAfterSeconds:F2})";
            return null;
        }

        reason = $"confirmed(t={contactSec:F2},rawT={ev.ContactSeconds:F2},end={serverEnd},c={confidence:F2},toss={ev.HasVerticalToss},pose={hasPoseSupport},aud={hasAudioSupport},rally={hasFollowingRally})";

        var serverXNorm = serverEnd == DetectedCourtEnd.Near && effectiveNearArm.PersonXNorm.HasValue
            ? effectiveNearArm.PersonXNorm
            : ev.ContactX / frameWidth;

        double? audioDelta = matchedAudio is { } ma ? ma.TimestampSeconds - contactSec : null;

        return new ConfirmedServeCandidate(
            StartSeconds: startSec,
            ContactSeconds: contactSec,
            EndSeconds: endSec,
            ServerEnd: serverEnd,
            ServerXNorm: serverXNorm,
            HasFollowingRally: hasFollowingRally,
            Confidence: Math.Clamp(confidence, 0.0, 1.0),
            VisualToAudioDeltaSeconds: audioDelta,
            HasVisualContactKink: ev.HasVerticalToss,
            HasPoseSupport: hasPoseSupport);
    }

    /// <summary>
    /// Estimates from 5 fps pose frames whether a second player (opponent/partner) is present on the far court.
    /// Solo practice baskets have only the near server and cannot generate multi-shot match rallies.
    /// </summary>
    public static bool HasOpponentOnCourt(IReadOnlyList<FramePose> poses)
    {
        if (poses.Count == 0)
            return true; // Conservative default when pose is unavailable.

        var multiPlayerOrFarFrames = 0;
        var validFrames = 0;
        foreach (var fp in poses)
        {
            if (fp.FrameHeight <= 0)
                continue;
            validFrames++;
            if (fp.People.Count >= 2 || fp.People.Any(p => p.CenterY / fp.FrameHeight < 0.42 && p.Score >= 0.20))
                multiPlayerOrFarFrames++;
        }

        return validFrames == 0 || (double)multiPlayerOrFarFrames / validFrames >= 0.05;
    }

    /// <summary>
    /// Final session-level pass: suppresses rally follow-ups, deduplicates overlapping candidates,
    /// calibrates per-video audio offset, and assigns 1st vs 2nd serve numbers.
    /// </summary>
    public static IReadOnlyList<ScoredServe> FinalizeServes(
        IReadOnlyList<ConfirmedServeCandidate> confirmed,
        IReadOnlyList<EditCut> cuts,
        IReadOnlyList<AudioOnset> allAudioOnsets,
        double durationSeconds,
        bool hasOpponentOnCourt = true,
        List<string>? finalizeTraces = null,
        bool practiceSet = false)
    {
        if (confirmed.Count == 0)
            return [];

        // Even if MoveNet missed a tiny far-end opponent, confirmed high-confidence Far serves prove two-end play.
        var hasFarServes = confirmed.Count(c => c.ServerEnd == DetectedCourtEnd.Far && c.Confidence >= 0.72) >= 2;
        // A practice set (the Serve Lab upload) has no rallies: players on other courts and far-end look-alikes
        // must not switch on the match rules that drop serves following each other within seconds.
        var isMatchOrTwoPlayer = !practiceSet && (hasOpponentOnCourt || hasFarServes);

        // 1. Estimate per-video near-serve audio/video offset from clean near serves where visual contact is sharp.
        var nearDeltas = confirmed
            .Where(c => c.ServerEnd == DetectedCourtEnd.Near && c.HasVisualContactKink && c.VisualToAudioDeltaSeconds.HasValue)
            .Select(c => c.VisualToAudioDeltaSeconds!.Value)
            .OrderBy(v => v)
            .ToList();
        var avOffset = nearDeltas.Count >= 3 ? nearDeltas[nearDeltas.Count / 2] : (double?)null;

        // 2. Refine contact time for candidates lacking a direct toss kink using offset-corrected audio onset.
        var refined = new List<ConfirmedServeCandidate>(confirmed.Count);
        foreach (var c in confirmed)
        {
            var contact = c.ContactSeconds;
            if (!c.HasVisualContactKink && avOffset.HasValue && c.VisualToAudioDeltaSeconds.HasValue)
            {
                var speedOfSoundExtra = c.ServerEnd == DetectedCourtEnd.Far ? 0.075 : 0.0;
                var audioTime = c.ContactSeconds + c.VisualToAudioDeltaSeconds.Value;
                var audioDerivedContact = audioTime - (avOffset.Value + speedOfSoundExtra);
                if (Math.Abs(audioDerivedContact - c.ContactSeconds) <= 0.25)
                    contact = 0.5 * (contact + audioDerivedContact);
            }

            var cutBefore = FindLastCutBefore(cuts, contact);
            var cutAfter = FindNextCutAfter(cuts, contact, durationSeconds);
            var start = Math.Max(cutBefore, Math.Max(0.0, contact - DefaultPreContactWindowSeconds));
            var cutEnd = cutAfter < durationSeconds ? cutAfter - CutTimeUncertaintySeconds : cutAfter;
            var end = Math.Min(durationSeconds, Math.Min(cutEnd, contact + DefaultPostContactWindowSeconds));
            refined.Add(c with { ContactSeconds = contact, StartSeconds = start, EndSeconds = end });
        }

        // 3. Priority-weighted non-maximum suppression within MinServeSpacingSeconds:
        // prioritize pose-backed and higher-confidence serves so weak earlier glitches or later 2nd-bounce FPs
        // cannot trigger domino suppression of true serves; break near-ties (within 0.10) earliest-first.
        static double NmsPriority(ConfirmedServeCandidate c) =>
            c.Confidence + (c.HasPoseSupport ? 0.20 : 0.0) + (c.VisualToAudioDeltaSeconds.HasValue ? 0.06 : 0.0);

        var prioritized = refined
            .OrderByDescending(NmsPriority)
            .ThenBy(c => c.ContactSeconds)
            .ToList();

        var kept = new List<ConfirmedServeCandidate>();
        foreach (var cand in prioritized)
        {
            var conflictIdx = -1;
            for (var i = 0; i < kept.Count; i++)
            {
                if (Math.Abs(kept[i].ContactSeconds - cand.ContactSeconds) < MinServeSpacingSeconds)
                {
                    conflictIdx = i;
                    break;
                }
            }

            if (conflictIdx >= 0)
            {
                var existing = kept[conflictIdx];
                // Within a near-tie in priority, prefer the earlier event (serve precedes its own bounce/return),
                // but never let a pose-less artifact overwrite a spatially-aligned pose-backed serve.
                if (cand.ContactSeconds < existing.ContactSeconds &&
                    NmsPriority(existing) - NmsPriority(cand) <= 0.10 &&
                    (cand.HasPoseSupport || !existing.HasPoseSupport))
                {
                    finalizeTraces?.Add($"nms-prefer-earlier {existing.ContactSeconds:F2} -> {cand.ContactSeconds:F2}");
                    kept[conflictIdx] = cand;
                }
                else
                {
                    finalizeTraces?.Add($"nms-drop {cand.ContactSeconds:F2}({cand.Confidence:F2}) near {existing.ContactSeconds:F2}({existing.Confidence:F2})");
                }
                continue;
            }

            kept.Add(cand);
        }

        kept.Sort((a, b) => a.ContactSeconds.CompareTo(b.ContactSeconds));

        // 4. Suppress mid-rally follow-up shots (only applicable when an opponent is present on court).
        // In a two-player match, once a serve starts a rally, subsequent shots without an edit cut or long
        // dead-time gap (> 3.8 s) are rally groundstrokes/volleys/overheads, not new serves.
        var hasMultipleNearPoseServes = kept.Count(c => c.ServerEnd == DetectedCourtEnd.Near && c.HasPoseSupport) >= 3;
        var finalConfirmed = new List<ConfirmedServeCandidate>(kept.Count);
        foreach (var cand in kept)
        {
            if (isMatchOrTwoPlayer && finalConfirmed.Count > 0)
            {
                var prev = finalConfirmed[^1];
                var cutBetween = HasCutBetween(cuts, prev.ContactSeconds, cand.ContactSeconds);
                if (!cutBetween)
                {
                    var strongNewPointAfterMissedCut =
                        cand.ContactSeconds - prev.ContactSeconds >= 6.0 &&
                        cand.HasVisualContactKink &&
                        cand.VisualToAudioDeltaSeconds.HasValue &&
                        cand.Confidence >= 0.85;

                    if (!strongNewPointAfterMissedCut)
                    {
                        var gapFromPrev = cand.ContactSeconds - prev.ContactSeconds;
                        if (prev.HasFollowingRally &&
                            IsBridgedByRallyHits(prev.ContactSeconds, cand.ContactSeconds, allAudioOnsets, maxGapSeconds: 3.6, minSnr: 3.5))
                        {
                            finalizeTraces?.Add($"rally-drop {cand.ContactSeconds:F2}({cand.ServerEnd},c={cand.Confidence:F2}) after {prev.ContactSeconds:F2}(rally=True)");
                            continue;
                        }

                        // Even if a rally had only 1 detected return hit, another candidate < 5.5 s after a serve
                        // with no edit cut in a match is almost always a mid-rally shot (real match points take >= 7 s).
                        if (gapFromPrev < 5.5 &&
                            IsBridgedByRallyHits(prev.ContactSeconds, cand.ContactSeconds, allAudioOnsets, maxGapSeconds: 3.6, minSnr: 3.5))
                        {
                            finalizeTraces?.Add($"short-match-drop {cand.ContactSeconds:F2}({cand.ServerEnd},c={cand.Confidence:F2}) {gapFromPrev:F1}s after {prev.ContactSeconds:F2}");
                            continue;
                        }

                        if (cand.ServerEnd == DetectedCourtEnd.Far && !cand.HasPoseSupport &&
                            IsBridgedByRallyHits(prev.ContactSeconds, cand.ContactSeconds, allAudioOnsets, maxGapSeconds: 3.8, minSnr: 3.5))
                        {
                            finalizeTraces?.Add($"far-drop {cand.ContactSeconds:F2}(c={cand.Confidence:F2}) after {prev.ContactSeconds:F2}");
                            continue;
                        }
                    }
                }
            }
            else if (!isMatchOrTwoPlayer && hasMultipleNearPoseServes)
            {
                // Solo multi-serve near practice basket: reject pose-less far-end bounce/fence artifacts when no far player exists.
                if (cand.ServerEnd == DetectedCourtEnd.Far && !cand.HasPoseSupport)
                {
                    finalizeTraces?.Add($"solo-far-drop {cand.ContactSeconds:F2}(c={cand.Confidence:F2})");
                    continue;
                }
            }

            finalConfirmed.Add(cand);
        }

        // 5. Assign 1st vs 2nd serve: fault (no rally) followed by same end & same side of court = 2nd serve.
        var results = new List<ScoredServe>(finalConfirmed.Count);
        for (var i = 0; i < finalConfirmed.Count; i++)
        {
            var cur = finalConfirmed[i];
            var serveNum = DetectedServeNumber.First;

            if (i > 0)
            {
                var prev = finalConfirmed[i - 1];
                var prevNum = results[i - 1].ServeNumber;
                var sameEnd = cur.ServerEnd != DetectedCourtEnd.Unknown && cur.ServerEnd == prev.ServerEnd;
                var sameSide = cur.ServerXNorm.HasValue && prev.ServerXNorm.HasValue &&
                               Math.Abs(cur.ServerXNorm.Value - prev.ServerXNorm.Value) <= 0.14;

                if (prevNum == DetectedServeNumber.First && sameEnd && sameSide && !prev.HasFollowingRally)
                    serveNum = DetectedServeNumber.Second;
            }

            results.Add(new ScoredServe(
                StartSeconds: cur.StartSeconds,
                ContactSeconds: cur.ContactSeconds,
                EndSeconds: cur.EndSeconds,
                ServerEnd: cur.ServerEnd,
                ServeNumber: serveNum,
                Confidence: cur.Confidence));
        }

        return results;
    }

    private readonly record struct ArmPeak(
        double TimestampSeconds,
        double MaxRaise,
        double? PersonXNorm,
        double? PersonYNorm,
        double? ContactReachY,
        double? PersonCenterX);

    private readonly record struct BallLaunchEvent(
        double ContactSeconds,
        double ContactX,
        double ContactY,
        double InitialVxPxPerSec,
        double InitialVyPxPerSec,
        double EarlySpeedPxPerSec,
        double LateSpeedPxPerSec,
        double NetDyNorm,
        double LaunchScore,
        bool HasVerticalToss,
        bool HasBounceReversal,
        bool HasIncomingCrossCourtBall);

    private static double BackProjectNearContact(BallLaunchEvent ev, ArmPeak nearArmPeak, int frameWidth, int frameHeight)
    {
        var estimates = new List<double>(2);

        // Vertical back-projection: when first seen ball is already below overhead reach height and moving downward.
        if (nearArmPeak.ContactReachY.HasValue && ev.InitialVyPxPerSec > frameHeight * 0.15)
        {
            var dyBelowReach = ev.ContactY - nearArmPeak.ContactReachY.Value;
            if (dyBelowReach > frameHeight * 0.015)
            {
                var dtY = Math.Clamp(dyBelowReach / ev.InitialVyPxPerSec, 0.0, 0.18);
                estimates.Add(dtY);
            }
        }

        // Horizontal back-projection: when first seen ball has already moved away from server's center X.
        if (nearArmPeak.PersonCenterX.HasValue && Math.Abs(ev.InitialVxPxPerSec) > frameWidth * 0.08)
        {
            var dxAway = ev.ContactX - nearArmPeak.PersonCenterX.Value;
            if (dxAway * ev.InitialVxPxPerSec > 0 && Math.Abs(dxAway) > frameWidth * 0.01)
            {
                var dtX = Math.Clamp(dxAway / ev.InitialVxPxPerSec, 0.0, 0.18);
                estimates.Add(dtX);
            }
        }

        if (estimates.Count == 0)
            return ev.ContactSeconds;

        var dtBack = estimates.Count == 2 ? 0.5 * (estimates[0] + estimates[1]) : estimates[0];
        return Math.Max(0.0, ev.ContactSeconds - dtBack);
    }

    private static void AddArmRaisePeaks(
        List<(double T, double Raise, double Score)> series,
        double minRaise,
        DetectedCourtEnd hint,
        string tag,
        List<(double Time, DetectedCourtEnd Hint, double Score, string Tag, bool IsPose)> output)
    {
        for (var i = 0; i < series.Count; i++)
        {
            var cur = series[i];
            if (cur.Raise < minRaise)
                continue;

            // Local maximum over +-2 samples (+-0.4 s at 5 fps)
            var isPeak = true;
            for (var j = Math.Max(0, i - 2); j <= Math.Min(series.Count - 1, i + 2); j++)
            {
                if (j != i && series[j].Raise > cur.Raise)
                {
                    isPeak = false;
                    break;
                }
            }

            if (!isPeak)
                continue;

            var score = Math.Clamp(0.45 + cur.Raise * 1.2 + cur.Score * 0.2, 0.0, 1.0);
            output.Add((cur.T, hint, score, tag, true));
        }
    }

    private static ArmPeak FindBestArmRaiseInWindow(
        IReadOnlyList<FramePose> poses,
        double startSec,
        double endSec,
        int frameHeight,
        bool wantNear)
    {
        var bestRaise = -1.0;
        var bestT = double.NaN;
        double? bestXNorm = null;
        double? bestYNorm = null;
        double? bestReachY = null;
        double? bestCenterX = null;

        foreach (var fp in poses)
        {
            if (fp.TimestampSeconds < startSec || fp.TimestampSeconds > endSec)
                continue;

            foreach (var p in fp.People)
            {
                var cyNorm = p.CenterY / frameHeight;
                var hNorm = p.BoxHeight / frameHeight;
                var isNear = cyNorm >= 0.40 && hNorm >= 0.14;
                if (wantNear != isNear)
                    continue;
                if (!wantNear && (cyNorm < 0.12 || cyNorm >= 0.44))
                    continue;

                var raise = p.ArmRaiseRatio();
                if (!double.IsNaN(raise) && raise > bestRaise)
                {
                    bestRaise = raise;
                    bestT = fp.TimestampSeconds;
                    bestXNorm = p.CenterX / Math.Max(1, fp.FrameWidth);
                    bestYNorm = cyNorm;
                    bestCenterX = p.CenterX;

                    // Overhead racket contact sits above the head/box top (~0.25 * body height above BoxY or wrist).
                    var highestWrist = p.BoxY;
                    if (p.Keypoints.Count >= CocoKeypoint.Count)
                    {
                        var lw = p.Keypoints[CocoKeypoint.LeftWrist];
                        var rw = p.Keypoints[CocoKeypoint.RightWrist];
                        if (lw.Score >= 0.15 && lw.Y < highestWrist) highestWrist = lw.Y;
                        if (rw.Score >= 0.15 && rw.Y < highestWrist) highestWrist = rw.Y;
                    }
                    bestReachY = Math.Max(0.0, highestWrist - p.BoxHeight * 0.22);
                }
            }
        }

        return new ArmPeak(bestT, bestRaise, bestXNorm, bestYNorm, bestReachY, bestCenterX);
    }

    private static List<BallPoint> FilterBallOutliers(IReadOnlyList<BallPoint> raw, int w, int h)
    {
        if (raw.Count < 3)
            return [.. raw];

        var diag = Math.Sqrt((double)w * w + (double)h * h);
        var maxJumpPerSec = diag * 2.4;
        var kept = new List<BallPoint>(raw.Count);

        for (var i = 0; i < raw.Count; i++)
        {
            var cur = raw[i];
            var hasCloseNeighbor = false;

            for (var j = Math.Max(0, i - 3); j <= Math.Min(raw.Count - 1, i + 3); j++)
            {
                if (j == i) continue;
                var dt = Math.Abs(raw[j].TimestampSeconds - cur.TimestampSeconds);
                if (dt <= 0.001 || dt > 0.30) continue;
                var dist = double.Hypot(raw[j].X - cur.X, raw[j].Y - cur.Y);
                if (dist / dt <= maxJumpPerSec)
                {
                    hasCloseNeighbor = true;
                    break;
                }
            }

            if (hasCloseNeighbor)
                kept.Add(cur);
        }

        return kept;
    }

    private static BallLaunchEvent? FindBestServeLaunchInBallTrack(
        IReadOnlyList<BallPoint> balls,
        ServeCandidateWindow candidate,
        int w,
        int h,
        IReadOnlyList<FramePose> allPoses,
        IReadOnlyList<AudioOnset> allAudioOnsets)
    {
        var candidates = new List<(BallLaunchEvent Event, double RankScore, bool HasAudio, bool HasNearPose)>();
        var diag = Math.Sqrt((double)w * w + (double)h * h);

        for (var i = 0; i < balls.Count - 2; i++)
        {
            var startBall = balls[i];
            if (Math.Abs(startBall.TimestampSeconds - candidate.ApproxContactSeconds) > 1.45)
                continue;

            // Collect coherent pre-bounce post-contact flight points in [t0, t0 + 0.55 s].
            // Cap single-step distance and enforce consistent X direction so stray background blobs cannot be bridged.
            var post = new List<BallPoint> { startBall };
            var hasBounceReversal = false;
            var maxStepDistPx = diag * 0.125; // ~183 px at 720p; covers 130 mph serves while rejecting stray-blob teleports
            for (var j = i + 1; j < balls.Count; j++)
            {
                var pt = balls[j];
                if (pt.TimestampSeconds - startBall.TimestampSeconds > 0.55)
                    break;
                var prev = post[^1];
                var dt = pt.TimestampSeconds - prev.TimestampSeconds;
                if (dt <= 0.001 || dt > 0.25)
                    continue;

                var stepDx = pt.X - prev.X;
                var stepDy = pt.Y - prev.Y;
                var dist = double.Hypot(stepDx, stepDy);
                if (dist > maxStepDistPx || dist / dt > diag * 1.95)
                    continue;

                // Reject sudden horizontal backtracking (jumping to a stray blob off the flight line).
                if (post.Count >= 2)
                {
                    var establishedDx = prev.X - startBall.X;
                    if (Math.Abs(establishedDx) > w * 0.02 && stepDx * establishedDx < 0 && Math.Abs(stepDx) > w * 0.02)
                        continue;
                }

                // After >= 3 descending frames, an upward jump in Y indicates the court bounce.
                if (post.Count >= 3 && (prev.Y - startBall.Y) > h * 0.025 && stepDy < -3.0)
                {
                    hasBounceReversal = true;
                    break;
                }

                post.Add(pt);
            }

            if (post.Count < 3)
                continue;

            // Reject teleport-into-static-blob artifacts where a single huge jump dominates the entire track
            // (allow a fast 200+ km/h first step when the remaining track still covers real flight distance).
            var stepSpeeds = new double[post.Count - 1];
            var totalStepPath = 0.0;
            var maxStepDist = 0.0;
            var maxStepIdx = 0;
            for (var k = 1; k < post.Count; k++)
            {
                var sdt = Math.Max(0.015, post[k].TimestampSeconds - post[k - 1].TimestampSeconds);
                var sd = double.Hypot(post[k].X - post[k - 1].X, post[k].Y - post[k - 1].Y);
                stepSpeeds[k - 1] = sd / sdt;
                totalStepPath += sd;
                if (sd > maxStepDist)
                {
                    maxStepDist = sd;
                    maxStepIdx = k - 1;
                }
            }
            var restMaxSpeed = 0.0;
            for (var k = 1; k < stepSpeeds.Length; k++)
            {
                if (stepSpeeds[k] > restMaxSpeed)
                    restMaxSpeed = stepSpeeds[k];
            }
            if (stepSpeeds[0] > Math.Max(diag * 0.65, restMaxSpeed * 3.8))
                continue;
            var maxDominance = post.Count >= 4 ? 0.72 : 0.85;
            if (maxStepDist > diag * 0.08 && totalStepPath > 1.0)
            {
                if (maxStepIdx > 0 && maxStepDist > totalStepPath * maxDominance)
                    continue;
                if (maxStepIdx == 0 && totalStepPath - maxStepDist < diag * 0.025 && maxStepDist > totalStepPath * 0.78)
                    continue;
            }

            var flightDur = post[^1].TimestampSeconds - post[0].TimestampSeconds;
            if (flightDur < 0.08)
                continue;

            var netDx = post[^1].X - post[0].X;
            var netDy = post[^1].Y - post[0].Y;
            var netDist = double.Hypot(netDx, netDy);
            var pathLen = 0.0;
            for (var k = 1; k < post.Count; k++)
                pathLen += double.Hypot(post[k].X - post[k - 1].X, post[k].Y - post[k - 1].Y);

            var straightness = pathLen > 1.0 ? netDist / pathLen : 0.0;
            var avgSpeedNorm = (netDist / diag) / flightDur;
            var horizDispNorm = Math.Abs(netDx) / w;

            // Serve flight moves smoothly with net downward y in image coordinates (from overhead contact toward court).
            var minStraightness = post.Count == 3 ? 0.80 : 0.72;
            if (straightness < minStraightness || avgSpeedNorm < 0.11 || netDy < h * 0.022)
                continue;

            // Immediate post-contact velocity (first ~0.06–0.12 s) must show an actual launch, not still falling in toss.
            var immIdx = 1;
            while (immIdx + 1 < post.Count && post[immIdx].TimestampSeconds - startBall.TimestampSeconds < 0.06)
                immIdx++;
            var immDt = Math.Max(0.015, post[immIdx].TimestampSeconds - startBall.TimestampSeconds);
            var immVx = (post[immIdx].X - startBall.X) / immDt;
            var immVy = (post[immIdx].Y - startBall.Y) / immDt;
            var immVxNorm = immVx / w;
            var immVyNorm = immVy / h;
            var immSpeedNorm = double.Hypot(post[immIdx].X - startBall.X, post[immIdx].Y - startBall.Y) / (diag * immDt);

            // Early vs late pixel speed distinguishes receding (Near) vs approaching (Far) serves.
            var midIdx = Math.Max(1, post.Count / 2);
            var earlyDt = Math.Max(0.02, post[midIdx].TimestampSeconds - post[0].TimestampSeconds);
            var lateDt = Math.Max(0.02, post[^1].TimestampSeconds - post[midIdx].TimestampSeconds);
            var earlySpeed = double.Hypot(post[midIdx].X - post[0].X, post[midIdx].Y - post[0].Y) / earlyDt;
            var lateSpeed = double.Hypot(post[^1].X - post[midIdx].X, post[^1].Y - post[midIdx].Y) / lateDt;

            // Spatially-aligned local near-arm raise check (1.15 s look-behind handles tosses exiting top of frame;
            // X-proximity and upper-body Y guard prevent adjacent-court balls or low 2nd bounces from stealing pose).
            var localNearArm = FindBestArmRaiseInWindow(allPoses, startBall.TimestampSeconds - 1.15, startBall.TimestampSeconds + 0.30, h, wantNear: true);
            var nearAligned = localNearArm.MaxRaise >= 0.12 &&
                              (!localNearArm.PersonCenterX.HasValue || Math.Abs(startBall.X - localNearArm.PersonCenterX.Value) <= w * 0.24) &&
                              (!localNearArm.PersonYNorm.HasValue || startBall.Y / h < Math.Min(0.42, localNearArm.PersonYNorm.Value - 0.04));
            var hasLocalNearPose = nearAligned;

            // Allow up to -0.22 s audio look-behind because when a toss is unseen above frame, first ball detection
            // can appear 0.10-0.20 s after visual contact / racket pop.
            var hasNearbyAudio = allAudioOnsets.Any(o =>
                o.TimestampSeconds - startBall.TimestampSeconds is >= -0.22 and <= 0.34 && o.LocalSnr >= 3.5);
            var isAcceleratingFarDownT = lateSpeed > earlySpeed * 1.15 && netDy > h * 0.06 && !hasLocalNearPose;
            // A near down-the-T serve decelerates in image pixels as it flies away from the camera, whereas an
            // aborted toss dropping under gravity accelerates downward (lateSpeed > earlySpeed).
            var isRecedingNearDownT = hasLocalNearPose && post.Count >= 5 && earlySpeed > lateSpeed * 1.20 && netDy > h * 0.10;

            // Reject slow vertical free-fall (aborted toss dropping straight down), while keeping down-the-T serves.
            if (horizDispNorm < 0.018 && avgSpeedNorm < 0.35 && !hasNearbyAudio && !isAcceleratingFarDownT && !isRecedingNearDownT)
                continue;
            if (Math.Abs(immVxNorm) < 0.025 && immSpeedNorm < 0.28 && !hasNearbyAudio && !isAcceleratingFarDownT && !isRecedingNearDownT)
                continue;

            // Walk backward from startBall collecting ONLY continuous arriving points (dt <= 0.18 s, physical speed)
            // so earlier toss detections or stray blobs across a gap never masquerade as an incoming rally ball.
            var pre = new List<BallPoint>();
            var prevPre = startBall;
            for (var j = i - 1; j >= 0; j--)
            {
                var pt = balls[j];
                if (startBall.TimestampSeconds - pt.TimestampSeconds > 0.65)
                    break;
                var stepDt = prevPre.TimestampSeconds - pt.TimestampSeconds;
                if (stepDt < 0.015)
                    continue;
                if (stepDt > 0.18)
                    break;
                var stepDist = double.Hypot(prevPre.X - pt.X, prevPre.Y - pt.Y);
                if (stepDist > maxStepDistPx || stepDist / stepDt > diag * 1.95)
                    break;

                pre.Add(pt);
                prevPre = pt;
            }

            var hasVerticalToss = false;
            var hasIncomingCrossCourt = false;
            if (pre.Count >= 2)
            {
                var maxPreXDev = pre.Max(p => Math.Abs(p.X - startBall.X)) / w;
                var preNetDx = Math.Abs(startBall.X - pre[^1].X) / w;
                var preDur = Math.Max(0.04, startBall.TimestampSeconds - pre[^1].TimestampSeconds);
                var preHorizSpeed = preNetDx / preDur;

                var preImmDt = Math.Max(0.015, startBall.TimestampSeconds - pre[0].TimestampSeconds);
                var preImmVyNorm = (startBall.Y - pre[0].Y) / (h * preImmDt);

                var sharpKink = Math.Abs(immVxNorm) > preHorizSpeed * 2.0 + 0.07 ||
                                immVyNorm > Math.Abs(preImmVyNorm) * 1.8 + 0.30;
                if (maxPreXDev <= 0.045 && sharpKink)
                {
                    hasVerticalToss = true;
                }
                else if (pre.Count >= 3 && preNetDx > 0.085 && maxPreXDev > 0.055)
                {
                    // Continuous multi-frame incoming track crossing horizontally into contact = rally shot.
                    hasIncomingCrossCourt = true;
                }
            }

            // Avoid picking a mid-flight continuation frame when the previous frame is part of the same smooth flight
            // (allow accelerating speedRatio up to 2.6 for approaching far-end serves).
            var isMidFlightContinuation = false;
            if (i > 0)
            {
                var prevPt = balls[i - 1];
                var dtPrev = startBall.TimestampSeconds - prevPt.TimestampSeconds;
                if (dtPrev > 0.001 && dtPrev <= 0.18)
                {
                    var vxPrev = (startBall.X - prevPt.X) / dtPrev;
                    var vyPrev = (startBall.Y - prevPt.Y) / dtPrev;
                    var spPrev = double.Hypot(vxPrev, vyPrev);
                    var spPost = double.Hypot(immVx, immVy);
                    if (spPrev > diag * 0.09 && spPost > 1.0)
                    {
                        var cosAngle = (vxPrev * immVx + vyPrev * immVy) / (spPrev * spPost);
                        var speedRatio = spPost / spPrev;
                        if (cosAngle > 0.84 && speedRatio > 0.40 && speedRatio < 2.60)
                            isMidFlightContinuation = true;
                    }
                }
            }

            if (isMidFlightContinuation)
                continue;

            var launchScore = 0.0;
            launchScore += Math.Min(0.40, straightness * 0.40);
            launchScore += Math.Min(0.30, avgSpeedNorm * 0.60);
            if (hasVerticalToss) launchScore += 0.28;
            if (hasBounceReversal) launchScore += 0.12;
            if (hasIncomingCrossCourt) launchScore -= 0.30;
            if (hasLocalNearPose) launchScore += 0.15;
            if (hasNearbyAudio) launchScore += 0.15;

            // Unclamped rank score prioritizes spatially-aligned near-serve pose and audio so previous-serve
            // fence/bounce artifacts near the window boundary cannot outrank the actual serve launch.
            var rankScore = launchScore + (hasNearbyAudio ? 0.30 : 0.0) + (hasLocalNearPose ? 0.45 : 0.0);

            var ev = new BallLaunchEvent(
                ContactSeconds: startBall.TimestampSeconds,
                ContactX: startBall.X,
                ContactY: startBall.Y,
                InitialVxPxPerSec: immVx,
                InitialVyPxPerSec: immVy,
                EarlySpeedPxPerSec: earlySpeed,
                LateSpeedPxPerSec: lateSpeed,
                NetDyNorm: netDy / h,
                LaunchScore: Math.Clamp(launchScore, 0.0, 1.0),
                HasVerticalToss: hasVerticalToss,
                HasBounceReversal: hasBounceReversal,
                HasIncomingCrossCourtBall: hasIncomingCrossCourt);

            candidates.Add((ev, rankScore, hasNearbyAudio, hasLocalNearPose));
        }

        if (candidates.Count == 0)
            return null;

        // Pick highest-ranking launch, then prefer an earlier launch in [best.t - 1.05, best.t - 0.25]
        // when it represents the actual serve preceding a later bounce/return/fence drop.
        // Never let an audio-less pre-serve glitch steal from a pose+audio-confirmed serve.
        var best = candidates.OrderByDescending(c => c.RankScore).First();
        var earlierServe = candidates
            .Where(c => c.Event.ContactSeconds >= best.Event.ContactSeconds - 1.05 &&
                        c.Event.ContactSeconds <= best.Event.ContactSeconds - 0.25 &&
                        c.RankScore >= best.RankScore - 0.30 &&
                        (!best.HasNearPose || c.HasNearPose) &&
                        (c.HasAudio || !best.HasAudio || (c.HasNearPose && !best.HasNearPose)))
            .OrderBy(c => c.Event.ContactSeconds)
            .FirstOrDefault();

        return earlierServe.Event.LaunchScore > 0 ? earlierServe.Event : best.Event;
    }

    private static DetectedCourtEnd ClassifyServerEnd(
        BallLaunchEvent ev,
        ArmPeak nearArmPeak,
        ArmPeak farArmPeak,
        int frameWidth,
        int frameHeight)
    {
        var nearVotes = 0.0;
        var farVotes = 0.0;

        if (nearArmPeak.MaxRaise >= 0.12)
            nearVotes += 2.0;
        else if (nearArmPeak.MaxRaise <= 0.05 && nearArmPeak.PersonYNorm.HasValue)
            farVotes += 1.2;

        if (farArmPeak.MaxRaise >= 0.10)
            farVotes += 1.5;

        var speedRatio = ev.EarlySpeedPxPerSec > 1.0 ? ev.LateSpeedPxPerSec / ev.EarlySpeedPxPerSec : 1.0;
        if (speedRatio < 0.85)
            nearVotes += 1.2;
        else if (speedRatio > 1.15)
            farVotes += 1.5;

        var diag = Math.Sqrt((double)frameWidth * frameWidth + (double)frameHeight * frameHeight);
        var earlyNorm = ev.EarlySpeedPxPerSec / diag;
        if (earlyNorm >= 0.45)
            nearVotes += 1.0;
        else if (earlyNorm <= 0.25)
            farVotes += 1.0;

        var contactYNorm = ev.ContactY / frameHeight;
        if (contactYNorm < 0.25)
            nearVotes += 0.8;
        else if (contactYNorm >= 0.28 && contactYNorm <= 0.45)
            farVotes += 0.6;

        if (nearVotes > farVotes + 0.3) return DetectedCourtEnd.Near;
        if (farVotes > nearVotes + 0.3) return DetectedCourtEnd.Far;
        return nearVotes >= farVotes ? DetectedCourtEnd.Near : DetectedCourtEnd.Far;
    }

    private static bool DetectFollowingRally(
        double contactSec,
        double cutAfterSec,
        IReadOnlyList<AudioOnset> allAudioOnsets,
        IReadOnlyList<BallPoint> windowBalls,
        int frameHeight)
    {
        // A returned serve in a match produces a return hit (+0.75..+2.05 s) AND continuation hits (+1.85..+3.30 s).
        // Keeping upper bound <= 3.30 s ensures a next practice serve (~3.8-4.5 s later) is never counted as a rally.
        var maxRallyCheck = Math.Min(cutAfterSec - 0.10, contactSec + 3.30);
        var returnHits = 0;
        var followUpHits = 0;

        foreach (var o in allAudioOnsets)
        {
            if (o.TimestampSeconds <= contactSec + 0.75) continue;
            if (o.TimestampSeconds >= maxRallyCheck) break;
            if (o.LocalSnr < 3.8) continue;

            if (o.TimestampSeconds <= contactSec + 2.05)
                returnHits++;
            else
                followUpHits++;
        }

        if (returnHits >= 1 && (returnHits + followUpHits) >= 2)
            return true;

        // Also detect a strong return ball flying back up across the court (> 20% frame height upward after +0.90 s).
        var lateBalls = windowBalls.Where(b => b.TimestampSeconds >= contactSec + 0.90).ToList();
        if (lateBalls.Count >= 4)
        {
            var dyUp = lateBalls[0].Y - lateBalls[^1].Y;
            if (dyUp > frameHeight * 0.20 && returnHits >= 1)
                return true;
        }

        return false;
    }

    private static bool IsBridgedByRallyHits(
        double prevServeSec,
        double candSec,
        IReadOnlyList<AudioOnset> allAudioOnsets,
        double maxGapSeconds = 2.05,
        double minSnr = 4.2)
    {
        // A continuous rally has strong hits spaced by <= maxGapSeconds with no pre-serve silent reset pause.
        var lastT = prevServeSec;
        foreach (var o in allAudioOnsets)
        {
            if (o.TimestampSeconds <= prevServeSec + 0.4) continue;
            if (o.TimestampSeconds > candSec + 0.25) break;
            if (o.LocalSnr < minSnr) continue;
            if (o.TimestampSeconds - lastT > maxGapSeconds)
                return false;
            lastT = o.TimestampSeconds;
        }

        return candSec - lastT <= maxGapSeconds;
    }

    private static double FindLastCutBefore(IReadOnlyList<EditCut> cuts, double t)
    {
        var last = 0.0;
        for (var i = 0; i < cuts.Count; i++)
        {
            if (cuts[i].TimestampSeconds <= t)
                last = cuts[i].TimestampSeconds;
            else
                break;
        }
        return last;
    }

    private static double FindNextCutAfter(IReadOnlyList<EditCut> cuts, double t, double durationSeconds)
    {
        for (var i = 0; i < cuts.Count; i++)
        {
            if (cuts[i].TimestampSeconds > t)
                return cuts[i].TimestampSeconds;
        }
        return durationSeconds;
    }

    private static bool HasCutBetween(IReadOnlyList<EditCut> cuts, double a, double b)
    {
        for (var i = 0; i < cuts.Count; i++)
        {
            var t = cuts[i].TimestampSeconds;
            if (t > a && t <= b)
                return true;
        }
        return false;
    }
}
