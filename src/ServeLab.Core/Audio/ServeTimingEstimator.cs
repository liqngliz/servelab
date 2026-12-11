using ServeLab.Core.Calibration;
using ServeLab.Core.Detection;
using ServeLab.Core.Physics;
using ServeLab.Core.Tracking;

namespace ServeLab.Core.Audio;

public sealed record SessionTimingSample(
    double VisualContactSeconds,
    double RawAudioContactSeconds,
    double SoundTravelContactSeconds,
    double LocalSnr,
    bool HasTightBracket = true)
{
    /// <summary>
    /// Implied per-video A/V offset (audio timestamp minus visual timestamp after speed-of-sound removal).
    /// Positive means audio timestamps lag video timestamps.
    /// </summary>
    public double ImpliedAvOffsetSeconds =>
        (RawAudioContactSeconds - SoundTravelContactSeconds) - VisualContactSeconds;
}

public sealed record SessionAvOffsetResult(
    double OffsetSeconds,
    double MadSeconds,
    int InlierCount,
    int TotalSamples,
    bool IsReliable);

public sealed record ServeTimingResult(
    double ContactSeconds,
    double ContactSigmaSeconds,
    bool AudioContactAccepted,
    double? RawAudioContactSeconds,
    double? ContactAudioSnr,
    double? BounceSeconds,
    double? BounceSigmaSeconds,
    bool AudioBounceAccepted,
    double? RawAudioBounceSeconds,
    double? BounceAudioSnr,
    double? FlightTimeSeconds,
    double? FlightTimeSigmaSeconds,
    double SoundTravelContactSeconds,
    double SoundTravelBounceSeconds,
    double AppliedAvOffsetSeconds,
    string ContactStatusReason,
    string BounceStatusReason);

/// <summary>
/// Frames-first, gated audio hit & bounce timing with 343 m/s speed-of-sound correction
/// and per-session A/V sync offset estimation (HANDOFF.md section 3 step 7).
/// </summary>
public static class ServeTimingEstimator
{
    public const double SpeedOfSoundMps = 343.0;

    /// <summary>
    /// High-precision (~2 ms) transient onset detector for racket pops (900-4500 Hz)
    /// and court bounce thuds (200-2500 Hz), locating the rising leading edge of each transient.
    /// </summary>
    public static IReadOnlyList<AudioOnset> DetectPrecisionOnsets(
        ReadOnlySpan<float> samples,
        int sampleRateHz,
        int channels = 1,
        double lowCutHz = 900.0,
        double highCutHz = 4500.0,
        double minLocalSnr = 3.0,
        double minRiseRatio = 1.8,
        double refractorySeconds = 0.12)
    {
        if (samples.Length == 0 || sampleRateHz <= 0 || channels <= 0)
            return [];

        var filtered = AudioOnsetDetector.ApplyBandPassMono(samples, sampleRateHz, channels, lowCutHz, highCutHz);
        var hopSamples = Math.Max(1, (int)Math.Round(sampleRateHz * 0.002));  // 2 ms hop
        var winSamples = Math.Max(hopSamples, (int)Math.Round(sampleRateHz * 0.008)); // 8 ms window
        if (filtered.Length < winSamples + hopSamples * 5)
            return [];

        var numHops = (filtered.Length - winSamples) / hopSamples + 1;

        // Prefix sums of squared signal give O(N) sliding RMS regardless of window size.
        var prefixSq = new double[filtered.Length + 1];
        for (var i = 0; i < filtered.Length; i++)
        {
            double v = filtered[i];
            prefixSq[i + 1] = prefixSq[i] + v * v;
        }

        var rms = new double[numHops];
        var invWin = 1.0 / winSamples;
        for (var h = 0; h < numHops; h++)
        {
            var start = h * hopSamples;
            rms[h] = Math.Sqrt(Math.Max(0.0, (prefixSq[start + winSamples] - prefixSq[start]) * invWin));
        }

        var sortedGlobal = (double[])rms.Clone();
        Array.Sort(sortedGlobal);
        var globalFloor = Math.Max(sortedGlobal[Math.Clamp((int)(numHops * 0.25), 0, numHops - 1)], 1e-5);
        var globalMedian = Math.Max(sortedGlobal[numHops / 2], 1e-5);

        var hopSec = (double)hopSamples / sampleRateHz;
        var peakRad = Math.Max(2, (int)Math.Round(0.014 / hopSec));      // local max over +-14 ms
        var preOffset = Math.Max(2, (int)Math.Round(0.012 / hopSec));    // pre-transient level 12-20 ms earlier
        var excludeRad = Math.Max(4, (int)Math.Round(0.030 / hopSec));   // exclude +-30 ms around peak from local floor
        var halfBg = Math.Max(20, (int)Math.Round(0.35 / hopSec));       // +-0.35 s local background median
        var scratch = new double[halfBg * 2 + 1];
        var candidates = new List<AudioOnset>();

        for (var h = peakRad; h < numHops - peakRad; h++)
        {
            var cur = rms[h];
            if (cur < globalFloor * minLocalSnr || cur < globalMedian * 1.8)
                continue;

            var isPeak = true;
            for (var k = -peakRad; k <= peakRad; k++)
            {
                if (k != 0 && rms[h + k] > cur)
                {
                    isPeak = false;
                    break;
                }
            }
            if (!isPeak)
                continue;

            var preLo = Math.Max(0, h - preOffset - 3);
            var preHi = Math.Max(0, h - preOffset);
            var preEnergy = double.PositiveInfinity;
            for (var j = preLo; j <= preHi; j++)
            {
                if (rms[j] < preEnergy)
                    preEnergy = rms[j];
            }
            preEnergy = Math.Max(preEnergy, globalFloor);
            var rise = cur / preEnergy;
            if (rise < minRiseRatio)
                continue;

            var count = 0;
            var bgLo = Math.Max(0, h - halfBg);
            var bgHi = Math.Min(numHops - 1, h + halfBg);
            for (var j = bgLo; j <= bgHi; j++)
            {
                if (Math.Abs(j - h) <= excludeRad) continue;
                scratch[count++] = rms[j];
            }
            if (count == 0) continue;
            Array.Sort(scratch, 0, count);
            var localMed = Math.Max(scratch[count / 2], globalFloor);
            var snr = cur / localMed;
            if (snr < minLocalSnr)
                continue;

            // Walk backward up to 14 ms from peak to the 35% rising edge (true impact onset, not tail center).
            var edgeThresh = Math.Max(localMed * 1.5, cur * 0.35);
            var edgeH = h;
            var minEdgeH = Math.Max(0, h - peakRad);
            while (edgeH > minEdgeH && rms[edgeH - 1] >= edgeThresh)
                edgeH--;

            var ts = (edgeH * hopSamples + winSamples * 0.25) / sampleRateHz;
            candidates.Add(new AudioOnset(ts, cur, snr, rise));
        }

        // Non-maximum suppression within refractory window (keep highest PeakRms).
        candidates.Sort((a, b) => b.PeakRms.CompareTo(a.PeakRms));
        var kept = new List<AudioOnset>();
        foreach (var cand in candidates)
        {
            var clash = false;
            foreach (var k in kept)
            {
                if (Math.Abs(k.TimestampSeconds - cand.TimestampSeconds) < refractorySeconds)
                {
                    clash = true;
                    break;
                }
            }
            if (!clash)
                kept.Add(cand);
        }

        kept.Sort((a, b) => a.TimestampSeconds.CompareTo(b.TimestampSeconds));
        return kept;
    }

    public static IReadOnlyList<AudioOnset> DetectContactOnsets(
        ReadOnlySpan<float> samples,
        int sampleRateHz,
        int channels = 1) =>
        DetectPrecisionOnsets(samples, sampleRateHz, channels, lowCutHz: 900.0, highCutHz: 4500.0, minLocalSnr: 3.2, minRiseRatio: 1.8, refractorySeconds: 0.12);

    public static IReadOnlyList<AudioOnset> DetectBounceOnsets(
        ReadOnlySpan<float> samples,
        int sampleRateHz,
        int channels = 1) =>
        DetectPrecisionOnsets(samples, sampleRateHz, channels, lowCutHz: 200.0, highCutHz: 2500.0, minLocalSnr: 2.6, minRiseRatio: 1.6, refractorySeconds: 0.12);

    public static double ComputeSoundTravelSeconds(CameraModel? camera, Vec3? eventWorld)
    {
        if (camera is null || eventWorld is not { } p)
            return 0.0;

        var dist = (p - camera.Position).Length();
        if (!double.IsFinite(dist) || dist <= 0.0)
            return 0.0;

        return Math.Clamp(dist / SpeedOfSoundMps, 0.0, 0.25);
    }

    /// <summary>
    /// Extracts a candidate sample for session-level A/V sync offset estimation from a serve
    /// with a clean visual contact bracket and a single unambiguous high-SNR racket pop.
    /// </summary>
    public static SessionTimingSample? CollectSessionTimingSample(
        IReadOnlyList<AudioOnset> contactOnsets,
        TrackedServeTrajectory trajectory,
        ServerContactPrior? posePrior,
        DetectedCourtEnd serverEnd,
        CameraModel? camera)
    {
        if (contactOnsets.Count == 0 || trajectory.FlightPoints.Count < 3)
            return null;

        var contactWorld = ResolveContactWorld(posePrior, serverEnd);
        var soundTravel = ComputeSoundTravelSeconds(camera, contactWorld);

        // Search +-0.14 s around expected acoustic arrival (allows uncalibrated mux offset up to +-120 ms).
        var expectedRaw = trajectory.VisualContactSeconds + soundTravel;
        var bracketHalf = trajectory.LastTossSeconds.HasValue ? 0.13 : 0.15;
        var match = FindStrictSingleOnset(contactOnsets, expectedRaw - bracketHalf, expectedRaw + bracketHalf, minSnr: 4.2);
        if (match.Onset is not { } o)
            return null;

        var hasTight = trajectory.LastTossSeconds.HasValue
            && trajectory.FirstFlightSeconds.HasValue
            && trajectory.FirstFlightSeconds.Value - trajectory.LastTossSeconds.Value is > 0.0 and <= 0.12;

        return new SessionTimingSample(
            VisualContactSeconds: trajectory.VisualContactSeconds,
            RawAudioContactSeconds: o.TimestampSeconds,
            SoundTravelContactSeconds: soundTravel,
            LocalSnr: o.LocalSnr,
            HasTightBracket: hasTight);
    }

    /// <summary>
    /// Robust median + MAD estimation of the constant per-video A/V sync offset across multiple serves.
    /// </summary>
    public static SessionAvOffsetResult EstimateSessionAvOffset(IReadOnlyList<SessionTimingSample> samples)
    {
        if (samples.Count == 0)
            return new SessionAvOffsetResult(0.0, double.NaN, 0, 0, false);

        // HANDOFF.md step 7: estimate once per video from the serves where frames and sound agree best.
        // Prefer serves with a tight toss+flight visual contact bracket when >= 3 exist.
        var tight = samples.Where(s => s.HasTightBracket).ToList();
        var active = tight.Count >= 3 ? tight : samples;

        var deltas = active.Select(s => s.ImpliedAvOffsetSeconds).OrderBy(v => v).ToArray();
        var med = MedianSorted(deltas);
        var absDevs = deltas.Select(d => Math.Abs(d - med)).OrderBy(v => v).ToArray();
        var mad = 1.4826 * MedianSorted(absDevs);

        var tol = Math.Max(0.035, 3.0 * mad);
        var inliers = deltas.Where(d => Math.Abs(d - med) <= tol).ToArray();
        var finalMed = inliers.Length > 0 ? MedianSorted(inliers) : med;

        var reliable = inliers.Length >= 3 && mad <= 0.010 && Math.Abs(finalMed) <= 0.16;
        return new SessionAvOffsetResult(
            OffsetSeconds: reliable ? finalMed : 0.0,
            MadSeconds: mad,
            InlierCount: inliers.Length,
            TotalSamples: active.Count,
            IsReliable: reliable);
    }

    /// <summary>
    /// Refines contact and bounce timestamps using visual brackets first and accepting audio onsets
    /// only when all 4 HANDOFF.md step 7 gates pass (single spike, SNR, inside frame bracket, session-consistent).
    /// </summary>
    public static ServeTimingResult RefineServeTiming(
        IReadOnlyList<AudioOnset> contactOnsets,
        IReadOnlyList<AudioOnset> bounceOnsets,
        TrackedServeTrajectory trajectory,
        ServerContactPrior? posePrior,
        DetectedCourtEnd serverEnd,
        CameraModel? camera,
        SessionAvOffsetResult? sessionAvOffset = null)
    {
        var appliedAvOffset = sessionAvOffset is { IsReliable: true } ? sessionAvOffset.OffsetSeconds : 0.0;
        var hasReliableSession = sessionAvOffset is { IsReliable: true };

        var contactWorld = ResolveContactWorld(posePrior, serverEnd);
        var soundTravelContact = ComputeSoundTravelSeconds(camera, contactWorld);
        var soundTravelBounce = ComputeSoundTravelSeconds(camera, trajectory.BounceWorldOnGround);

        // --- 1. Contact timing (frames first, gated audio pop second) ---
        var hasTightTossBracket = trajectory.LastTossSeconds.HasValue
            && trajectory.FirstFlightSeconds.HasValue
            && trajectory.FirstFlightSeconds.Value - trajectory.LastTossSeconds.Value is > 0.0 and <= 0.18;

        var contactBracketPad = hasReliableSession ? 0.022 : 0.045;
        var cLo = hasTightTossBracket
            ? trajectory.LastTossSeconds!.Value - contactBracketPad
            : trajectory.VisualContactSeconds - (hasReliableSession ? 0.055 : 0.075);
        var cHi = hasTightTossBracket
            ? trajectory.FirstFlightSeconds!.Value + contactBracketPad
            : (trajectory.FirstFlightSeconds ?? trajectory.VisualContactSeconds) + contactBracketPad;

        var contactVisSigma = hasTightTossBracket
            ? Math.Max(0.010, 0.35 * (trajectory.FirstFlightSeconds!.Value - trajectory.LastTossSeconds!.Value))
            : 0.032;

        var contactCheck = MatchGatedAudioEvent(
            contactOnsets,
            cLo,
            cHi,
            trajectory.VisualContactSeconds,
            soundTravelContact,
            appliedAvOffset,
            minSnr: 4.0,
            sessionAvOffset: sessionAvOffset,
            forbiddenTimeSeconds: null);

        var audioContactSigma = hasReliableSession
            ? Math.Max(0.005, sessionAvOffset!.MadSeconds * 0.5)
            : 0.014;
        var finalContact = contactCheck.Accepted ? contactCheck.CorrectedSeconds : trajectory.VisualContactSeconds;
        var contactSigma = contactCheck.Accepted
            ? audioContactSigma
            : contactVisSigma;

        // --- 2. Bounce timing (frames first, gated audio thud second) ---
        double? finalBounce = trajectory.VisualBounceSeconds;
        double? bounceSigma = null;
        var bounceAccepted = false;
        double? rawBounceAudio = null;
        double? bounceSnr = null;
        var bounceReason = "no-visual-bounce";

        if (trajectory.VisualBounceSeconds is { } visBounce)
        {
            var hasTightBounceBracket = trajectory.LastPreBounceSeconds.HasValue
                && trajectory.FirstPostBounceSeconds.HasValue
                && trajectory.FirstPostBounceSeconds.Value - trajectory.LastPreBounceSeconds.Value is > 0.0 and <= 0.16;

            var bouncePad = hasReliableSession ? 0.010 : 0.030;
            var bLo = hasTightBounceBracket
                ? trajectory.LastPreBounceSeconds!.Value - bouncePad
                : visBounce - 0.045;
            var bHi = hasTightBounceBracket
                ? trajectory.FirstPostBounceSeconds!.Value + bouncePad
                : visBounce + 0.045;

            // Bounce cannot physically happen less than 0.18 s after contact.
            bLo = Math.Max(bLo, finalContact + 0.18);

            var bounceVisSigma = hasTightBounceBracket
                ? Math.Max(0.010, 0.35 * (trajectory.FirstPostBounceSeconds!.Value - trajectory.LastPreBounceSeconds!.Value))
                : 0.025;

            if (bHi > bLo)
            {
                var bounceCheck = MatchGatedAudioEvent(
                    bounceOnsets,
                    bLo,
                    bHi,
                    visBounce,
                    soundTravelBounce,
                    appliedAvOffset,
                    minSnr: 3.0,
                    sessionAvOffset: sessionAvOffset,
                    forbiddenTimeSeconds: contactCheck.Accepted ? contactCheck.CorrectedSeconds : null);

                bounceAccepted = bounceCheck.Accepted;
                rawBounceAudio = bounceCheck.RawAudioSeconds;
                bounceSnr = bounceCheck.Snr;
                bounceReason = bounceCheck.Reason;
                finalBounce = bounceCheck.Accepted ? bounceCheck.CorrectedSeconds : visBounce;
                bounceSigma = bounceCheck.Accepted
                    ? audioContactSigma
                    : bounceVisSigma;
            }
            else
            {
                bounceSigma = bounceVisSigma;
                bounceReason = "bracket-before-contact";
            }
        }

        double? flightTime = finalBounce.HasValue ? finalBounce.Value - finalContact : null;
        double? flightSigma = null;
        if (flightTime.HasValue && bounceSigma.HasValue)
        {
            // When BOTH contact and bounce audio are accepted, constant A/V sync offset cancels out completely!
            flightSigma = contactCheck.Accepted && bounceAccepted
                ? 0.005
                : double.Hypot(contactSigma, bounceSigma.Value);
        }

        return new ServeTimingResult(
            ContactSeconds: finalContact,
            ContactSigmaSeconds: contactSigma,
            AudioContactAccepted: contactCheck.Accepted,
            RawAudioContactSeconds: contactCheck.RawAudioSeconds,
            ContactAudioSnr: contactCheck.Snr,
            BounceSeconds: finalBounce,
            BounceSigmaSeconds: bounceSigma,
            AudioBounceAccepted: bounceAccepted,
            RawAudioBounceSeconds: rawBounceAudio,
            BounceAudioSnr: bounceSnr,
            FlightTimeSeconds: flightTime,
            FlightTimeSigmaSeconds: flightSigma,
            SoundTravelContactSeconds: soundTravelContact,
            SoundTravelBounceSeconds: soundTravelBounce,
            AppliedAvOffsetSeconds: appliedAvOffset,
            ContactStatusReason: contactCheck.Reason,
            BounceStatusReason: bounceReason);
    }

    private readonly record struct GateResult(
        bool Accepted,
        double CorrectedSeconds,
        double? RawAudioSeconds,
        double? Snr,
        string Reason);

    private static GateResult MatchGatedAudioEvent(
        IReadOnlyList<AudioOnset> onsets,
        double bracketLo,
        double bracketHi,
        double visualEstimate,
        double soundTravelSeconds,
        double appliedAvOffsetSeconds,
        double minSnr,
        SessionAvOffsetResult? sessionAvOffset,
        double? forbiddenTimeSeconds)
    {
        if (onsets.Count == 0)
            return new GateResult(false, visualEstimate, null, null, "no-audio");

        var totalShift = soundTravelSeconds + appliedAvOffsetSeconds;
        var rawLo = bracketLo + totalShift;
        var rawHi = bracketHi + totalShift;

        var single = FindStrictSingleOnset(onsets, rawLo, rawHi, minSnr);
        if (single.Onset is not { } onset)
            return new GateResult(false, visualEstimate, null, null, single.Reason);

        var corrected = onset.TimestampSeconds - totalShift;

        // Guard against contact pop leaking into the bounce band.
        if (forbiddenTimeSeconds.HasValue && Math.Abs(corrected - forbiddenTimeSeconds.Value) < 0.045)
            return new GateResult(false, visualEstimate, onset.TimestampSeconds, onset.LocalSnr, "contact-leak");

        // Gate 3: Strictly inside visual frame bracket after speed-of-sound + A/V offset correction.
        if (corrected < bracketLo || corrected > bracketHi)
            return new GateResult(false, visualEstimate, onset.TimestampSeconds, onset.LocalSnr, "outside-bracket");

        // Gate 4: Consistent with session A/V offset; if a multi-serve session failed A/V sync calibration,
        // reject audio timestamps rather than tightening sigma with an uncalibrated mux offset.
        if (sessionAvOffset is { TotalSamples: >= 3, IsReliable: false })
            return new GateResult(false, visualEstimate, onset.TimestampSeconds, onset.LocalSnr, "session-unreliable");

        if (sessionAvOffset is { IsReliable: true })
        {
            var maxSessionDiscrepancy = Math.Min(0.042, Math.Max(0.028, 2.5 * sessionAvOffset.MadSeconds));
            if (Math.Abs(corrected - visualEstimate) > maxSessionDiscrepancy)
                return new GateResult(false, visualEstimate, onset.TimestampSeconds, onset.LocalSnr, "session-inconsistent");
        }

        return new GateResult(true, corrected, onset.TimestampSeconds, onset.LocalSnr, "accepted");
    }

    private static (AudioOnset? Onset, string Reason) FindStrictSingleOnset(
        IReadOnlyList<AudioOnset> onsets,
        double rawLo,
        double rawHi,
        double minSnr)
    {
        AudioOnset? strong = null;
        var strongCount = 0;
        var competingCount = 0;
        var competingFloor = minSnr * 0.72;

        foreach (var o in onsets)
        {
            if (o.TimestampSeconds < rawLo || o.TimestampSeconds > rawHi)
                continue;

            if (o.LocalSnr >= minSnr)
            {
                strongCount++;
                if (strong is null || o.PeakRms > strong.Value.PeakRms)
                    strong = o;
            }
            else if (o.LocalSnr >= competingFloor)
            {
                competingCount++;
            }
        }

        if (strongCount == 0)
            return (null, "none-in-bracket");
        if (strongCount > 1 || competingCount > 0)
            return (null, $"ambiguous({strongCount}+{competingCount})");
        return (strong, "ok");
    }

    private static Vec3 ResolveContactWorld(ServerContactPrior? posePrior, DetectedCourtEnd serverEnd)
    {
        if (posePrior is not null)
            return posePrior.EstimatedContactWorld;

        return serverEnd == DetectedCourtEnd.Far
            ? new Vec3(CourtGeometry.XFarBaseline, 0.0, ServerPoseEstimator.DefaultContactHeightM)
            : new Vec3(0.0, 0.0, ServerPoseEstimator.DefaultContactHeightM);
    }

    private static double MedianSorted(double[] sorted)
    {
        if (sorted.Length == 0) return double.NaN;
        return sorted.Length % 2 == 1
            ? sorted[sorted.Length / 2]
            : 0.5 * (sorted[sorted.Length / 2 - 1] + sorted[sorted.Length / 2]);
    }
}
