namespace ServeLab.Core.Audio;

public readonly record struct AudioOnset(
    double TimestampSeconds,
    double PeakRms,
    double LocalSnr,
    double RiseRatio);

/// <summary>
/// Pure C# band-pass + local-SNR onset detector for tennis racket and bounce transients
/// (HANDOFF.md section 3 steps 3 & 7).
/// </summary>
public static class AudioOnsetDetector
{
    public static IReadOnlyList<AudioOnset> DetectOnsets(
        ReadOnlySpan<float> samples,
        int sampleRateHz,
        int channels = 1,
        double lowCutHz = 900.0,
        double highCutHz = 4500.0,
        double minLocalSnr = 3.5,
        double minRiseRatio = 2.0,
        double refractorySeconds = 0.25)
    {
        if (samples.Length == 0 || sampleRateHz <= 0 || channels <= 0)
            return [];

        var frameCount = samples.Length / channels;
        if (frameCount < sampleRateHz / 20)
            return [];

        var hopSamples = Math.Max(1, (int)Math.Round(sampleRateHz * 0.010));   // 10 ms hop
        var winSamples = Math.Max(hopSamples, (int)Math.Round(sampleRateHz * 0.020)); // 20 ms window

        var filtered = ApplyBandPassMono(samples, sampleRateHz, channels, lowCutHz, highCutHz);
        if (filtered.Length < winSamples)
            return [];

        var numHops = (filtered.Length - winSamples) / hopSamples + 1;
        if (numHops < 5)
            return [];

        var rms = new double[numHops];
        for (var h = 0; h < numHops; h++)
        {
            var start = h * hopSamples;
            var sumSq = 0.0;
            for (var k = 0; k < winSamples; k++)
            {
                double v = filtered[start + k];
                sumSq += v * v;
            }
            rms[h] = Math.Sqrt(sumSq / winSamples);
        }

        // Global quiet floor (25th percentile) prevents silence glitches from triggering.
        var sortedGlobal = (double[])rms.Clone();
        Array.Sort(sortedGlobal);
        var globalFloor = Math.Max(sortedGlobal[Math.Clamp((int)(numHops * 0.25), 0, numHops - 1)], 1e-5);
        var globalMedian = Math.Max(sortedGlobal[numHops / 2], 1e-5);

        // Compute local SNR over +-0.40 s window (40 hops each side, skipping immediate +-2 hops).
        const int halfWin = 40;
        var scratch = new double[halfWin * 2 + 1];
        var candidates = new List<AudioOnset>();
        var hopSec = (double)hopSamples / sampleRateHz;

        for (var h = 2; h < numHops - 2; h++)
        {
            var cur = rms[h];
            // Must be a strict local maximum over +-20 ms
            if (cur < rms[h - 1] || cur < rms[h + 1] || cur < rms[h - 2] || cur < rms[h + 2])
                continue;

            if (cur < globalFloor * minLocalSnr || cur < globalMedian * 2.0)
                continue;

            var preEnergy = Math.Max(Math.Min(rms[h - 2], rms[h - 1]), globalFloor);
            var rise = cur / preEnergy;
            if (rise < minRiseRatio)
                continue;

            var count = 0;
            var lo = Math.Max(0, h - halfWin);
            var hi = Math.Min(numHops - 1, h + halfWin);
            for (var j = lo; j <= hi; j++)
            {
                if (Math.Abs(j - h) <= 3) continue;
                scratch[count++] = rms[j];
            }

            if (count == 0) continue;
            Array.Sort(scratch, 0, count);
            var localMed = Math.Max(scratch[count / 2], globalFloor);
            var snr = cur / localMed;
            if (snr < minLocalSnr)
                continue;

            // Timestamp at start of the rapid rise (window midpoint - 5 ms).
            var ts = (h * hopSamples + winSamples * 0.25) / sampleRateHz;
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

    public static float[] ApplyBandPassMono(
        ReadOnlySpan<float> samples,
        int sampleRateHz,
        int channels,
        double lowCutHz,
        double highCutHz)
    {
        var frameCount = samples.Length / Math.Max(1, channels);
        if (frameCount <= 0 || sampleRateHz <= 0)
            return [];

        var hp = Biquad.HighPass(sampleRateHz, lowCutHz, 0.70710678);
        var lp = Biquad.LowPass(sampleRateHz, Math.Min(highCutHz, sampleRateHz * 0.45), 0.70710678);

        var filtered = new float[frameCount];
        var invCh = 1.0f / channels;
        for (var i = 0; i < frameCount; i++)
        {
            float mono;
            if (channels == 1)
            {
                mono = samples[i];
            }
            else
            {
                var sum = 0.0f;
                var baseIdx = i * channels;
                for (var c = 0; c < channels; c++)
                    sum += samples[baseIdx + c];
                mono = sum * invCh;
            }

            filtered[i] = lp.Process(hp.Process(mono));
        }

        return filtered;
    }

    public static AudioOnset? FindSingleClearOnsetInBracket(
        IReadOnlyList<AudioOnset> onsets,
        double startSeconds,
        double endSeconds,
        double minSnr = 4.0)
    {
        AudioOnset? best = null;
        var count = 0;
        foreach (var o in onsets)
        {
            if (o.TimestampSeconds < startSeconds || o.TimestampSeconds > endSeconds || o.LocalSnr < minSnr)
                continue;
            count++;
            if (best is null || o.PeakRms > best.Value.PeakRms)
                best = o;
        }

        return count == 1 ? best : null;
    }

    private struct Biquad
    {
        private readonly double _b0, _b1, _b2, _a1, _a2;
        private double _z1, _z2;

        private Biquad(double b0, double b1, double b2, double a1, double a2)
        {
            _b0 = b0; _b1 = b1; _b2 = b2; _a1 = a1; _a2 = a2;
            _z1 = 0; _z2 = 0;
        }

        public static Biquad HighPass(int sampleRate, double freqHz, double q)
        {
            var w0 = 2.0 * Math.PI * freqHz / sampleRate;
            var cosW0 = Math.Cos(w0);
            var alpha = Math.Sin(w0) / (2.0 * q);
            var a0 = 1.0 + alpha;
            return new Biquad(
                (1.0 + cosW0) * 0.5 / a0,
                -(1.0 + cosW0) / a0,
                (1.0 + cosW0) * 0.5 / a0,
                (-2.0 * cosW0) / a0,
                (1.0 - alpha) / a0);
        }

        public static Biquad LowPass(int sampleRate, double freqHz, double q)
        {
            var w0 = 2.0 * Math.PI * freqHz / sampleRate;
            var cosW0 = Math.Cos(w0);
            var alpha = Math.Sin(w0) / (2.0 * q);
            var a0 = 1.0 + alpha;
            return new Biquad(
                (1.0 - cosW0) * 0.5 / a0,
                (1.0 - cosW0) / a0,
                (1.0 - cosW0) * 0.5 / a0,
                (-2.0 * cosW0) / a0,
                (1.0 - alpha) / a0);
        }

        public float Process(float x)
        {
            var y = _b0 * x + _z1;
            _z1 = _b1 * x - _a1 * y + _z2;
            _z2 = _b2 * x - _a2 * y;
            return (float)y;
        }
    }
}
