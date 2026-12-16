using ServeLab.Core.Calibration;
using ServeLab.Core.Physics;
using ServeLab.Pipeline;
using Xunit.Abstractions;

namespace ServeLab.Validation;

/// <summary>
/// HANDOFF.md section 2: serve-002 static-point jitter differs with the court sampling step (6.85 px at 8 frames,
/// 0.70 px at 3). Prints per-sample court point positions, fast tracking vs full detection and residuals at steps
/// 1, 3 and 8, plus the jitter estimate with and without a linear camera-motion trend.
/// </summary>
public sealed class CourtJitterDiagnosticTests(ITestOutputHelper output)
{
    [Theory]
    [Trait("Category", "FullDataset")]
    [InlineData("rec-match_02_*.mp4")]
    public async Task CourtJitter_BySamplingStep(string pattern)
    {
        var paths = ValidationPaths.Discover();
        var clip = Directory.GetFiles(paths.ClipsBlurredDir, pattern).Single();
        await using var video = new FfprobeVideoSource("clip", clip);
        var frames = new List<VideoFrame>();
        await foreach (var f in video.ReadFramesAsync())
            frames.Add(f);
        output.WriteLine($"{Path.GetFileName(clip)[..12]}: {frames.Count} frames");

        foreach (var step in new[] { 1, 3, 8 })
        {
            var sample = frames.Where((_, i) => i % step == 0 || i == frames.Count - 1).ToList();
            var seq = await new CourtDetector().CalibrateSequenceAsync(sample);
            var shifts = new List<double>();
            for (var k = 1; k < sample.Count; k++)
            {
                var (dx, dy) = ImageShift.Estimate(sample[k - 1].RgbaPixels.Span, sample[k].RgbaPixels.Span, sample[k].Width, sample[k].Height);
                shifts.Add(Math.Sqrt(dx * dx + dy * dy));
            }
            shifts.Sort();
            output.WriteLine($"step {step}: {sample.Count} frames, jitter {seq.StaticPointJitterPx:F2} px, stabilised {seq.IsStabilizedLikely}, detrended {Detrended(seq.FrameCalibrations):F2} px, image shift median {shifts[shifts.Count / 2]:F2} max {shifts[^1]:F2} px");
            var probe = new Vec3(CourtGeometry.XNearServiceLine, 0.0, 0.0);
            for (var k = 0; k < seq.FrameCalibrations.Count; k++)
            {
                var c = seq.FrameCalibrations[k];
                var p = c.Camera?.TryProject(probe);
                output.WriteLine($"  t={sample[k].TimestampSeconds:F3} valid={c.IsValid} fast={c.UsedFastTracking} lines={c.DetectedGroundLines} res={c.GroundResidualPx:F2} nearT=({p?.U:F1},{p?.V:F1}) f={c.Camera?.FocalLengthPx:F0}");
            }
        }
    }

    // Residual RMS of the probes about a per-probe straight line in time: steady pans and drifts removed.
    private static double Detrended(IReadOnlyList<CourtDetectionResult> cals)
    {
        Vec3[] probes =
        [
            new(CourtGeometry.XNearServiceLine, 0.0, 0.0),
            new(CourtGeometry.XFarServiceLine, 0.0, 0.0),
            new(CourtGeometry.XNearBaseline, CourtGeometry.HalfSinglesWidth, 0.0),
            new(CourtGeometry.XNearBaseline, -CourtGeometry.HalfSinglesWidth, 0.0),
        ];
        var sumSq = 0.0;
        var n = 0;
        foreach (var wp in probes)
        {
            var pts = cals.Select((c, i) => (i, p: c.IsValid ? c.Camera?.TryProject(wp) : null)).Where(x => x.p is not null).ToList();
            if (pts.Count < 3) continue;
            foreach (var sel in new Func<(double U, double V), double>[] { q => q.U, q => q.V })
            {
                var xs = pts.Select(x => (double)x.i).ToArray();
                var ys = pts.Select(x => sel((x.p!.Value.U, x.p.Value.V))).ToArray();
                var mx = xs.Average();
                var my = ys.Average();
                var slope = xs.Zip(ys).Sum(z => (z.First - mx) * (z.Second - my)) / Math.Max(1e-9, xs.Sum(x => (x - mx) * (x - mx)));
                for (var k = 0; k < xs.Length; k++)
                {
                    var r = ys[k] - (my + slope * (xs[k] - mx));
                    sumSq += r * r;
                    n++;
                }
            }
        }
        return n > 0 ? Math.Sqrt(2.0 * sumSq / n) : 0.0;
    }
}
