using System.Globalization;
using ServeLab.Pipeline;
using Xunit.Abstractions;

namespace ServeLab.Validation;

/// <summary>
/// Racket impact against the visual impact frames of label-audit/check_d_contact.csv (vis_contact_mid_s, clip time),
/// near-end clips. Per serve: tracked last toss and first flight, the timing prior, the fitted impact and contact
/// height, and whether the "last toss" point is already after the visual impact (an outgoing ball taken for the toss).
/// No reference contact heights exist; heights are reported, not scored.
/// </summary>
[Collection(FullDatasetCollection.Name)]
public sealed class ContactReconstructionValidationTests(ITestOutputHelper output, FullDatasetFixture fixture)
{
    [Fact]
    [Trait("Category", "FullDataset")]
    public async Task Contact_VsVisualImpactFrames_NearEnd()
    {
        var paths = ValidationPaths.Discover();
        var visual = LoadVisualContacts(Path.Combine(Path.GetDirectoryName(paths.CorrectionsCsvPath)!, "check_d_contact.csv"));
        var index = fixture.Inputs.Index.Where(r => r.ServerEnd == CourtEnd.Near && visual.ContainsKey(r.NeutralId)).ToArray();
        var sweep = await fixture.GetClipsAsync();

        var rows = new List<(string Id, double Gt, double? Toss, double Flight, double Prior, bool Audio, double? Fit, double? H, double PoseH, bool PoseOk, bool Unreliable, string? Why)>();
        foreach (var grp in index.GroupBy(r => r.RecordingGroup).OrderBy(g => g.Key, StringComparer.Ordinal))
        {
            var ids = grp.Select(r => r.NeutralId).ToList();
            var windows = ids.Select(id => sweep.ById[id].Tracked).ToList();
            var res = ServeAnalysisPipeline.FinalizeSession(windows[0].Metadata, windows.Select(w => w.Serve).ToList(), windows);
            for (var i = 0; i < ids.Count; i++)
            {
                var tw = windows[i];
                var m = res.Measurements[i];
                var tr = tw.FinalTrajectory;
                rows.Add((ids[i], visual[ids[i]], tr.LastTossSeconds, tr.FirstFlightSeconds ?? double.NaN, tw.Timing.ContactSeconds,
                    tw.Timing.AudioContactAccepted, m.SpeedKmh is null ? null : m.Serve.ContactSeconds, m.ContactHeightM,
                    tw.PosePrior.ContactHeightM, tw.PosePrior.IsReliable, m.ContactHeightUnreliable, m.ContactHeightNote));
            }
        }

        output.WriteLine("id          gt_s   toss_s  flight_s prior_s audio fit_s   fit-gt_ms  H_m   poseH  tossAfterImpact unreliable");
        foreach (var r in rows.OrderBy(r => r.Id, StringComparer.Ordinal))
        {
            var tossLate = r.Toss is { } t && t > r.Gt + 0.020;
            output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"{r.Id,-11} {r.Gt,6:F3} {Fmt(r.Toss),7} {r.Flight,8:F3} {r.Prior,7:F3} {(r.Audio ? "yes" : "no"),5} {Fmt(r.Fit),7} {(r.Fit is { } f ? $"{(f - r.Gt) * 1000:+0;-0}" : "-"),9}  {Fmt(r.H, "F2"),5} {r.PoseH,5:F2}{(r.PoseOk ? " " : "?")} {(tossLate ? "YES" : ""),15} {(r.Unreliable ? r.Why ?? "yes" : "")}"));
        }

        // Tight toss brackets (last toss within 120 ms of the first flight): the points either side of impact.
        output.WriteLine("tight brackets: id gt | toss[-2], toss[-1] (t x y) | flight[0..2] | toss speed, flight speed px/s, toss-to-flight-line px, cos(toss dir, flight dir)");
        foreach (var r in rows.OrderBy(r => r.Id, StringComparer.Ordinal))
        {
            var tr = sweep.ById[r.Id].Tracked.FinalTrajectory;
            if (tr.TossPoints.Count == 0 || tr.FlightPoints.Count < 3 || tr.FirstFlightSeconds - tr.LastTossSeconds > 0.12)
                continue;
            var t1 = tr.TossPoints[^1];
            var t0 = tr.TossPoints.Count >= 2 ? tr.TossPoints[^2] : t1;
            var f = tr.FlightPoints;
            var dtT = Math.Max(1e-3, t1.TimestampSeconds - t0.TimestampSeconds);
            var (tvx, tvy) = ((t1.X - t0.X) / dtT, (t1.Y - t0.Y) / dtT);
            var dtF = f[2].TimestampSeconds - f[0].TimestampSeconds;
            var (fvx, fvy) = ((f[2].X - f[0].X) / dtF, (f[2].Y - f[0].Y) / dtF);
            var back = t1.TimestampSeconds - f[0].TimestampSeconds;
            var (bx, by) = (f[0].X + fvx * back, f[0].Y + fvy * back);
            var cos = (tvx * fvx + tvy * fvy) / Math.Max(1e-6, Math.Sqrt(tvx * tvx + tvy * tvy) * Math.Sqrt(fvx * fvx + fvy * fvy));
            output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"  {r.Id} {r.Gt:F3} | {t0.TimestampSeconds:F3} {t0.X:F0} {t0.Y:F0} ; {t1.TimestampSeconds:F3} {t1.X:F0} {t1.Y:F0} | {f[0].TimestampSeconds:F3} {f[0].X:F0} {f[0].Y:F0} ; {f[1].X:F0} {f[1].Y:F0} ; {f[2].X:F0} {f[2].Y:F0} | {Math.Sqrt(tvx * tvx + tvy * tvy):F0} {Math.Sqrt(fvx * fvx + fvy * fvy):F0} {Math.Sqrt((t1.X - bx) * (t1.X - bx) + (t1.Y - by) * (t1.Y - by)):F0} {cos:F2} n={tr.TossPoints.Count}{(t1.TimestampSeconds > r.Gt + 0.020 ? " OUTGOING" : "")}"));
        }

        // Oracle: the same windows refitted with the impact pinned to the visual frame (as a 5 ms impact sound would).
        // Shows how far speed depends on impact time, apart from tracking.
        var rowById = index.ToDictionary(r => r.NeutralId, StringComparer.Ordinal);
        int within = 0, withinOracle = 0, eligible = 0;
        foreach (var r in rows.OrderBy(r => r.Id, StringComparer.Ordinal))
        {
            var tw = sweep.ById[r.Id].Tracked;
            var pinned = tw with { Timing = tw.Timing with { ContactSeconds = r.Gt, ContactSigmaSeconds = 0.005, AudioContactAccepted = true } };
            var (_, plain) = ServeAnalysisPipeline.FitTrackedWindow(tw);
            var (_, oracle) = ServeAnalysisPipeline.FitTrackedWindow(pinned);
            var row = rowById[r.Id];
            if (row.IsSpeedDoubtful || row.SpeedKmh is not { } refKmh) continue;
            var a = Stage4EndToEndValidationTests.ReferenceComparisonSpeed(plain);
            var b = Stage4EndToEndValidationTests.ReferenceComparisonSpeed(oracle);
            if (a is null && b is null) continue;
            eligible++;
            if (a is { } x && Math.Abs(x / refKmh - 1) <= 0.15) within++;
            if (b is { } y && Math.Abs(y / refKmh - 1) <= 0.15) withinOracle++;
            if (r.Id is "serve-055" or "serve-063" or "serve-067" or "serve-071" || (a is { } x2 && Math.Abs(x2 / refKmh - 1) > 0.2))
                output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"  oracle {r.Id}: ref {refKmh:F0} | fit {Fmt(a, "F0")} (t {plain.Serve.ContactSeconds - r.Gt:+0.000;-0.000}, H {Fmt(plain.ContactHeightM, "F2")}) | pinned {Fmt(b, "F0")} (H {Fmt(oracle.ContactHeightM, "F2")})"));
        }
        output.WriteLine($"single-window fits, speed within 15%: as tracked {within}/{eligible}, impact pinned to visual {withinOracle}/{eligible}");

        var fitted = rows.Where(r => r.Fit is not null).ToList();
        var errs = fitted.Select(r => Math.Abs(r.Fit!.Value - r.Gt) * 1000).Order().ToList();
        var late = fitted.Count(r => r.Fit!.Value - r.Gt > 0.050);
        var early = fitted.Count(r => r.Fit!.Value - r.Gt < -0.050);
        var tossAfter = rows.Count(r => r.Toss is { } t && t > r.Gt + 0.020);
        var unreliable = rows.Count(r => r.Unreliable);
        output.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"near-end with visual impact: {rows.Count}, fitted {fitted.Count} | |fit - visual| median {Median(errs):F1} ms, p90 {Pct(errs, 0.9):F1} ms, max {(errs.Count > 0 ? errs[^1] : 0):F0} ms | >50 ms late {late}, >50 ms early {early} | last toss after impact {tossAfter} | height unreliable {unreliable}"));
        var reliableLate = fitted.Count(r => !r.Unreliable && Math.Abs(r.Fit!.Value - r.Gt) > 0.075);
        output.WriteLine($"shown as reliable but impact >75 ms off: {reliableLate}");
    }

    private static string Fmt(double? v, string f = "F3") => v is { } x ? x.ToString(f, CultureInfo.InvariantCulture) : "-";

    private static double Median(List<double> s) => s.Count == 0 ? double.NaN : s.Count % 2 == 1 ? s[s.Count / 2] : 0.5 * (s[s.Count / 2 - 1] + s[s.Count / 2]);

    private static double Pct(List<double> s, double p) => s.Count == 0 ? double.NaN : s[Math.Min(s.Count - 1, (int)Math.Floor(p * s.Count))];

    private static Dictionary<string, double> LoadVisualContacts(string path)
    {
        var lines = File.ReadAllLines(path);
        var head = lines[0].Split(',');
        int Col(string n) => Array.IndexOf(head, n);
        var (id, mid) = (Col("neutral_id"), Col("vis_contact_mid_s"));
        return lines.Skip(1).Select(l => l.Split(','))
            .Where(c => c.Length > mid && double.TryParse(c[mid], NumberStyles.Float, CultureInfo.InvariantCulture, out _))
            .ToDictionary(c => c[id], c => double.Parse(c[mid], CultureInfo.InvariantCulture), StringComparer.Ordinal);
    }

    // Sweep of the unbracketed impact-time prior spread: impact timing, speed and calls per setting (report only).
    [Fact]
    [Trait("Category", "FullDataset")]
    public async Task Contact_UnbracketedPriorSweep()
    {
        var paths = ValidationPaths.Discover();
        var visual = LoadVisualContacts(Path.Combine(Path.GetDirectoryName(paths.CorrectionsCsvPath)!, "check_d_contact.csv"));
        var index = fixture.Inputs.Index.Where(r => r.ServerEnd == CourtEnd.Near).ToArray();
        var sweep = await fixture.GetClipsAsync();
        var keep = (ServePhysics: Core.Physics.ServePhysicsFitter.UnbracketedContactSigmaSeconds, Core.Physics.ServePhysicsFitter.UnbracketedContactLeadSeconds);
        try
        {
            foreach (var (lead, sigma) in new[] { (0.085, 0.45), (0.085, 0.08), (0.085, 0.05), (0.085, 0.035), (0.095, 0.05) })
            {
                Core.Physics.ServePhysicsFitter.UnbracketedContactLeadSeconds = lead;
                Core.Physics.ServePhysicsFitter.UnbracketedContactSigmaSeconds = sigma;
                var ms = new Dictionary<string, ServeMeasurement>(StringComparer.Ordinal);
                foreach (var grp in index.GroupBy(r => r.RecordingGroup))
                {
                    var ids = grp.Select(r => r.NeutralId).ToList();
                    var windows = ids.Select(id => sweep.ById[id].Tracked).ToList();
                    var res = ServeAnalysisPipeline.FinalizeSession(windows[0].Metadata, windows.Select(w => w.Serve).ToList(), windows);
                    for (var i = 0; i < ids.Count; i++) ms[ids[i]] = res.Measurements[i];
                }
                var report = ValidationScorer.ScoreServeMeasurements(ms, index, referenceName: "sweep",
                    selectSpeed: Stage4EndToEndValidationTests.ReferenceComparisonSpeed);
                var errs = ms.Where(kv => visual.ContainsKey(kv.Key) && kv.Value.SpeedKmh is not null)
                    .Select(kv => Math.Abs(kv.Value.Serve.ContactSeconds - visual[kv.Key]) * 1000).Order().ToList();
                output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"lead {lead * 1000:F0} ms sigma {sigma * 1000:F0} ms | impact |err| median {Median(errs):F1} p90 {Pct(errs, 0.9):F1} max {errs[^1]:F0} ms, >40 ms {errs.Count(e => e > 40)} | speed 15% {report.SpeedWithin15PctCount}/{report.SpeedEligibleCount}, >30% {report.SpeedOver30PctCount}, missing {report.SpeedMissingCount} | in/fault {report.InFaultAgreementCount}/{report.ComparableInFaultCount} | bounce adj {report.AdjustedMedianBounceErrorMeters:F3} m | height unreliable {ms.Values.Count(m => m.ContactHeightUnreliable)}"));
            }
        }
        finally
        {
            Core.Physics.ServePhysicsFitter.UnbracketedContactSigmaSeconds = keep.ServePhysics;
            Core.Physics.ServePhysicsFitter.UnbracketedContactLeadSeconds = keep.Item2;
        }
    }
}
