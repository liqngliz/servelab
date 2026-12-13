using System.Globalization;
using ServeLab.Core.Audio;
using ServeLab.Core.Calibration;
using ServeLab.Core.Tracking;
using ServeLab.Pipeline;
using Xunit.Abstractions;

namespace ServeLab.Validation;

/// <summary>
/// Flight truncation (owner request 14 Dec 2026): how far the physics fit can project the landing when the ball is only
/// tracked for the early flight, as in portrait video. Each near-end tracked window keeps flight points up to a cut time
/// and loses every visual bounce cue (post-bounce points, bounce pixel and world hint, net-fault hint). Cut times come
/// from the untruncated fit: net crossing, and fractions of contact-to-bounce time. "audio kept" keeps an accepted
/// audio bounce time (a portrait recording still hears the bounce); "no bounce" drops it too. Report only.
/// </summary>
[Collection(FullDatasetCollection.Name)]
public sealed class FlightTruncationValidationTests(ITestOutputHelper output, FullDatasetFixture fixture)
{
    [Fact]
    [Trait("Category", "FullDataset")]
    public async Task Truncated_Flight_ReportsSpeedCallAndLandingByCutoff()
    {
        var index = fixture.Inputs.Index.Where(r => r.ServerEnd == CourtEnd.Near).ToArray();
        var sweep = await fixture.GetClipsAsync();
        var groups = index.GroupBy(r => r.RecordingGroup).OrderBy(g => g.Key, StringComparer.Ordinal)
            .Select(g => g.Select(r => sweep.ById[r.NeutralId].Tracked).ToList()).ToList();
        var ids = index.GroupBy(r => r.RecordingGroup).OrderBy(g => g.Key, StringComparer.Ordinal)
            .Select(g => g.Select(r => r.NeutralId).ToList()).ToList();

        // Untruncated fit per window: contact, bounce (or net impact) and net crossing times define the cuts.
        var times = new Dictionary<TrackedServeWindow, (double Contact, double End, double? Net)>();
        foreach (var tw in groups.SelectMany(g => g))
        {
            var (fit, _) = ServeAnalysisPipeline.FitTrackedWindow(tw);
            if (!fit.IsValid || fit.FittedPathTimes is not { Count: > 1 } pt) continue;
            var path = fit.FittedPathWorld;
            double? net = null;
            for (var i = 1; i < path.Count && i < pt.Count; i++)
                if (path[i - 1].X < CourtGeometry.XNet && path[i].X >= CourtGeometry.XNet)
                {
                    var u = (CourtGeometry.XNet - path[i - 1].X) / (path[i].X - path[i - 1].X);
                    net = pt[i - 1] + u * (pt[i] - pt[i - 1]);
                    break;
                }
            times[tw] = (fit.ContactTimeSeconds, fit.BounceTimeSeconds ?? pt[^1], net);
        }

        var cases = new List<(string Name, Func<TrackedServeWindow, double?>? Cut, bool KeepAudio)>
        {
            ("full track (baseline)", null, true),
            ("full flight, no bounce cues, audio kept", tw => double.PositiveInfinity, true),
            ("full flight, no bounce cues, no bounce", tw => double.PositiveInfinity, false),
        };
        foreach (var keep in new[] { true, false })
        {
            var tag = keep ? "audio kept" : "no bounce";
            cases.Add(($"to net, {tag}", tw => times.TryGetValue(tw, out var t) ? t.Net : null, keep));
            foreach (var frac in new[] { 0.5, 0.3 })
                cases.Add(($"{frac:P0} of flight, {tag}", tw => times.TryGetValue(tw, out var t) ? t.Contact + frac * (t.End - t.Contact) : null, keep));
        }

        output.WriteLine($"Near-end serves: {index.Length}; untruncated fits giving cut times: {times.Count};" +
            $" accepted audio bounce: {groups.SelectMany(g => g).Count(w => w.Timing.AudioBounceAccepted)}");
        output.WriteLine("case | flight pts (median) | tracked flight fraction (median, min) | measured | speed ±15% | >30% | ±8 km/h | in/fault | landing median adj (raw)");
        foreach (var (name, cut, keepAudio) in cases)
        {
            var measurements = new Dictionary<string, ServeMeasurement>(StringComparer.Ordinal);
            var pts = new List<int>();
            var fractions = new List<double>();
            for (var g = 0; g < groups.Count; g++)
            {
                var windows = cut is null ? groups[g] : groups[g].Select(tw => Truncate(tw, cut(tw), keepAudio)).ToList();
                pts.AddRange(windows.Select(w => w.FinalTrajectory.FlightPoints.Count));
                foreach (var w in windows)
                {
                    var (f, _) = ServeAnalysisPipeline.FitTrackedWindow(w);
                    if (f.IsValid) fractions.Add(ServeAnalysisPipeline.TrackedFlightFraction(f, w.FinalTrajectory));
                }
                var res = ServeAnalysisPipeline.FinalizeSession(windows[0].Metadata, windows.Select(w => w.Serve).ToList(), windows);
                for (var i = 0; i < ids[g].Count; i++)
                    measurements[ids[g][i]] = res.Measurements[i];
            }

            var r = ValidationScorer.ScoreServeMeasurements(measurements, index,
                referenceName: "serve_index.csv + label-audit/corrections.csv",
                selectSpeed: Stage4EndToEndValidationTests.ReferenceComparisonSpeed);
            pts.Sort();
            fractions.Sort();
            var fr = fractions.Count > 0 ? $"{fractions[fractions.Count / 2]:F2}, {fractions[0]:F2}" : "-";
            var measured = measurements.Values.Count(m => m.SpeedKmh.HasValue);
            static string M(double? v) => v is { } x ? x.ToString("F2", CultureInfo.InvariantCulture) : "-";
            output.WriteLine($"{name} | {pts[pts.Count / 2]} | {fr} | {measured}/{index.Length} | {r.SpeedWithin15PctCount}/{r.SpeedEligibleCount}" +
                $" | {r.SpeedOver30PctCount} | {r.SpeedWithinToleranceCount}/{r.ComparableSpeedCount} | {r.InFaultAgreementCount}/{r.ComparableInFaultCount}" +
                $" | {M(r.AdjustedMedianBounceErrorMeters)} m ({M(r.MedianBounceErrorMeters)} m, n={r.ComparableBounceCount})");
        }
    }

    private static TrackedServeWindow Truncate(TrackedServeWindow tw, double? cutSeconds, bool keepAudioBounce)
    {
        var tr = tw.FinalTrajectory;
        var cut = cutSeconds ?? double.NegativeInfinity; // no cut time: no flight points, so no measurement
        var flight = tr.FlightPoints.Where(p => p.TimestampSeconds <= cut).ToList();
        var trimmed = tr with
        {
            FlightPoints = flight,
            PostBouncePoints = [],
            LastPreBounceSeconds = null,
            FirstPostBounceSeconds = null,
            VisualBounceSeconds = null,
            BouncePixel = null,
            BounceWorldOnGround = null,
            BounceFromNetMeters = null,
            BounceFromCentreMeters = null,
            NetFaultLikely = false,
        };
        var audioBounce = keepAudioBounce && tw.Timing.AudioBounceAccepted;
        var timing = audioBounce ? tw.Timing : tw.Timing with
        {
            BounceSeconds = null,
            BounceSigmaSeconds = null,
            AudioBounceAccepted = false,
            RawAudioBounceSeconds = null,
            BounceAudioSnr = null,
            FlightTimeSeconds = null,
            FlightTimeSigmaSeconds = null,
            BounceStatusReason = "truncated",
        };
        return tw with
        {
            FinalTrajectory = trimmed,
            Timing = timing,
            BounceAudioOnsets = audioBounce ? tw.BounceAudioOnsets : [],
        };
    }
}
