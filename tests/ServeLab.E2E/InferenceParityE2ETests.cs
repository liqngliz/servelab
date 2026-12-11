using System.Text.Json;
using Microsoft.Playwright;
using ServeLab.Core.Detection;
using ServeLab.Pipeline;
using ServeLab.Validation;
using Xunit.Abstractions;

namespace ServeLab.E2E;

/// <summary>
/// Milestone 4.2: browser WASB ball and MoveNet pose inference against the native validation runner
/// (ONNX Runtime, CoreML on macOS) on one clip per recording, WebGPU and the WASM fallback.
/// </summary>
[Collection(WebAppCollection.Name)]
public sealed class InferenceParityE2ETests(ServeLabWebFixture fixture, ITestOutputHelper output)
{
    private const double MaxBallPx = 2.0;
    private const double MaxBallConfidence = 0.05;
    private const double MinBallAgreement = 0.95;
    private const double MaxKeypointPx = 3.0;
    private const double MinKeypointAgreement = 0.95;

    [Theory]
    [Trait("Category", "FullDataset")]
    [InlineData("webgpu")]
    [InlineData("wasm")]
    public async Task BrowserModels_SampleClips_MatchNativeRunner(string backend)
    {
        var paths = ValidationPaths.Discover();
        var clips = new[] { "d1-match_01_*.mp4", "practice_01_*.mp4", "rec-match_01_*.mp4" }
            .Select(p => Directory.GetFiles(paths.ClipsBlurredDir, p).Single())
            .ToList();

        using var nativeBall = new OnnxWasbBallDetector(paths.WasbOnnxModelPath);
        using var nativePose = new OnnxMoveNetPoseDetector(paths.MoveNetOnnxModelPath);
        var failures = new List<string>();
        var totals = new Dictionary<string, (int Agree, int Frames)>();
        var page = await fixture.Browser.NewPageAsync();
        try
        {
            foreach (var clip in clips)
            {
                var name = Path.GetFileName(clip)[..14];
                await page.GotoAsync($"{fixture.BaseUrl}/diagnostics/inference?backend={backend}", new PageGotoOptions { WaitUntil = WaitUntilState.NetworkIdle });
                await page.Locator("#inference-file").SetInputFilesAsync(clip);
                await page.Locator("[data-testid='btn-inference-run']").ClickAsync();
                await page.Locator("[data-testid='inference-status']").Filter(new LocatorFilterOptions { HasTextRegex = new("^Done") })
                    .WaitForAsync(new LocatorWaitForOptions { Timeout = 600_000 });
                using var doc = JsonDocument.Parse(await page.Locator("[data-testid='inference-report']").InnerTextAsync());
                var r = doc.RootElement;
                if (r.TryGetProperty("error", out var err))
                {
                    failures.Add($"{backend} {name}: {err.GetString()}");
                    continue;
                }

                await using var video = new FfprobeVideoSource(name, clip);
                var frames = new List<VideoFrame>();
                await foreach (var f in video.ReadFramesAsync())
                    frames.Add(f);
                var frames5 = frames.Where((_, i) => i % 6 == 0).ToList();

                var nativeCand = await nativeBall.DetectBallCandidatesAsync(frames, 3, 0.42f);
                var nativeCrop = await nativeBall.DetectBallInCropAsync(frames, new NormalizedRect(0.25, 0.25, 0.5, 0.5), 2, 0.30f);
                var nativePoses = await nativePose.DetectPoseAsync(frames5);

                Add(totals, "full", CompareBall($"{backend} {name} full", frames.Count, Rows(r.GetProperty("candidates")), nativeCand), frames.Count);
                Add(totals, "crop", CompareBall($"{backend} {name} crop", frames.Count, Rows(r.GetProperty("crop")), nativeCrop), frames.Count);
                failures.AddRange(ComparePose($"{backend} {name} pose", r.GetProperty("poses"), nativePoses));
                output.WriteLine($"{backend} {name}: frames {r.GetProperty("frames").GetInt32()}, ball {r.GetProperty("ballMs").GetInt64()} ms, pose {r.GetProperty("poseMs").GetInt64()} ms ({frames5.Count} frames), total {r.GetProperty("totalMs").GetInt64()} ms");
            }
        }
        finally
        {
            await page.CloseAsync();
        }

        // Target (MILESTONE4_PLAN.md stage 4.2): at least 95% of frames over the 3 sample clips.
        foreach (var (check, (agree, n)) in totals)
        {
            var rate = (double)agree / n;
            output.WriteLine($"{backend} ball {check}: {agree}/{n} frames agree ({rate:P1}) over {clips.Count} clips");
            if (rate < MinBallAgreement)
                failures.Add($"{backend} ball {check}: agreement {rate:P1} < {MinBallAgreement:P0} over {clips.Count} clips");
        }

        Assert.True(failures.Count == 0, string.Join("\n", failures));
    }

    private static void Add(Dictionary<string, (int Agree, int Frames)> totals, string key, int agree, int frames)
    {
        var (a, f) = totals.GetValueOrDefault(key);
        totals[key] = (a + agree, f + frames);
    }

    private static List<(int Frame, double X, double Y, double C)> Rows(JsonElement array) =>
        array.EnumerateArray()
            .Select(e => ((int)e[0].GetDouble(), e[2].GetDouble(), e[3].GetDouble(), e[4].GetDouble()))
            .ToList();

    // Agreement per frame on the top candidate: both empty, or both present within MaxBallPx and MaxBallConfidence.
    private int CompareBall(string label, int frameCount, List<(int Frame, double X, double Y, double C)> browser, IReadOnlyList<BallDetection> native)
    {
        var b = browser.GroupBy(d => d.Frame).ToDictionary(g => g.Key, g => g.MaxBy(d => d.C));
        var n = native.GroupBy(d => d.FrameIndex).ToDictionary(g => g.Key, g => g.MaxBy(d => d.Confidence)!);
        var agree = 0;
        var both = 0;
        var maxPx = 0.0;
        var maxC = 0.0;
        for (var i = 0; i < frameCount; i++)
        {
            var hasB = b.TryGetValue(i, out var bd);
            var hasN = n.TryGetValue(i, out var nd);
            if (!hasB && !hasN) { agree++; continue; }
            if (!hasB || !hasN)
            {
                output.WriteLine($"    {label} frame {i}: only {(hasB ? $"browser conf {bd.C:F3} at ({bd.X:F0},{bd.Y:F0})" : $"native conf {nd!.Confidence:F3} at ({nd.X:F0},{nd.Y:F0})")}");
                continue;
            }
            both++;
            var px = Math.Sqrt((bd.X - nd!.X) * (bd.X - nd.X) + (bd.Y - nd.Y) * (bd.Y - nd.Y));
            var dc = Math.Abs(bd.C - nd.Confidence);
            maxPx = Math.Max(maxPx, px);
            maxC = Math.Max(maxC, dc);
            if (px <= MaxBallPx && dc <= MaxBallConfidence) agree++;
            else output.WriteLine($"    {label} frame {i}: browser conf {bd.C:F3} vs native {nd.Confidence:F3}, {px:F2} px apart");
        }

        var rate = frameCount > 0 ? (double)agree / frameCount : 1.0;
        output.WriteLine($"  {label,-34} agree {agree}/{frameCount} ({rate:P1}) | ball in both {both}, browser {b.Count}, native {n.Count} | max {maxPx:F2} px, conf {maxC:F3}");
        return agree;
    }

    private IEnumerable<string> ComparePose(string label, JsonElement browser, IReadOnlyList<PoseDetection> native)
    {
        var b = browser.EnumerateArray().ToList();
        var compared = 0;
        var within = 0;
        var maxPx = 0.0;
        for (var k = 0; k < Math.Min(b.Count, native.Count); k++)
        {
            var bk = b[k].GetProperty("keypoints");
            var np = native[k].People;
            if (bk.ValueKind != JsonValueKind.Array || np is not { Count: > 0 })
                continue;
            var nk = np[0].Keypoints;
            var j = 0;
            foreach (var kp in bk.EnumerateArray())
            {
                if (j >= nk.Count) break;
                if (kp[2].GetDouble() > 0.3 && nk[j].Score > 0.3)
                {
                    var px = Math.Sqrt(Math.Pow(kp[0].GetDouble() - nk[j].X, 2) + Math.Pow(kp[1].GetDouble() - nk[j].Y, 2));
                    compared++;
                    if (px <= MaxKeypointPx) within++;
                    maxPx = Math.Max(maxPx, px);
                }
                j++;
            }
        }

        var rate = compared > 0 ? (double)within / compared : 0.0;
        output.WriteLine($"  {label,-34} keypoints within {MaxKeypointPx} px: {within}/{compared} ({rate:P1}), max {maxPx:F2} px, frames {b.Count}/{native.Count}");
        if (b.Count != native.Count || rate < MinKeypointAgreement)
            yield return $"{label}: keypoint agreement {rate:P1} < {MinKeypointAgreement:P0} or frame count {b.Count} != {native.Count}";
    }
}
