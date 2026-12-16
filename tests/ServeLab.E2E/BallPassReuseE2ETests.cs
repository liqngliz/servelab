using System.Text.Json;
using Microsoft.Playwright;
using ServeLab.Validation;
using Xunit.Abstractions;

namespace ServeLab.E2E;

/// <summary>
/// HANDOFF.md 1B.3: ball-model triples shared between the candidate check and the measuring stage.
/// Runs the whole-video pipeline in WebKit on the CPU at the phone 30 fps cap, reuse off then on, and reports
/// time, ball passes and serves. SERVELAB_REUSE_VIDEO overrides the video (default: d1-match full video).
/// </summary>
[Collection(WebAppCollection.Name)]
public sealed class BallPassReuseE2ETests(ServeLabWebFixture fixture, ITestOutputHelper output)
{
    [Fact]
    [Trait("Category", "FullDataset")]
    public async Task WholeVideo_ReusedBallPasses_FewerPassesSimilarServes()
    {
        var video = Environment.GetEnvironmentVariable("SERVELAB_REUSE_VIDEO")
            ?? Path.Combine(ValidationPaths.Discover().FullVideosDir, "d1-match_full_blurred.mp4");
        using var pw = await Playwright.CreateAsync();
        await using var browser = await pw.Webkit.LaunchAsync();

        // SERVELAB_REUSE_ONLY=on|off: one run, report only (no comparison).
        if (Environment.GetEnvironmentVariable("SERVELAB_REUSE_ONLY") is "on" or "off")
        {
            await RunAsync(browser, video, reuse: Environment.GetEnvironmentVariable("SERVELAB_REUSE_ONLY") == "on");
            return;
        }

        // SERVELAB_REUSE_FIRST=on runs reuse first (alternate the order across runs: the second run is warmer).
        var onFirst = Environment.GetEnvironmentVariable("SERVELAB_REUSE_FIRST") == "on";
        var first = await RunAsync(browser, video, reuse: onFirst);
        var second = await RunAsync(browser, video, reuse: !onFirst);
        var (off, on) = onFirst ? (second, first) : (first, second);

        Assert.True(on.Passes < off.Passes, $"passes {on.Passes} >= {off.Passes}");
        // Fixed triple boundaries move per-serve results within the detector's own noise (2026-12-16, three labelled
        // videos: median paired change 0-7 km/h, no bias); one serve may enter or leave the measured set.
        Assert.InRange(on.Serves, off.Serves - 1, off.Serves + 1);
    }

    private async Task<(int Passes, int Serves)> RunAsync(IBrowser browser, string video, bool reuse)
    {
        var page = await browser.NewPageAsync();
        try
        {
            var url = $"{fixture.BaseUrl}/diagnostics/pipeline?backend=wasm&mode=video&fps=30{(reuse ? "" : "&reuse=0")}";
            await page.GotoAsync(url, new PageGotoOptions { WaitUntil = WaitUntilState.NetworkIdle });
            // The service worker reloads the page once to isolate it (threads); wait for the settled page.
            for (var attempt = 0; ; attempt++)
            {
                try
                {
                    await page.WaitForFunctionAsync("() => self.crossOriginIsolated", null, new PageWaitForFunctionOptions { Timeout = 15_000 });
                    break;
                }
                catch (TimeoutException) when (attempt < 3)
                {
                    await page.ReloadAsync(new PageReloadOptions { WaitUntil = WaitUntilState.NetworkIdle });
                }
            }
            await page.Locator("#pipeline-file").SetInputFilesAsync(video);
            try
            {
                // An invisible full-page layer can intercept pointer events in WebKit here; the button's handler is what matters.
                await page.Locator("[data-testid='btn-pipeline-run']").DispatchEventAsync("click");
                await page.Locator("[data-testid='pipeline-status']").Filter(new LocatorFilterOptions { HasTextRegex = new("^(?!Pick a video)") })
                    .WaitForAsync(new LocatorWaitForOptions { Timeout = 30_000 });
            }
            catch (TimeoutException)
            {
                var shot = Path.Combine(Path.GetTempPath(), "servelab-reuse-click.png");
                await page.ScreenshotAsync(new PageScreenshotOptions { Path = shot, FullPage = true });
                output.WriteLine($"click blocked, screenshot {shot}, html: {(await page.ContentAsync())[..Math.Min(3000, (await page.ContentAsync()).Length)]}");
                throw;
            }
            await page.Locator("[data-testid='pipeline-status']").Filter(new LocatorFilterOptions { HasTextRegex = new("^Done") })
                .WaitForAsync(new LocatorWaitForOptions { Timeout = 3_600_000 });
            var json = await page.Locator("[data-testid='pipeline-report']").InnerTextAsync();
            // SERVELAB_REUSE_OUT: keep each report for scoring against the labels.
            if (Environment.GetEnvironmentVariable("SERVELAB_REUSE_OUT") is { Length: > 0 } outDir)
                await File.WriteAllTextAsync(Path.Combine(outDir, $"{Path.GetFileNameWithoutExtension(video)}-reuse-{(reuse ? "on" : "off")}.json"), json);
            using var doc = JsonDocument.Parse(json);
            var r = doc.RootElement;
            var w = r.GetProperty("wasb");
            var serves = r.GetProperty("result").GetProperty("Measurements");
            var speeds = serves.EnumerateArray()
                .Select(s => s.TryGetProperty("SpeedKmh", out var v) && v.ValueKind == JsonValueKind.Number ? v.GetDouble().ToString("F1") : "-");
            output.WriteLine($"reuse {(reuse ? "on " : "off")}: total {r.GetProperty("totalMs").GetInt64() / 1000.0:F0} s, inference {r.GetProperty("inferenceMs").GetDouble() / 1000.0:F0} s, " +
                $"slots {w.GetProperty("slots").GetInt32()}, passes {w.GetProperty("passes").GetInt32()}, cached slots {w.GetProperty("cachedSlots").GetInt32()}, " +
                $"serves {serves.GetArrayLength()}: {string.Join(" ", speeds)}");
            return (w.GetProperty("passes").GetInt32(), serves.GetArrayLength());
        }
        finally
        {
            await page.CloseAsync();
        }
    }
}
