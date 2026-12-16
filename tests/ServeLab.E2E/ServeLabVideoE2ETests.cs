using System.Globalization;
using System.Text.Json;
using Microsoft.Playwright;
using ServeLab.Validation;

namespace ServeLab.E2E;

/// <summary>
/// Serve Lab seeded from a video: pick a clip on /lab, analyse on the device, the starting values equal the
/// pipeline output (/diagnostics/pipeline on the same clip); cancel; back to the manual settings.
/// </summary>
[Collection(WebAppCollection.Name)]
public sealed class ServeLabVideoE2ETests(ServeLabWebFixture fixture)
{
    private static readonly LocatorWaitForOptions Long = new() { Timeout = 900_000 };

    [Fact]
    [Trait("Category", "FullDataset")]
    public async Task ServeLab_PickClip_StartsFromMeasuredValues()
    {
        var paths = ValidationPaths.Discover();
        var clip = Directory.GetFiles(paths.ClipsBlurredDir, "practice_01_*.mp4").Single();
        var page = await fixture.Browser.NewPageAsync();
        try
        {
            await page.GotoAsync($"{fixture.BaseUrl}/diagnostics/pipeline?mode=clip", new PageGotoOptions { WaitUntil = WaitUntilState.NetworkIdle });
            await page.Locator("#pipeline-file").SetInputFilesAsync(clip);
            await page.Locator("[data-testid='btn-pipeline-run']").ClickAsync();
            await page.Locator("[data-testid='pipeline-status']").Filter(new() { HasTextRegex = new("^Done") }).WaitForAsync(Long);
            using var doc = JsonDocument.Parse(await page.Locator("[data-testid='pipeline-report']").InnerTextAsync());
            var r = doc.RootElement.GetProperty("result");
            var speed = r.GetProperty("SpeedKmh").GetDouble();
            var height = r.GetProperty("ContactHeightM").GetDouble();

            await page.GotoAsync($"{fixture.BaseUrl}/lab", new PageGotoOptions { WaitUntil = WaitUntilState.NetworkIdle });
            await Assertions.Expect(page.Locator("[data-testid='privacy-note']")).ToContainTextAsync("never uploaded");
            var manualSpeed = await page.Locator("#impact-speed").InnerTextAsync();
            await page.Locator("#lab-video-file").SetInputFilesAsync(clip);
            await page.Locator("[data-testid='btn-analyse']").ClickAsync();
            // The elapsed clock runs while the analysis does.
            await Assertions.Expect(page.Locator("[data-testid='import-clock']")).ToContainTextAsync("elapsed");
            await page.Locator("[data-testid='seed-panel']").WaitForAsync(Long);

            var expected = $"{speed.ToString("F1", CultureInfo.InvariantCulture)} km/h";
            await Assertions.Expect(page.Locator("#seed-speed")).ToContainTextAsync(expected);
            // The lab speed slider starts at 100% of the measured impact speed; the setting moves it.
            await Assertions.Expect(page.Locator("#impact-speed")).ToContainTextAsync(expected);
            await page.Locator("#lab-speed-percent").EvaluateAsync(
                "el => { el.value = '90'; el.dispatchEvent(new Event('input', { bubbles: true })); }");
            await Assertions.Expect(page.Locator("#impact-speed")).ToContainTextAsync($"{(speed * 0.90).ToString("F1", CultureInfo.InvariantCulture)} km/h");
            await Assertions.Expect(page.Locator("#seed-travel-speed")).ToContainTextAsync("km/h");
            await Assertions.Expect(page.Locator("#seed-spin")).ToContainTextAsync("rpm");
            await Assertions.Expect(page.Locator("#seed-spin-split")).ToContainTextAsync("topspin ·");
            await Assertions.Expect(page.Locator("#seed-height")).ToContainTextAsync($"{height.ToString("F2", CultureInfo.InvariantCulture)} m");
            await Assertions.Expect(page.Locator("[data-testid='seed-summary']")).ToContainTextAsync("Median of 1 serve");
            // HANDOFF.md section 4: one serve is too small a sample; each serve shows its speed uncertainty.
            await Assertions.Expect(page.Locator("[data-testid='seed-small-sample']")).ToContainTextAsync("fewer than 3 serves");
            await Assertions.Expect(page.Locator("[data-testid='serve-speed']")).ToContainTextAsync("±");

            // Device check ran before the analysis and is in the diagnostics report.
            await Assertions.Expect(page.Locator("[data-testid='diagnostics-text']")).ToContainTextAsync("\"GpuDiff\"");
            await Assertions.Expect(page.Locator("[data-testid='diagnostics-text']")).ToContainTextAsync("\"calibrationPx\"");

            // Serve review: one thumbnail per analysed serve; clicking it plays the serve with the overlay.
            var thumb = page.Locator("[data-testid='serve-thumb']");
            await Assertions.Expect(thumb).ToHaveCountAsync(1);
            // Decoded by the media worker (blob URL), and the image really loaded.
            await Assertions.Expect(thumb.Locator("img")).ToHaveAttributeAsync("src", new System.Text.RegularExpressions.Regex("^blob:"), new() { Timeout = 30_000 });
            await page.WaitForFunctionAsync("() => { const i = document.querySelector('.lab-thumb img'); return i && i.complete && i.naturalWidth > 100; }", null, new() { Timeout = 30_000 });
            // Each serve is cut into its own clip before playback.
            try
            {
                await Assertions.Expect(page.Locator("[data-testid='serve-player']")).ToHaveAttributeAsync("data-clips", "1", new() { Timeout = 30_000 });
            }
            catch (PlaywrightException)
            {
                var why = await page.EvaluateAsync<string?>("async () => (await import('./js/serveReview.js')).clipError()");
                throw new Xunit.Sdk.XunitException($"No serve clip was cut: {why ?? "no error recorded"}");
            }
            await thumb.ClickAsync();
            await Assertions.Expect(page.Locator("[data-testid='serve-player']")).ToBeVisibleAsync();
            await page.WaitForFunctionAsync("() => { const v = document.querySelector('.lab-player video'); return v && v.currentTime > 0.2; }", null, new() { Timeout = 30_000 });
            var playing = await page.EvaluateAsync<string>("() => { const v = document.querySelector('.lab-player video'); return v.dataset.clip + '|' + v.src.slice(0, 5); }");
            if (playing.StartsWith("serve|"))
            {
                // Before the serve video is rendered: the cut clip with the overlay drawn live on the canvas.
                Assert.StartsWith("serve|blob:", playing);
                var drawn = await page.EvaluateAsync<int>(@"() => {
                    const c = document.querySelector('.lab-player canvas');
                    const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
                    let n = 0;
                    for (let i = 3; i < d.length; i += 4) if (d[i] > 0) n++;
                    return n;
                }");
                Assert.True(drawn > 500, $"Expected court lines on the overlay canvas, got {drawn} drawn pixels.");
            }
            // The serve video renders in the background after the analysis; the player then shows that same video.
            await Assertions.Expect(page.Locator("[data-testid='serve-player']")).ToHaveAttributeAsync("data-rendered", "1", new() { Timeout = 60_000 });
            await Assertions.Expect(page.Locator("[data-testid='render-status']")).ToContainTextAsync("Serve videos ready: 1 of 1");
            await page.Locator("[data-testid='btn-replay']").ClickAsync();
            await page.WaitForFunctionAsync("() => { const v = document.querySelector('.lab-player video'); return v && v.dataset.clip === 'rendered' && v.currentTime > 0.2; }", null, new() { Timeout = 30_000 });
            // No native controls over the caption: Play / pause and the seek bar under the video.
            Assert.False(await page.EvaluateAsync<bool>("() => document.querySelector('.lab-player video').controls"));
            await page.Locator("[data-testid='btn-play']").ClickAsync();
            Assert.True(await page.EvaluateAsync<bool>("() => document.querySelector('.lab-player video').paused"));
            Assert.True(int.Parse(await page.Locator("[data-testid='player-seek']").InputValueAsync()) > 0);

            // Export: one zip, downloaded as soon as it is packed (no second tap off the iPhone).
            var downloadTask = page.WaitForDownloadAsync(new() { Timeout = 120_000 });
            await page.Locator("[data-testid='btn-export']").ClickAsync();
            var download = await downloadTask;
            Assert.Matches(@"^servelab-\d{8}-\d{4}\.zip$", download.SuggestedFilename);
            await Assertions.Expect(page.Locator("[data-testid='export-status']")).ToContainTextAsync("Downloaded servelab-", new() { Timeout = 30_000 });
            var zipPath = Path.Combine(Path.GetTempPath(), "servelab-export-" + download.SuggestedFilename);
            await download.SaveAsAsync(zipPath);
            using (var zip = System.IO.Compression.ZipFile.OpenRead(zipPath))
            {
                var names = zip.Entries.Select(e => e.FullName).ToList();
                Assert.Contains("analysis.json", names);
                Assert.Contains("serves.csv", names);
                Assert.Contains("thumbnails/serve01.jpg", names);
                var clipEntry = zip.Entries.Single(e => e.FullName is "serve01.mp4" or "serve01.webm");
                Assert.True(clipEntry.Length > 10_000, "clip too small");
                using var json = new StreamReader(zip.GetEntry("analysis.json")!.Open());
                Assert.Contains(speed.ToString("F1", CultureInfo.InvariantCulture)[..3], await json.ReadToEndAsync());
                System.IO.Compression.ZipFileExtensions.ExtractToFile(clipEntry, Path.Combine(Path.GetTempPath(), "servelab-export-" + clipEntry.Name), true);
            }

            // Use in stats: unticking the only serve removes the seed; ticking it again restores the measured values.
            await Assertions.Expect(page.Locator("[data-testid='serve-use-summary']")).ToContainTextAsync("Stats use 1 of 1 serves");
            await page.Locator("[data-testid='serve-use']").UncheckAsync();
            await Assertions.Expect(page.Locator("[data-testid='seed-panel']")).ToHaveCountAsync(0);
            await Assertions.Expect(page.Locator("[data-testid='serve-use-summary']")).ToContainTextAsync("Stats use 0 of 1 serves (1 unticked by you)");
            await page.Locator("[data-testid='serve-use']").CheckAsync();
            await Assertions.Expect(page.Locator("#seed-speed")).ToContainTextAsync(expected);

            // Open the saved zip: the same seed comes back, with the thumbnail and the saved serve video.
            await page.Locator("[data-testid='archive-file']").SetInputFilesAsync(zipPath);
            await Assertions.Expect(page.Locator("[data-testid='import-status']")).ToContainTextAsync("Opened a saved analysis of 1 serve", new() { Timeout = 30_000 });
            await Assertions.Expect(page.Locator("#seed-speed")).ToContainTextAsync(expected);
            await Assertions.Expect(thumb.Locator("img")).ToHaveAttributeAsync("src", new System.Text.RegularExpressions.Regex("^blob:"), new() { Timeout = 30_000 });
            await Assertions.Expect(page.Locator("[data-testid='serve-player']")).ToHaveAttributeAsync("data-clips", "1");
            await thumb.ClickAsync();
            await page.WaitForFunctionAsync("() => { const v = document.querySelector('.lab-player video'); return v && v.dataset.clip === 'saved' && v.currentTime > 0.2; }", null, new() { Timeout = 30_000 });
            // Downloading again from the opened analysis repacks the saved video.
            var again = page.WaitForDownloadAsync(new() { Timeout = 60_000 });
            await page.Locator("[data-testid='btn-export']").ClickAsync();
            var againPath = Path.Combine(Path.GetTempPath(), "servelab-export-again.zip");
            await (await again).SaveAsAsync(againPath);
            using (var zip = System.IO.Compression.ZipFile.OpenRead(againPath))
                Assert.Contains(zip.Entries, e => e.FullName is "serve01.mp4" or "serve01.webm");

            // iPhone: the share sheet needs a fresh tap, so the packed zip waits behind "Save to Files".
            await page.GetByRole(AriaRole.Button, new() { Name = "Done" }).ClickAsync();
            await page.EvaluateAsync(@"() => {
                Object.defineProperty(navigator, 'userAgent', { get: () => 'Mozilla/5.0 (iPhone; CPU iPhone OS 26_1 like Mac OS X)' });
                navigator.canShare = () => true;
                navigator.share = async (d) => { window.__shared = d.files.map(f => f.name); };
            }");
            await page.Locator("[data-testid='btn-export']").ClickAsync();
            await Assertions.Expect(page.Locator("[data-testid='export-ready']")).ToContainTextAsync(".zip", new() { Timeout = 60_000 });
            await page.Locator("[data-testid='btn-export-save']").ClickAsync();
            await Assertions.Expect(page.Locator("[data-testid='export-status']")).ToContainTextAsync("Saved servelab-");
            var shared = await page.EvaluateAsync<string[]>("() => window.__shared");
            Assert.Single(shared);
            Assert.EndsWith(".zip", shared[0]);

            await page.Locator("[data-testid='btn-clear-seed']").ClickAsync();
            await Assertions.Expect(page.Locator("[data-testid='seed-panel']")).ToHaveCountAsync(0);
            await Assertions.Expect(page.Locator("#impact-speed")).ToHaveTextAsync(manualSpeed);
        }
        finally
        {
            await page.CloseAsync();
        }
    }

    // HANDOFF.md section 2: good upload -> unusable upload -> good upload; excluding every serve; Reset.
    [Fact]
    [Trait("Category", "FullDataset")]
    public async Task ServeLab_UnusableReplacementUpload_RestoresManualControls()
    {
        var paths = ValidationPaths.Discover();
        var clip = Directory.GetFiles(paths.ClipsBlurredDir, "practice_01_*.mp4").Single();
        var blank = Path.Combine(Path.GetTempPath(), "servelab-no-serve-15s.mp4");
        if (!File.Exists(blank))
        {
            using var ffmpeg = System.Diagnostics.Process.Start("ffmpeg",
                ["-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30:duration=15", "-pix_fmt", "yuv420p", "-c:v", "libx264", blank])!;
            await ffmpeg.WaitForExitAsync();
        }

        var page = await fixture.Browser.NewPageAsync();
        try
        {
            await page.GotoAsync($"{fixture.BaseUrl}/lab", new PageGotoOptions { WaitUntil = WaitUntilState.NetworkIdle });
            var manualSpeed = await page.Locator("#impact-speed").InnerTextAsync();
            async Task AnalyseAsync(string file)
            {
                await page.Locator("#lab-video-file").SetInputFilesAsync(file);
                await page.Locator("[data-testid='btn-analyse']").ClickAsync();
                await Assertions.Expect(page.Locator("[data-testid='btn-analyse']")).ToBeEnabledAsync(new() { Timeout = 600_000 });
            }

            await AnalyseAsync(clip);
            await page.Locator("[data-testid='seed-panel']").WaitForAsync(Long);
            var measured = await page.Locator("#seed-speed").InnerTextAsync();

            await AnalyseAsync(blank);
            await Assertions.Expect(page.Locator("[data-testid='import-status']")).ToContainTextAsync("No serve");
            // Longer than a single-serve clip: the early framing check warned before the analysis.
            await Assertions.Expect(page.Locator("[data-testid='framing-note']")).ToContainTextAsync("neither the court lines nor a player");
            await Assertions.Expect(page.Locator("[data-testid='seed-panel']")).ToHaveCountAsync(0);
            await Assertions.Expect(page.Locator("#impact-speed")).ToHaveTextAsync(manualSpeed);

            await AnalyseAsync(clip);
            await Assertions.Expect(page.Locator("#seed-speed")).ToHaveTextAsync(measured, new() { Timeout = 600_000 });

            await page.Locator("[data-testid='serve-use']").UncheckAsync();
            await Assertions.Expect(page.Locator("[data-testid='seed-panel']")).ToHaveCountAsync(0);
            await Assertions.Expect(page.Locator("#impact-speed")).ToHaveTextAsync(manualSpeed);
            await page.Locator("#reset").ClickAsync();
            await Assertions.Expect(page.Locator("[data-testid='seed-panel']")).ToHaveCountAsync(0);
            await Assertions.Expect(page.Locator("#impact-speed")).ToHaveTextAsync(manualSpeed);
        }
        finally
        {
            await page.CloseAsync();
        }
    }

    // Time left: shown once 3 serve candidates are checked, then only counts down.
    [Fact]
    [Trait("Category", "FullDataset")]
    public async Task ServeLab_FullVideo_TimeLeftAfterThreeCandidates_CountsDown()
    {
        var video = Path.Combine(ValidationPaths.Discover().FullVideosDir, "d1-match_full_blurred.mp4");
        var page = await fixture.Browser.NewPageAsync();
        try
        {
            await page.GotoAsync($"{fixture.BaseUrl}/lab", new PageGotoOptions { WaitUntil = WaitUntilState.NetworkIdle });
            await page.Locator("#lab-video-file").SetInputFilesAsync(video);
            await page.Locator("[data-testid='btn-analyse']").ClickAsync();
            var clock = page.Locator("[data-testid='import-clock']");
            await page.Locator("[data-testid='import-status']").Filter(new() { HasTextRegex = new(@"Checking serve candidates \(([4-9]|\d\d+) of") }).WaitForAsync(Long);
            static int Minutes(string t) =>
                System.Text.RegularExpressions.Regex.Match(t, @"roughly (\d+) min") is { Success: true } m ? int.Parse(m.Groups[1].Value) : t.Contains("under a minute") ? 0 : -1;
            await Assertions.Expect(clock).ToContainTextAsync("left");
            var readings = new List<int>();
            for (var i = 0; i < 5; i++)
            {
                readings.Add(Minutes(await clock.InnerTextAsync()));
                await page.WaitForTimeoutAsync(5_000);
            }
            Assert.DoesNotContain(-1, readings);
            for (var i = 1; i < readings.Count; i++)
                Assert.True(readings[i] <= readings[i - 1], $"time left went up: {string.Join(", ", readings)}");
            await page.Locator("[data-testid='btn-cancel']").ClickAsync();
        }
        finally
        {
            await page.CloseAsync();
        }
    }

    [Fact]
    [Trait("Category", "FullDataset")]
    public async Task ServeLab_AnalyseFullVideo_CanBeCancelled()
    {
        var paths = ValidationPaths.Discover();
        var video = Path.Combine(paths.FullVideosDir, "d1-match_full_blurred.mp4");
        var page = await fixture.Browser.NewPageAsync();
        try
        {
            await page.GotoAsync($"{fixture.BaseUrl}/lab", new PageGotoOptions { WaitUntil = WaitUntilState.NetworkIdle });
            await page.Locator("#lab-video-file").SetInputFilesAsync(video);
            await page.Locator("[data-testid='btn-analyse']").ClickAsync();
            await page.Locator("[data-testid='import-status']").Filter(new() { HasTextRegex = new("Finding serves") }).WaitForAsync(Long);
            await page.Locator("[data-testid='btn-cancel']").ClickAsync();
            await Assertions.Expect(page.Locator("[data-testid='import-status']")).ToHaveTextAsync("Cancelled.", new() { Timeout = 60_000 });
            await Assertions.Expect(page.Locator("[data-testid='seed-panel']")).ToHaveCountAsync(0);
            await Assertions.Expect(page.Locator("[data-testid='btn-analyse']")).ToBeEnabledAsync();
        }
        finally
        {
            await page.CloseAsync();
        }
    }
}
