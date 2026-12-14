using System.Text.RegularExpressions;
using Microsoft.Playwright;
using ServeLab.Validation;
using Xunit.Abstractions;

namespace ServeLab.E2E;

/// <summary>
/// Safari on iPhone SE reported "Load failed" (15 Dec 2026): a dropped download. Boot files and model files are
/// retried; an analysis whose download still fails retries once on a new worker. Phones analyse at most 30 fps.
/// </summary>
[Collection(WebAppCollection.Name)]
public sealed class LoadRetryE2ETests(ServeLabWebFixture fixture, ITestOutputHelper output)
{
    private static readonly LocatorWaitForOptions Long = new() { Timeout = 600_000 };

    private static string Clip() =>
        Directory.GetFiles(ValidationPaths.Discover().ClipsBlurredDir, "practice_01_*.mp4").Single();

    [Fact]
    public async Task DroppedBootAndModelDownloads_AreRetried()
    {
        var page = await NoServiceWorkerPageAsync();
        var dropped = new List<string>();
        await DropFirstAsync(page, new Regex(@"/_framework/dotnet\.native\.[^/]*wasm$"), dropped);
        await DropFirstAsync(page, new Regex(@"/models/wasb_tennis\.onnx$"), dropped);
        await DropFirstAsync(page, new Regex(@"/models/movenet_multipose_lightning\.onnx$"), dropped);
        try
        {
            await page.GotoAsync($"{fixture.BaseUrl}/lab", new PageGotoOptions { WaitUntil = WaitUntilState.NetworkIdle });
            await page.Locator("#lab-video-file").SetInputFilesAsync(Clip());
            await page.Locator("[data-testid='btn-analyse']").ClickAsync();
            await page.Locator("[data-testid='seed-panel']").WaitForAsync(Long);
            var status = await page.Locator("[data-testid='import-status']").InnerTextAsync();
            output.WriteLine($"dropped: {string.Join(", ", dropped)} | {status}");
            Assert.Equal(3, dropped.Count);
            Assert.DoesNotContain("failed", status);
        }
        finally
        {
            await page.Context.CloseAsync();
        }
    }

    [Fact]
    public async Task ModelThatNeverDownloads_SaysSoAfterOneRetry()
    {
        var page = await NoServiceWorkerPageAsync();
        var tries = 0;
        await page.RouteAsync(new Regex(@"/models/wasb_tennis\.onnx$"), async route =>
        {
            Interlocked.Increment(ref tries);
            await route.AbortAsync("internetdisconnected");
        });
        try
        {
            await page.GotoAsync($"{fixture.BaseUrl}/lab", new PageGotoOptions { WaitUntil = WaitUntilState.NetworkIdle });
            await page.Locator("#lab-video-file").SetInputFilesAsync(Clip());
            await page.Locator("[data-testid='btn-analyse']").ClickAsync();
            var status = page.Locator("[data-testid='import-status']");
            await Assertions.Expect(status).ToContainTextAsync("could not be downloaded", new() { Timeout = 120_000 });
            output.WriteLine($"tries {tries}: {await status.InnerTextAsync()}");
            Assert.StartsWith("The analysis failed: The ball model could not be downloaded", await status.InnerTextAsync());
            Assert.Equal(6, tries); // three tries per analysis, one automatic retry of the analysis
        }
        finally
        {
            await page.Context.CloseAsync();
        }
    }

    [Fact]
    public async Task PhoneCap_Analyses60FpsAt30()
    {
        var page = await fixture.Browser.NewPageAsync();
        try
        {
            await page.GotoAsync($"{fixture.BaseUrl}/lab?fps=30", new PageGotoOptions { WaitUntil = WaitUntilState.NetworkIdle });
            await page.Locator("#lab-video-file").SetInputFilesAsync(Clip());
            await page.Locator("[data-testid='btn-analyse']").ClickAsync();
            await page.Locator("[data-testid='seed-panel']").WaitForAsync(Long);
            var status = await page.Locator("[data-testid='import-status']").InnerTextAsync();
            output.WriteLine(status);
            Assert.StartsWith("Measured 1 serve", status);
            Assert.Matches(@"the 59 fps video was analysed at (29|30) fps", status);
        }
        finally
        {
            await page.CloseAsync();
        }
    }

    [Fact]
    public async Task Iphone_RunsCpuModelsAt30Fps_WithoutLoadingTheGpuEngine()
    {
        await using var context = await fixture.Browser.NewContextAsync(new()
        {
            UserAgent = "Mozilla/5.0 (iPhone; CPU iPhone OS 26_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/26.1 Mobile/15E148 Safari/604.1"
        });
        var page = await context.NewPageAsync();
        var engines = new List<string>();
        context.Request += (_, r) =>
        {
            if (r.Url.Contains("/lib/ort/", StringComparison.Ordinal))
                lock (engines) engines.Add(r.Url[(r.Url.LastIndexOf('/') + 1)..]);
        };
        await page.GotoAsync($"{fixture.BaseUrl}/lab", new PageGotoOptions { WaitUntil = WaitUntilState.NetworkIdle });
        await page.Locator("#lab-video-file").SetInputFilesAsync(Clip());
        await page.Locator("[data-testid='btn-analyse']").ClickAsync();
        await page.Locator("[data-testid='seed-panel']").WaitForAsync(Long);
        var status = await page.Locator("[data-testid='import-status']").InnerTextAsync();
        output.WriteLine($"{string.Join(", ", engines)} | {status}");
        Assert.StartsWith("Measured 1 serve", status);
        Assert.Matches(@"analysed at (29|30) fps", status);
        Assert.Contains("ort.wasm.min.mjs", engines);
        Assert.DoesNotContain(engines, e => e.Contains("webgpu", StringComparison.Ordinal) || e.Contains("asyncify", StringComparison.Ordinal));
    }

    // Playwright routes do not see requests a service worker answers (coi-sw.js), so the download tests run without it.
    private async Task<IPage> NoServiceWorkerPageAsync()
    {
        var context = await fixture.Browser.NewContextAsync(new() { ServiceWorkers = ServiceWorkerPolicy.Block });
        return await context.NewPageAsync();
    }

    [Fact]
    public async Task ServiceWorker_IsolatesThePage_ForThreadedModels()
    {
        await using var context = await fixture.Browser.NewContextAsync();
        var page = await context.NewPageAsync();
        await page.GotoAsync($"{fixture.BaseUrl}/lab");
        await page.Locator("[data-testid='btn-analyse']").WaitForAsync(Long);
        Assert.True(await page.EvaluateAsync<bool>("() => crossOriginIsolated"));
        await page.Locator("#lab-video-file").SetInputFilesAsync(Clip());
        await page.Locator("[data-testid='btn-analyse']").ClickAsync();
        await page.Locator("[data-testid='seed-panel']").WaitForAsync(Long);
        var status = await page.Locator("[data-testid='import-status']").InnerTextAsync();
        output.WriteLine(status);
        Assert.StartsWith("Measured 1 serve", status);
    }

    private static Task DropFirstAsync(IPage page, Regex url, List<string> dropped)
    {
        var done = 0;
        return page.RouteAsync(url, async route =>
        {
            if (Interlocked.Exchange(ref done, 1) == 0)
            {
                lock (dropped) dropped.Add(route.Request.Url[(route.Request.Url.LastIndexOf('/') + 1)..]);
                await route.AbortAsync("connectionreset");
            }
            else
            {
                await route.ContinueAsync();
            }
        });
    }
}
