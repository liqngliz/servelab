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
        var page = await fixture.Browser.NewPageAsync();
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
            await page.CloseAsync();
        }
    }

    [Fact]
    public async Task ModelThatNeverDownloads_SaysSoAfterOneRetry()
    {
        var page = await fixture.Browser.NewPageAsync();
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
            await page.CloseAsync();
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
