using Microsoft.Playwright;
using ServeLab.Validation;
using Xunit.Abstractions;

namespace ServeLab.E2E;

/// <summary>
/// Safari on iPhone killed the tab during an analysis ("A problem repeatedly occurred", 14 Dec 2026). A breadcrumb
/// left by the killed run makes the next run avoid that stage: no sound after an audio-stage crash, CPU models after
/// any other stage.
/// </summary>
[Collection(WebAppCollection.Name)]
public sealed class CrashRecoveryE2ETests(ServeLabWebFixture fixture, ITestOutputHelper output)
{
    private static readonly LocatorWaitForOptions Long = new() { Timeout = 600_000 };

    [Theory]
    [InlineData("audio-webaudio", "skips the sound", "servelab.audioMode", "off")]
    [InlineData("analysis:Finding serves", "runs the models on the CPU", "servelab.cpuModels", "1")]
    public async Task CrumbFromAKilledRun_AvoidsThatStage(string crumb, string expectedNote, string flag, string flagValue)
    {
        var paths = ValidationPaths.Discover();
        var clip = Directory.GetFiles(paths.ClipsBlurredDir, "practice_01_*.mp4").Single();
        var page = await fixture.Browser.NewPageAsync();
        try
        {
            await page.GotoAsync($"{fixture.BaseUrl}/lab", new PageGotoOptions { WaitUntil = WaitUntilState.NetworkIdle });
            await page.EvaluateAsync($"() => localStorage.setItem('servelab.crumb', JSON.stringify({{ name: '{crumb}', t: Date.now() }}))");
            await page.Locator("#lab-video-file").SetInputFilesAsync(clip);
            await page.Locator("[data-testid='btn-analyse']").ClickAsync();
            await page.Locator("[data-testid='seed-panel']").WaitForAsync(Long);
            var status = await page.Locator("[data-testid='import-status']").InnerTextAsync();
            output.WriteLine($"{crumb}: {status}");
            Assert.Contains(expectedNote, status);
            Assert.Equal(flagValue, await page.EvaluateAsync<string?>($"() => localStorage.getItem('{flag}')"));
            Assert.Null(await page.EvaluateAsync<string?>("() => localStorage.getItem('servelab.crumb')"));
        }
        finally
        {
            await page.CloseAsync();
        }
    }
}
