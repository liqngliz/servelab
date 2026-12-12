using System.Text.Json;
using Microsoft.Playwright;
using ServeLab.Validation;
using Xunit.Abstractions;

namespace ServeLab.E2E;

[Collection(WebAppCollection.Name)]
public sealed class GpuLossE2ETests(ServeLabWebFixture fixture, ITestOutputHelper output)
{
    private static readonly LocatorWaitForOptions Long = new() { Timeout = 300_000 };

    [Fact]
    public async Task LostWebGpuDevice_MidAnalysis_FinishesOnWebAssembly()
    {
        var paths = ValidationPaths.Discover();
        var clip = Directory.GetFiles(paths.ClipsBlurredDir, "practice_01_*.mp4").Single();
        var page = await fixture.Browser.NewPageAsync();
        page.Console += (_, msg) =>
        {
            if (msg.Type is "error" or "warning")
                output.WriteLine($"console {msg.Type}: {msg.Text}");
        };
        page.PageError += (_, err) => output.WriteLine($"page error: {err}");
        page.Crash += (_, _) => output.WriteLine("page crashed");
        try
        {
            var url = $"{fixture.BaseUrl}/diagnostics/pipeline?mode=clip&backend=webgpu";

            async Task<double> RunAsync(bool loseGpu)
            {
                await page.GotoAsync(url, new PageGotoOptions { WaitUntil = WaitUntilState.NetworkIdle });
                await page.Locator("#pipeline-file").SetInputFilesAsync(clip);
                await page.Locator("[data-testid='btn-pipeline-run']").ClickAsync();
                if (loseGpu)
                {
                    // Destroy the device once ORT has created it (the first WebGPU session exists).
                    var destroyed = false;
                    for (var i = 0; i < 600 && !destroyed; i++)
                    {
                        var r = await page.EvaluateAsync<string>("async () => JSON.stringify(await (await import('./js/mediaInterop.js')).loseGpuForTest())");
                        destroyed = r.Contains("\"destroyed\":true", StringComparison.Ordinal);
                        if (!destroyed) await page.WaitForTimeoutAsync(50);
                    }
                    Assert.True(destroyed, "The WebGPU device was never created.");
                }
                await page.Locator("[data-testid='pipeline-status']").Filter(new() { HasTextRegex = new("^Done") }).WaitForAsync(Long);
                var status = await page.Locator("[data-testid='pipeline-status']").InnerTextAsync();
                Assert.True(status == "Done.", $"{status} {await page.Locator("[data-testid='pipeline-report']").InnerTextAsync()}");
                if (loseGpu)
                {
                    var gpu = await page.EvaluateAsync<string>("async () => JSON.stringify(await (await import('./js/mediaInterop.js')).gpuStatus())");
                    output.WriteLine($"GPU status after loss: {gpu}");
                    Assert.Contains("\"gpuLost\":true", gpu, StringComparison.Ordinal);
                }
                using var doc = JsonDocument.Parse(await page.Locator("[data-testid='pipeline-report']").InnerTextAsync());
                return doc.RootElement.GetProperty("result").GetProperty("SpeedKmh").GetDouble();
            }

            var normal = await RunAsync(loseGpu: false);
            var recovered = await RunAsync(loseGpu: true);
            output.WriteLine($"WebGPU {normal:F1} km/h, after device loss {recovered:F1} km/h");
            Assert.InRange(recovered, normal * 0.95, normal * 1.05);
        }
        finally
        {
            await page.CloseAsync();
        }
    }
}
