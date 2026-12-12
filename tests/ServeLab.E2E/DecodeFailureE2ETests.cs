using System.Text.Json;
using Microsoft.Playwright;
using ServeLab.Validation;
using Xunit.Abstractions;

namespace ServeLab.E2E;

[Collection(WebAppCollection.Name)]
public sealed class DecodeFailureE2ETests(ServeLabWebFixture fixture, ITestOutputHelper output)
{
    private static readonly LocatorWaitForOptions Long = new() { Timeout = 300_000 };

    [Fact]
    public async Task HardwareDecodeError_MidAnalysis_FinishesWithSoftwareDecoding()
    {
        var paths = ValidationPaths.Discover();
        var clip = Directory.GetFiles(paths.ClipsBlurredDir, "practice_01_*.mp4").Single();
        var page = await fixture.Browser.NewPageAsync();
        page.Console += (_, msg) =>
        {
            if (msg.Type is "warning" or "error")
                output.WriteLine($"console {msg.Type}: {msg.Text}");
        };
        try
        {
            var url = $"{fixture.BaseUrl}/diagnostics/pipeline?mode=clip&backend=webgpu";

            async Task<double> RunAsync(bool corrupt)
            {
                await page.GotoAsync(url, new PageGotoOptions { WaitUntil = WaitUntilState.NetworkIdle });
                await page.Locator("#pipeline-file").SetInputFilesAsync(clip);
                await page.Locator("[data-testid='btn-pipeline-run']").ClickAsync();
                if (corrupt)
                {
                    // Arm the hook as soon as the media session exists, before the first frame decodes.
                    var armed = false;
                    for (var i = 0; i < 1000 && !armed; i++)
                    {
                        armed = await page.EvaluateAsync<int>("async () => (await (await import('./js/mediaInterop.js')).failNextDecodeForTest()).length") > 0;
                        if (!armed) await page.WaitForTimeoutAsync(10);
                    }
                    Assert.True(armed, "No media session opened.");
                }
                await page.Locator("[data-testid='pipeline-status']").Filter(new() { HasTextRegex = new("^Done") }).WaitForAsync(Long);
                var status = await page.Locator("[data-testid='pipeline-status']").InnerTextAsync();
                Assert.True(status == "Done.", $"{status} {await page.Locator("[data-testid='pipeline-report']").InnerTextAsync()}");
                if (corrupt)
                {
                    var s = await page.EvaluateAsync<string>("async () => JSON.stringify((await import('./js/mediaInterop.js')).gpuStatus())");
                    output.WriteLine($"Decode status: {s}");
                    Assert.Contains("\"decodeInSoftware\":true", s, StringComparison.Ordinal);
                }
                using var doc = JsonDocument.Parse(await page.Locator("[data-testid='pipeline-report']").InnerTextAsync());
                return doc.RootElement.GetProperty("result").GetProperty("SpeedKmh").GetDouble();
            }

            var normal = await RunAsync(corrupt: false);
            var recovered = await RunAsync(corrupt: true);
            output.WriteLine($"Hardware decode {normal:F1} km/h, after a decode error {recovered:F1} km/h");
            Assert.InRange(recovered, normal * 0.95, normal * 1.05);
        }
        finally
        {
            await page.CloseAsync();
        }
    }
}
