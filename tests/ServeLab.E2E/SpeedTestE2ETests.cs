using System.Globalization;
using Microsoft.Playwright;
using Xunit.Abstractions;

namespace ServeLab.E2E;

[Collection(WebAppCollection.Name)]
public sealed class SpeedTestE2ETests(ServeLabWebFixture fixture, ITestOutputHelper output)
{
    [Fact]
    public async Task SpeedTest_DecodeAndWasbInference_RunsWebCodecsWebGpuAndWasmInChrome()
    {
        var parent = Directory.GetParent(fixture.RepoRoot)!.FullName;
        var dataRoot = Path.Combine(parent, "serve-app-handoff", "servelab-data");
        var videoPath = Path.Combine(dataRoot, "converted", "h264-1080p30", "serve-001.mp4");
        var modelPath = Path.Combine(dataRoot, "models", "wasb_tennis.onnx");

        Assert.True(File.Exists(videoPath), $"Missing 1080p30 test clip at {videoPath}. Run ServeLab.Validation first.");
        Assert.True(File.Exists(modelPath), $"Missing WASB ONNX model at {modelPath} (copied to wwwroot/models at build).");

        var page = await fixture.Browser.NewPageAsync();
        try
        {
            var consoleErrors = new List<string>();
            var pageErrors = new List<string>();
            var httpFailures = new List<string>();

            page.Console += (_, msg) =>
            {
                if (msg.Type is "error")
                    consoleErrors.Add(msg.Text);
            };
            page.PageError += (_, err) => pageErrors.Add(err);
            page.Response += (_, res) =>
            {
                if (res.Status >= 400)
                    httpFailures.Add($"{res.Status} {res.Url}");
            };

            await page.GotoAsync($"{fixture.BaseUrl}/speedtest", new PageGotoOptions { WaitUntil = WaitUntilState.NetworkIdle });
            await page.Locator("[data-testid='capabilities']").WaitForAsync(new LocatorWaitForOptions { Timeout = 15_000 });

            await page.Locator("#speedtest-video-file").SetInputFilesAsync(videoPath);
            // No model picked: the page uses the built-in wasb_tennis.onnx shipped under wwwroot/models.
            await Assertions.Expect(page.Locator("[data-testid='model-built-in']")).ToBeVisibleAsync();
            await page.Locator("[data-testid='btn-run-all']").ClickAsync();

            await page.Locator("[data-testid='status']")
                .Filter(new LocatorFilterOptions { HasText = "All benchmarks finished." })
                .WaitForAsync(new LocatorWaitForOptions { Timeout = 120_000 });

            var capsText = (await page.Locator("[data-testid='capabilities']").InnerTextAsync()).Trim();
            var decodeRow = (await page.Locator("[data-testid='row-decode']").InnerTextAsync()).Trim();
            var webGpuRow = (await page.Locator("[data-testid='row-webgpu']").InnerTextAsync()).Trim();
            var wasmRow = (await page.Locator("[data-testid='row-wasm']").InnerTextAsync()).Trim();
            var simRow = (await page.Locator("[data-testid='row-physics-sim']").InnerTextAsync()).Trim();
            var winRow = (await page.Locator("[data-testid='row-physics-window']").InnerTextAsync()).Trim();

            output.WriteLine("=== /speedtest Desktop Chrome Results ===");
            output.WriteLine(capsText);
            output.WriteLine($"DECODE: {decodeRow}");
            output.WriteLine($"WEBGPU: {webGpuRow}");
            output.WriteLine($"WASM:   {wasmRow}");
            output.WriteLine($"SIM:    {simRow}");
            output.WriteLine($"WINDOW: {winRow}");
            output.WriteLine($"FIT:    {(await page.Locator("[data-testid='row-physics-fit']").InnerTextAsync()).Trim()}");
            if (consoleErrors.Count > 0) output.WriteLine("CONSOLE ERRORS: " + string.Join(" | ", consoleErrors));
            if (pageErrors.Count > 0) output.WriteLine("PAGE ERRORS: " + string.Join(" | ", pageErrors));
            if (httpFailures.Count > 0) output.WriteLine("HTTP FAILURES: " + string.Join(" | ", httpFailures));

            Assert.True(await page.Locator("[data-testid='ten-minute-estimate']").IsVisibleAsync(),
                $"Estimate missing. DECODE=[{decodeRow}] WEBGPU=[{webGpuRow}] WASM=[{wasmRow}] CONSOLE=[{string.Join("; ", consoleErrors)}] HTTP=[{string.Join("; ", httpFailures)}]");
            var estimateText = (await page.Locator("[data-testid='ten-minute-estimate']").InnerTextAsync()).Trim();
            output.WriteLine(estimateText);

            var decodeMs = double.Parse((await page.Locator("[data-testid='decode-ms-per-frame']").InnerTextAsync()).Trim(), CultureInfo.InvariantCulture);
            var wasmMs = double.Parse((await page.Locator("[data-testid='wasm-ms-per-frame']").InnerTextAsync()).Trim(), CultureInfo.InvariantCulture);
            var simMs = double.Parse((await page.Locator("[data-testid='physics-sim-ms']").InnerTextAsync()).Trim(), CultureInfo.InvariantCulture);
            var winMs = double.Parse((await page.Locator("[data-testid='physics-window-ms']").InnerTextAsync()).Trim(), CultureInfo.InvariantCulture);

            Assert.True(decodeMs > 0, $"Expected positive decode ms/frame, got {decodeMs}");
            Assert.True(wasmMs > 0, $"Expected positive WASM inference ms/frame, got {wasmMs}");
            Assert.True(simMs > 0, $"Expected positive physics sim ms, got {simMs}");
            Assert.True(winMs > 0, $"Expected positive physics window ms, got {winMs}");
            var fitMs = double.Parse((await page.Locator("[data-testid='physics-fit-ms']").InnerTextAsync()).Trim(), CultureInfo.InvariantCulture);
            Assert.True(fitMs > 0, $"Expected positive physics fit ms, got {fitMs}");

            if (capsText.Contains("WebGPU: Available", StringComparison.Ordinal))
            {
                var webGpuMs = double.Parse((await page.Locator("[data-testid='webgpu-ms-per-frame']").InnerTextAsync()).Trim(), CultureInfo.InvariantCulture);
                Assert.True(webGpuMs > 0, $"Expected positive WebGPU inference ms/frame, got {webGpuMs}");
            }

            Assert.False(await page.Locator("#blazor-error-ui").IsVisibleAsync());
            Assert.Empty(pageErrors);
            Assert.Empty(consoleErrors);
            Assert.Empty(httpFailures);
        }
        finally
        {
            await page.CloseAsync();
        }
    }
}
