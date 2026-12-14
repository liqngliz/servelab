using System.Text.Json;
using Microsoft.Playwright;
using ServeLab.Validation;
using Xunit.Abstractions;

namespace ServeLab.E2E;

/// <summary>
/// Safari on iPhone failed analyses with "AudioDecoder is not configured" (14 Dec 2026). Audio is optional: a broken
/// WebCodecs audio decoder falls back to Web Audio, and with no audio at all the analysis still finishes.
/// </summary>
[Collection(WebAppCollection.Name)]
public sealed class AudioFallbackE2ETests(ServeLabWebFixture fixture, ITestOutputHelper output)
{
    private static readonly LocatorWaitForOptions Long = new() { Timeout = 300_000 };

    [Fact]
    public async Task BrokenAudioDecoder_FallsBackToWebAudio_OrFinishesWithoutAudio()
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

            async Task<(double? Speed, string? Note)> RunAsync(string? breakMode)
            {
                await page.GotoAsync(url, new PageGotoOptions { WaitUntil = WaitUntilState.NetworkIdle });
                if (breakMode is not null)
                    await page.EvaluateAsync($"async () => (await import('./js/mediaInterop.js')).breakAudioForTest('{breakMode}')");
                await page.Locator("#pipeline-file").SetInputFilesAsync(clip);
                await page.Locator("[data-testid='btn-pipeline-run']").ClickAsync();
                await page.Locator("[data-testid='pipeline-status']").Filter(new() { HasTextRegex = new("^(Done|Failed|The analysis failed)") }).WaitForAsync(Long);
                var status = await page.Locator("[data-testid='pipeline-status']").InnerTextAsync();
                Assert.True(status == "Done.", $"{breakMode}: {status}");
                var note = await page.EvaluateAsync<string?>("async () => (await import('./js/mediaInterop.js')).lastAudioNoteForTest()");
                using var doc = JsonDocument.Parse(await page.Locator("[data-testid='pipeline-report']").InnerTextAsync());
                var speed = doc.RootElement.GetProperty("result").GetProperty("SpeedKmh");
                return (speed.ValueKind == JsonValueKind.Number ? speed.GetDouble() : null, note);
            }

            var normal = await RunAsync(null);
            var webAudio = await RunAsync("webcodecs");
            output.WriteLine($"AAC piece length minus expected (samples): {await page.EvaluateAsync<string>("async () => JSON.stringify((await import('./js/mediaInterop.js')).pieceDiffsForTest())")}");
            var none = await RunAsync("all");
            output.WriteLine($"WebCodecs audio: {normal.Speed:F1} km/h ({normal.Note}) | Web Audio: {webAudio.Speed:F1} km/h ({webAudio.Note}) | no audio: {none.Speed:F1} km/h ({none.Note})");
            Assert.Equal("webcodecs", normal.Note);
            Assert.Contains("used Web Audio", webAudio.Note);
            Assert.Contains("audio not decoded", none.Note);
            Assert.NotNull(normal.Speed);
            Assert.NotNull(webAudio.Speed);
            Assert.NotNull(none.Speed);
            Assert.InRange(webAudio.Speed!.Value, normal.Speed!.Value * 0.95, normal.Speed.Value * 1.05);
        }
        finally
        {
            await page.CloseAsync();
        }
    }
}
