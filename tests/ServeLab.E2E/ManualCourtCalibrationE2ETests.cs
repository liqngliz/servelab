using System.Globalization;
using Microsoft.Playwright;
using ServeLab.Validation;
using Xunit.Abstractions;

namespace ServeLab.E2E;

/// <summary>
/// Manual court calibration on a portrait crop the automatic detector misfits (14 Dec 2026): the upload is withheld,
/// the player places seven landmarks, the fit is accepted, and the reanalysis measures the serve.
/// Landmarks: serve-app-handoff/portrait-check/practice-centred-example.csv (720x1280 crop at x 280 of practice 05).
/// </summary>
[Collection(WebAppCollection.Name)]
public sealed class ManualCourtCalibrationE2ETests(ServeLabWebFixture fixture, ITestOutputHelper output)
{
    private static readonly LocatorWaitForOptions Long = new() { Timeout = 600_000 };

    private static readonly (string Id, double U, double V)[] Taps =
    [
        ("near-centre-mark", 177, 779), ("near-service-t", 260, 663), ("far-doubles-left", 131, 579.5),
        ("far-doubles-right", 502, 580.5), ("net-strap", 293, 563), ("far-service-t", 310, 593), ("near-service-right", 617, 664),
    ];

    [Fact]
    public async Task PortraitCrop_ManualLandmarks_MeasureTheServe()
    {
        var paths = ValidationPaths.Discover();
        var source = Directory.GetFiles(paths.ClipsBlurredDir, "practice_05_*.mp4").Single();
        var dir = Directory.CreateTempSubdirectory("servelab-portrait-");
        var clip = Path.Combine(dir.FullName, "portrait.mp4");
        var psi = new System.Diagnostics.ProcessStartInfo("ffmpeg") { RedirectStandardError = true, UseShellExecute = false };
        foreach (var a in new[] { "-loglevel", "error", "-y", "-i", source, "-vf", "crop=720:720:280:0,pad=720:1280:0:280",
                     "-fps_mode", "passthrough", "-c:v", "libx264", "-preset", "veryfast", "-crf", "12", "-pix_fmt", "yuv420p", "-c:a", "copy", clip })
            psi.ArgumentList.Add(a);
        using (var ff = System.Diagnostics.Process.Start(psi)!)
        {
            var err = await ff.StandardError.ReadToEndAsync();
            await ff.WaitForExitAsync();
            Assert.True(ff.ExitCode == 0, $"ffmpeg failed: {err}");
        }

        var page = await fixture.Browser.NewPageAsync(new() { ViewportSize = new() { Width = 900, Height = 1400 } });
        try
        {
            await page.GotoAsync($"{fixture.BaseUrl}/lab", new PageGotoOptions { WaitUntil = WaitUntilState.NetworkIdle });
            await page.Locator("#lab-video-file").SetInputFilesAsync(clip);
            await page.Locator("[data-testid='btn-analyse']").ClickAsync();
            await page.Locator("[data-testid='btn-calibrate-court']").WaitForAsync(Long);
            var autoStatus = await page.Locator("[data-testid='import-status']").InnerTextAsync();
            output.WriteLine($"Automatic: {autoStatus}");
            Assert.Equal(0, await page.Locator("[data-testid='seed-panel']").CountAsync());

            await page.Locator("[data-testid='btn-calibrate-court']").ClickAsync();
            var overlay = page.Locator("[data-testid='court-calib-overlay']");
            await overlay.WaitForAsync();
            var box = (await overlay.BoundingBoxAsync())!;
            foreach (var (id, u, v) in Taps)
            {
                await page.Locator($"[data-testid='lm-{id}']").ClickAsync();
                await overlay.ClickAsync(new() { Position = new() { X = (float)(u / 720.0 * box.Width), Y = (float)(v / 1280.0 * box.Height) } });
            }
            await page.Locator("[data-testid='btn-calib-fit']").ClickAsync();
            var fitStatus = await page.Locator("[data-testid='court-calib-status']").InnerTextAsync();
            output.WriteLine($"Fit: {fitStatus}");
            Assert.StartsWith("Court fitted", fitStatus);
            Assert.True(await page.Locator(".court-calib-line.ok").CountAsync() >= 9, "Expected the fitted court drawn over the frame.");

            await page.Locator("[data-testid='btn-calib-apply']").ClickAsync();
            await page.Locator("[data-testid='seed-panel']").WaitForAsync(Long);
            var status = await page.Locator("[data-testid='import-status']").InnerTextAsync();
            var seedSpeed = await page.Locator("#seed-speed").InnerTextAsync();
            output.WriteLine($"Manual: {status} | seed {seedSpeed}");
            Assert.StartsWith("Using your court calibration. Measured 1 serve", status);
            var kmh = double.Parse(seedSpeed.Split(' ')[0], CultureInfo.InvariantCulture);
            // Landscape original: 164.9 km/h; native prototype with these landmarks: 161.3 km/h.
            Assert.InRange(kmh, 164.9 * 0.9, 164.9 * 1.1);
        }
        finally
        {
            await page.CloseAsync();
            dir.Delete(recursive: true);
        }
    }
}
