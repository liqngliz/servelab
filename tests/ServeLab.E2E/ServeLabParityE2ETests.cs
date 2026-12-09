using Microsoft.Playwright;
using ServeLab.Core.Physics;
using Xunit.Abstractions;

namespace ServeLab.E2E;

[Collection(WebAppCollection.Name)]
public sealed class ServeLabParityE2ETests(ServeLabWebFixture fixture, ITestOutputHelper output)
{
    [Fact]
    public async Task ServeLab_AllSixPresets_MatchReferenceServeLabHtmlAndStayOffline()
    {
        var refHtmlPath = Path.Combine(fixture.RepoRoot, "reference", "serve_lab.html");
        Assert.True(File.Exists(refHtmlPath), $"Missing {refHtmlPath}");
        var refUrl = new Uri(refHtmlPath).AbsoluteUri;

        var refPage = await fixture.Browser.NewPageAsync();
        var blazorPage = await fixture.Browser.NewPageAsync();
        try
        {
            // Prevent reference serve_lab.html from stalling on external Google Fonts CDN during offline test.
            await refPage.RouteAsync("https://fonts.googleapis.com/**", r => r.AbortAsync());
            await refPage.RouteAsync("https://fonts.gstatic.com/**", r => r.AbortAsync());

            var consoleErrors = new List<string>();
            var pageErrors = new List<string>();
            var httpFailures = new List<string>();
            var externalRequests = new List<string>();

            blazorPage.Console += (_, msg) =>
            {
                if (msg.Type is "error")
                    consoleErrors.Add(msg.Text);
            };
            blazorPage.PageError += (_, err) => pageErrors.Add(err);
            blazorPage.Request += (_, req) =>
            {
                if (!req.Url.StartsWith(fixture.BaseUrl, StringComparison.Ordinal) &&
                    !req.Url.StartsWith("data:", StringComparison.Ordinal) &&
                    !req.Url.StartsWith("blob:", StringComparison.Ordinal))
                {
                    externalRequests.Add(req.Url);
                }
            };
            blazorPage.Response += (_, res) =>
            {
                if (res.Status >= 400)
                    httpFailures.Add($"{res.Status} {res.Url}");
            };

            await refPage.GotoAsync(refUrl, new PageGotoOptions { WaitUntil = WaitUntilState.DOMContentLoaded });
            await refPage.Locator("#rTh").WaitForAsync(new LocatorWaitForOptions { Timeout = 10_000 });
            await refPage.Locator("#reset").ClickAsync();

            await blazorPage.GotoAsync($"{fixture.BaseUrl}/lab", new PageGotoOptions { WaitUntil = WaitUntilState.NetworkIdle });
            await blazorPage.Locator("#rTh").WaitForAsync(new LocatorWaitForOptions { Timeout = 15_000 });
            await blazorPage.Locator("#reset").ClickAsync();

            output.WriteLine("| Preset | Reference Angle | Razor Angle | Reference Window/In | Razor Window/In | Ref In% | Razor In% |");
            output.WriteLine("|---|---|---|---|---|---|---|");

            for (var i = 0; i < ServeLabSolver.Presets.Count; i++)
            {
                var presetName = ServeLabSolver.Presets[i].Name;
                await refPage.Locator($"#presets button[data-p='{i}']").ClickAsync();
                await blazorPage.Locator($"#presets button[data-p='{i}']").ClickAsync();

                var refTh = (await refPage.Locator("#rTh").InnerTextAsync()).Trim();
                var refTitle = (await refPage.Locator("#mTitle").InnerTextAsync()).Trim();
                var refIn = (await refPage.Locator("#pIn").InnerTextAsync()).Trim();

                var blzTh = (await blazorPage.Locator("#rTh").InnerTextAsync()).Trim();
                var blzTitle = (await blazorPage.Locator("#mTitle").InnerTextAsync()).Trim();
                var blzIn = (await blazorPage.Locator("#pIn").InnerTextAsync()).Trim();

                output.WriteLine($"| {presetName} | {refTh} | {blzTh} | {refTitle} | {blzTitle} | {refIn} | {blzIn} |");

                Assert.Equal(refTh, blzTh);
                Assert.Equal(refTitle, blzTitle);
                Assert.Equal(refIn, blzIn);
            }

            // Interactive checks: pin serve, switch surface, reset restores default 1 pin.
            await blazorPage.Locator("#pin").ClickAsync();
            Assert.Equal(2, await blazorPage.Locator("#pinRows tr").CountAsync());

            await blazorPage.Locator("#surf button[data-s='clay']").ClickAsync();
            Assert.Equal("true", await blazorPage.Locator("#surf button[data-s='clay']").GetAttributeAsync("aria-pressed"));

            await blazorPage.Locator("#reset").ClickAsync();
            Assert.Equal(1, await blazorPage.Locator("#pinRows tr").CountAsync());

            // Slow-serve regression check in Razor UI: 45 km/h, 0 rpm, 4.5 m inside, +-1.8 deg -> ~25.2 deg up, ~99% in, long 0%.
            await blazorPage.Locator("#kmh").FillAsync("45");
            await blazorPage.Locator("#rpm").FillAsync("0");
            await blazorPage.Locator("#depth").FillAsync("4.5");
            await blazorPage.Locator("#sig").FillAsync("1.8");
            Assert.Equal("25.2° up", (await blazorPage.Locator("#rTh").InnerTextAsync()).Trim());
            Assert.Equal("99%", (await blazorPage.Locator("#pIn").InnerTextAsync()).Trim());
            Assert.Contains("long 0%", (await blazorPage.Locator("#pSplit").InnerTextAsync()).Trim(), StringComparison.Ordinal);

            Assert.False(await blazorPage.Locator("#blazor-error-ui").IsVisibleAsync());
            Assert.Empty(externalRequests);
            Assert.Empty(pageErrors);
            Assert.Empty(consoleErrors);
            Assert.Empty(httpFailures);
        }
        finally
        {
            await refPage.CloseAsync();
            await blazorPage.CloseAsync();
        }
    }

    [Fact]
    public async Task ServeLab_SpeedCalibrationAppliesByDefaultAndCanBeTurnedOff()
    {
        var page = await fixture.Browser.NewPageAsync();
        try
        {
            await page.GotoAsync($"{fixture.BaseUrl}/lab", new PageGotoOptions { WaitUntil = WaitUntilState.NetworkIdle });
            await page.Locator(".lab-calibration summary").ClickAsync();

            var useCalibration = page.GetByRole(AriaRole.Checkbox, new() { Name = "Use calibration" });
            var speed = page.Locator("#oKmh");
            var target = page.Locator("#speed-calibration-target");
            var add = page.GetByRole(AriaRole.Button, new() { Name = "Add pair" });
            await Assertions.Expect(useCalibration).ToBeCheckedAsync();

            await AddReadingsAsync("200", "160");
            await Assertions.Expect(speed).ToContainTextAsync("160 km/h");
            await AddReadingsAsync("100", "100");
            await AddReadingsAsync("150", "105");
            await target.FillAsync("150");
            await target.PressAsync("Tab");
            await Assertions.Expect(speed).ToContainTextAsync("120 km/h");
            var calibratedAngle = await page.Locator("#rTh").InnerTextAsync();

            await useCalibration.UncheckAsync();
            await Assertions.Expect(speed).ToContainTextAsync("150 km/h");
            Assert.NotEqual(calibratedAngle, await page.Locator("#rTh").InnerTextAsync());
            await useCalibration.CheckAsync();
            await Assertions.Expect(speed).ToContainTextAsync("120 km/h");
            await Assertions.Expect(page.Locator("#rTh")).ToHaveTextAsync(calibratedAngle);

            await page.Locator("#kmh").FillAsync("130");
            await Assertions.Expect(speed).ToContainTextAsync("130 km/h");
            await Assertions.Expect(target).ToHaveValueAsync("");

            await page.ReloadAsync(new PageReloadOptions { WaitUntil = WaitUntilState.NetworkIdle });
            await page.Locator(".lab-calibration summary").ClickAsync();
            await Assertions.Expect(useCalibration).ToBeCheckedAsync();
            await Assertions.Expect(page.Locator(".lab-calibration-readings li")).ToHaveCountAsync(0);
            await Assertions.Expect(speed).ToContainTextAsync("130 km/h");

            async Task AddReadingsAsync(string fitted, string reference)
            {
                await page.Locator("#speed-calibration-fit").FillAsync(fitted);
                await page.Locator("#speed-calibration-reference").FillAsync(reference);
                await add.ClickAsync();
            }
        }
        finally
        {
            await page.CloseAsync();
        }
    }

}
