using System.Globalization;
using Microsoft.Playwright;
using ServeLab.Core.Physics;
using Xunit.Abstractions;

namespace ServeLab.E2E;

[Collection(WebAppCollection.Name)]
public sealed class ServeLabParityE2ETests(ServeLabWebFixture fixture, ITestOutputHelper output)
{
    [Fact]
    public async Task ServeLab_AllPresets_MatchReferenceServeLabHtmlAndStayOffline()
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
                    consoleErrors.Add($"{msg.Text} [{msg.Location}]");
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

            // Reference preset with the same values: Rec flat = "Your flat 1st" (0), Rec kick = "Your full-brush 1st" (1),
            // Pro flat (4), Pro kick (5).
            int[] referenceIndex = [0, 1, 4, 5];
            Assert.Equal(referenceIndex.Length, ServeLabSolver.Presets.Count);
            for (var i = 0; i < ServeLabSolver.Presets.Count; i++)
            {
                var presetName = ServeLabSolver.Presets[i].Name;
                await refPage.Locator($"#presets button[data-p='{referenceIndex[i]}']").ClickAsync();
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

            await blazorPage.Locator("#presets button[data-p='0']").ClickAsync();
            await Assertions.Expect(blazorPage.Locator("#impact-speed")).ToContainTextAsync("120.0 km/h");
            var travel = await ReadKmhAsync(blazorPage, "#travel-speed");
            var bounce = await ReadKmhAsync(blazorPage, "#bounce-speed");
            Assert.Equal(102.6, travel);
            Assert.True(120.0 > travel && travel > bounce);
            await Assertions.Expect(blazorPage.Locator("#travel-bounce-weight")).ToHaveCountAsync(0);
            await Assertions.Expect(blazorPage.Locator("#video-results-title")).ToHaveCountAsync(0);

            // Interactive checks: no automatic comparison serve; pin serve, switch surface, reset clears pins.
            await Assertions.Expect(blazorPage.Locator("#pinRows")).ToContainTextAsync("No pinned serves yet.");
            await blazorPage.Locator("#pin").ClickAsync();
            await Assertions.Expect(blazorPage.Locator("#pinRows tr")).ToHaveCountAsync(1);
            await Assertions.Expect(blazorPage.Locator("#pinRows")).Not.ToContainTextAsync("No pinned serves yet.");

            await blazorPage.Locator("#surf button[data-s='clay']").ClickAsync();
            Assert.Equal("true", await blazorPage.Locator("#surf button[data-s='clay']").GetAttributeAsync("aria-pressed"));

            await blazorPage.Locator("#reset").ClickAsync();
            await Assertions.Expect(blazorPage.Locator("#pinRows")).ToContainTextAsync("No pinned serves yet.");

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
            Assert.Empty(httpFailures);
            Assert.Empty(consoleErrors);
        }
        finally
        {
            await refPage.CloseAsync();
            await blazorPage.CloseAsync();
        }
    }

    [Fact]
    public async Task ServeLab_ManualImpactSpeedIsRestoredOnReload()
    {
        var page = await fixture.Browser.NewPageAsync();
        try
        {
            await page.GotoAsync($"{fixture.BaseUrl}/lab", new PageGotoOptions { WaitUntil = WaitUntilState.NetworkIdle });
            await page.Locator("#kmh").FillAsync("130");
            await Assertions.Expect(page.Locator("#impact-speed")).ToContainTextAsync("130.0 km/h");

            await page.ReloadAsync(new PageReloadOptions { WaitUntil = WaitUntilState.NetworkIdle });
            await Assertions.Expect(page.Locator("#kmh")).ToHaveValueAsync("130");
            await Assertions.Expect(page.Locator("#impact-speed")).ToContainTextAsync("130.0 km/h");
        }
        finally
        {
            await page.CloseAsync();
        }
    }

    private static async Task<double> ReadKmhAsync(IPage page, string selector)
    {
        var text = await page.Locator(selector).InnerTextAsync();
        return double.Parse(text.Split(' ')[0], CultureInfo.InvariantCulture);
    }
}
