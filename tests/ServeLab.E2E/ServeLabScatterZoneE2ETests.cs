using Microsoft.Playwright;

namespace ServeLab.E2E;

[Collection(WebAppCollection.Name)]
public sealed class ServeLabScatterZoneE2ETests(ServeLabWebFixture fixture)
{
    [Fact]
    public async Task ScatterZone_DefaultAndAcceptanceServes_ShowZonesStatsAndToggle()
    {
        var page = await fixture.Browser.NewPageAsync();
        var consoleErrors = new List<string>();
        var pageErrors = new List<string>();
        page.Console += (_, msg) =>
        {
            if (msg.Type is "error")
                consoleErrors.Add($"{msg.Text} [{msg.Location}]");
        };
        page.PageError += (_, err) => pageErrors.Add(err);
        try
        {
            await page.GotoAsync($"{fixture.BaseUrl}/lab", new PageGotoOptions { WaitUntil = WaitUntilState.NetworkIdle });
            await page.Locator("#reset").ClickAsync();

            // Default serve: 2.35 m, 100 km/h, 1800 rpm, 1 m inside, +-1.5 deg, hard, receiver 1.5 m back.
            await Assertions.Expect(page.Locator("#pIn")).ToHaveTextAsync("80%");
            await Assertions.Expect(page.Locator("#pSplit")).ToContainTextAsync("net 1% · long 19%");
            await Assertions.Expect(page.Locator("#rPkS")).ToHaveTextAsync("Scatter: 1.05–1.12 m high, 0.6–2.7 m inside baseline");
            await Assertions.Expect(page.Locator("#rRxS")).ToHaveTextAsync("Scatter: 0.38–0.93 m, 1.41–1.45 s; 4% bounce twice first");
            await Assertions.Expect(page.Locator("#zoneCaption")).ToContainTextAsync("(0.36–2.49 m inside the line)");
            Assert.True(await page.Locator("#court .lab-zone-in polygon").CountAsync() > 10);
            Assert.True(await page.Locator("#court .lab-zone-out polygon").CountAsync() > 0);
            await Assertions.Expect(page.Locator("[data-testid='zone-landing']")).ToHaveCountAsync(1);
            await Assertions.Expect(page.Locator("[data-testid='zone-peak']")).ToHaveCountAsync(1);
            await Assertions.Expect(page.Locator("[data-testid='zone-receiver']")).ToHaveCountAsync(1);
            await Assertions.Expect(page.Locator("#court text").Filter(new() { HasText = "peak 1.05–1.12 m" })).ToHaveCountAsync(1);

            // Toggle off: old fan, single labels, no caption; saved with the other settings.
            await page.Locator("#showZone").UncheckAsync();
            await Assertions.Expect(page.Locator("#zoneCaption")).ToHaveCountAsync(0);
            await Assertions.Expect(page.Locator("#court .lab-zone-in")).ToHaveCountAsync(0);
            await Assertions.Expect(page.Locator("#rPkS")).ToHaveCountAsync(0);
            await Assertions.Expect(page.Locator("#court path[fill='rgba(214,242,58,.13)']")).ToHaveCountAsync(1);
            await page.ReloadAsync(new PageReloadOptions { WaitUntil = WaitUntilState.NetworkIdle });
            await Assertions.Expect(page.Locator("#showZone")).Not.ToBeCheckedAsync();
            await page.Locator("#showZone").CheckAsync();
            await Assertions.Expect(page.Locator("#zoneCaption")).ToHaveCountAsync(1);

            // 120 km/h, no spin, +-1.8 deg.
            await page.Locator("#kmh").FillAsync("120");
            await page.Locator("#rpm").FillAsync("0");
            await page.Locator("#sig").FillAsync("1.8");
            await Assertions.Expect(page.Locator("#pIn")).ToHaveTextAsync("40%");
            await Assertions.Expect(page.Locator("#pSplit")).ToContainTextAsync("net 28% · long 33%");

            // 45 km/h, no spin, 4.5 m inside, +-1.8 deg.
            await page.Locator("#kmh").FillAsync("45");
            await page.Locator("#depth").FillAsync("4.5");
            await Assertions.Expect(page.Locator("#pIn")).ToHaveTextAsync("99%");
            await Assertions.Expect(page.Locator("#pSplit")).ToContainTextAsync("net 1% · long 0%");

            // Spin: exact box syncs with the slider, clamps, and notes extrapolation beyond 4500 rpm.
            await page.Locator("#rpmExact").FillAsync("20000");
            await page.Locator("#rpmExact").DispatchEventAsync("change");
            await Assertions.Expect(page.Locator("#oRpm")).ToHaveTextAsync("15000 rpm");
            await Assertions.Expect(page.Locator("#spinNote")).ToBeVisibleAsync();
            await page.Locator("#rpm").FillAsync("1800");
            await Assertions.Expect(page.Locator("#rpmExact")).ToHaveValueAsync("1800");
            await Assertions.Expect(page.Locator("#spinNote")).ToHaveCountAsync(0);

            // Spin axis: pure topspin at 0°, sidespin tilts the axis and curves the serve sideways.
            await Assertions.Expect(page.Locator("#spinSplit")).ToContainTextAsync("1800 topspin · 0 sidespin");
            await page.Locator("#tilt").FillAsync("60");
            await Assertions.Expect(page.Locator("#oTilt")).ToContainTextAsync("60° left · mostly sidespin");
            await Assertions.Expect(page.Locator("#spinSplit")).ToContainTextAsync("900 topspin · 1559 sidespin (curves left)");
            await Assertions.Expect(page.Locator("#spinSplit")).ToContainTextAsync("left of a straight line");
            await Assertions.Expect(page.Locator("#oTilt")).ToContainTextAsync("slice side");
            await page.Locator("#hand [data-v='left']").ClickAsync();
            await Assertions.Expect(page.Locator("#oTilt")).ToContainTextAsync("kick side");
            await page.Locator("#hand [data-v='right']").ClickAsync();
            await page.Locator("#tilt").FillAsync("0");

            // Cross court: deuce side aimed wide lands in the diagonal box on the server's left, with a wide fault share.
            await Assertions.Expect(page.Locator("#landZone")).ToHaveCountAsync(1);
            await page.Locator("#side [data-v='deuce']").ClickAsync();
            await page.Locator("#aimAt [data-v='wide']").ClickAsync();
            await Assertions.Expect(page.Locator("#rAz")).ToContainTextAsync("left of straight");
            await Assertions.Expect(page.Locator("#pSplit")).ToContainTextAsync("wide");
            await Assertions.Expect(page.Locator("#landCaption")).ToContainTextAsync("wide");
            await Assertions.Expect(page.Locator("#oAimSide")).ToHaveTextAsync("3.72 m");
            // The side view follows the serve: scatter ribbons stay on, aim moves with the slider.
            await Assertions.Expect(page.Locator("#zoneCaption")).ToHaveCountAsync(1);
            var wideAz = await page.Locator("#rAz").TextContentAsync();
            await page.Locator("#aimSide").FillAsync("2");
            await Assertions.Expect(page.Locator("#oAimSide")).ToHaveTextAsync("2.00 m");
            await Assertions.Expect(page.Locator("#rAz")).Not.ToHaveTextAsync(wideAz!);
            await page.Locator("#side [data-v='ad']").ClickAsync();
            await Assertions.Expect(page.Locator("#rAz")).ToContainTextAsync("right of straight");
            await page.Locator("#side [data-v='centre']").ClickAsync();
            await Assertions.Expect(page.Locator("#rAz")).ToHaveCountAsync(0);

            Assert.Empty(pageErrors);
            Assert.Empty(consoleErrors);
        }
        finally
        {
            await page.EvaluateAsync("() => localStorage.removeItem('servelab')");
            await page.CloseAsync();
        }
    }
}
