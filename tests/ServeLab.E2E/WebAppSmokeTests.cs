using Microsoft.Playwright;

namespace ServeLab.E2E;

[Collection(WebAppCollection.Name)]
public sealed class WebAppSmokeTests(ServeLabWebFixture fixture)
{
    [Fact]
    public async Task HomeAndNotFound_RenderWithoutConsoleOrNetworkErrors()
    {
        var page = await fixture.Browser.NewPageAsync();
        try
        {
            var consoleErrors = new List<string>();
            var pageErrors = new List<string>();
            var httpFailures = new List<string>();

            page.Console += (_, msg) =>
            {
                if (msg.Type is "error")
                    consoleErrors.Add($"{msg.Text} [{msg.Location}]");
            };
            page.PageError += (_, err) => pageErrors.Add(err);
            page.Response += (_, res) =>
            {
                if (res.Status >= 400)
                    httpFailures.Add($"{res.Status} {res.Url}");
            };

            await page.GotoAsync(fixture.BaseUrl, new PageGotoOptions { WaitUntil = WaitUntilState.NetworkIdle });
            await page.Locator("h1").WaitForAsync(new LocatorWaitForOptions { Timeout = 15_000 });

            Assert.Equal("ServeLab", await page.TitleAsync());
            Assert.Equal("ServeLab", (await page.Locator("h1").InnerTextAsync()).Trim());
            Assert.Contains("never uploaded", await page.Locator("main").InnerTextAsync(), StringComparison.OrdinalIgnoreCase);
            Assert.Contains("baseline closest to the camera", await page.Locator("main").InnerTextAsync(), StringComparison.OrdinalIgnoreCase);
            await page.GetByRole(AriaRole.Link, new() { Name = "Open Serve lab" }).ClickAsync();
            await Assertions.Expect(page.Locator("#impact-speed")).ToContainTextAsync("km/h");
            Assert.False(await page.Locator("#blazor-error-ui").IsVisibleAsync());

            await page.GotoAsync($"{fixture.BaseUrl}/does-not-exist", new PageGotoOptions { WaitUntil = WaitUntilState.NetworkIdle });
            await page.Locator("h1").WaitForAsync(new LocatorWaitForOptions { Timeout = 15_000 });
            Assert.Equal("Page not found", (await page.Locator("h1").InnerTextAsync()).Trim());
            Assert.False(await page.Locator("#blazor-error-ui").IsVisibleAsync());

            Assert.Empty(pageErrors);
            Assert.Empty(httpFailures);
            Assert.Empty(consoleErrors);
        }
        finally
        {
            await page.CloseAsync();
        }
    }
}
