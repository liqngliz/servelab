using System.Diagnostics;
using System.Net;
using System.Net.Sockets;
using Microsoft.Playwright;

namespace ServeLab.E2E;

public sealed class WebAppSmokeTests : IAsyncLifetime
{
    private Process? _server;
    private IPlaywright? _playwright;
    private IBrowser? _browser;
    private string _baseUrl = string.Empty;

    public async Task InitializeAsync()
    {
        var repoRoot = FindRepoRoot();
        var webProject = Path.Combine(repoRoot, "src", "ServeLab.Web", "ServeLab.Web.csproj");
        var port = GetFreePort();
        _baseUrl = $"http://127.0.0.1:{port}";

        var ready = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var stderrLines = new List<string>();

        _server = new Process
        {
            StartInfo = new ProcessStartInfo
            {
                FileName = "dotnet",
                Arguments = $"run --project \"{webProject}\" --no-build --no-launch-profile --urls {_baseUrl}",
                WorkingDirectory = repoRoot,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
                CreateNoWindow = true
            }
        };

        _server.OutputDataReceived += (_, e) =>
        {
            if (e.Data is not null && e.Data.Contains("Now listening on:", StringComparison.Ordinal))
                ready.TrySetResult();
        };
        _server.ErrorDataReceived += (_, e) =>
        {
            if (e.Data is not null)
                lock (stderrLines) stderrLines.Add(e.Data);
        };

        if (!_server.Start())
            throw new InvalidOperationException("Failed to start ServeLab.Web dev server.");

        _server.BeginOutputReadLine();
        _server.BeginErrorReadLine();

        using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(20));
        await ready.Task.WaitAsync(cts.Token);

        _playwright = await Playwright.CreateAsync();
        _browser = await LaunchBrowserAsync(_playwright);
    }

    public async Task DisposeAsync()
    {
        if (_browser is not null)
            await _browser.DisposeAsync();
        _playwright?.Dispose();

        if (_server is not null)
        {
            try
            {
                if (!_server.HasExited)
                    _server.Kill(entireProcessTree: true);
            }
            catch (InvalidOperationException)
            {
                // Process already exited.
            }

            _server.Dispose();
        }
    }

    [Fact]
    public async Task HomeAndNotFound_RenderWithoutConsoleOrNetworkErrors()
    {
        var page = await _browser!.NewPageAsync();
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

        await page.GotoAsync(_baseUrl, new PageGotoOptions { WaitUntil = WaitUntilState.NetworkIdle });
        await page.Locator("h1").WaitForAsync(new LocatorWaitForOptions { Timeout = 15_000 });

        Assert.Equal("ServeLab", await page.TitleAsync());
        Assert.Equal("ServeLab", (await page.Locator("h1").InnerTextAsync()).Trim());
        Assert.Contains("never uploaded", await page.Locator("main").InnerTextAsync(), StringComparison.OrdinalIgnoreCase);
        Assert.False(await page.Locator("#blazor-error-ui").IsVisibleAsync());

        // Regression check: unknown route renders NotFound cleanly via Router.NotFoundPage.
        await page.GotoAsync($"{_baseUrl}/does-not-exist", new PageGotoOptions { WaitUntil = WaitUntilState.NetworkIdle });
        await page.Locator("h1").WaitForAsync(new LocatorWaitForOptions { Timeout = 15_000 });
        Assert.Equal("Page not found", (await page.Locator("h1").InnerTextAsync()).Trim());
        Assert.False(await page.Locator("#blazor-error-ui").IsVisibleAsync());

        Assert.Empty(pageErrors);
        Assert.Empty(consoleErrors);
        Assert.Empty(httpFailures);
    }

    private static async Task<IBrowser> LaunchBrowserAsync(IPlaywright playwright)
    {
        // Prefer installed desktop Chrome when available; fall back to Playwright's bundled Chromium.
        try
        {
            return await playwright.Chromium.LaunchAsync(new BrowserTypeLaunchOptions
            {
                Headless = true,
                Channel = "chrome"
            });
        }
        catch (PlaywrightException)
        {
            return await playwright.Chromium.LaunchAsync(new BrowserTypeLaunchOptions { Headless = true });
        }
    }

    private static int GetFreePort()
    {
        using var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        return ((IPEndPoint)listener.LocalEndpoint).Port;
    }

    private static string FindRepoRoot()
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null)
        {
            if (File.Exists(Path.Combine(dir.FullName, "ServeLab.sln")))
                return dir.FullName;
            dir = dir.Parent;
        }

        throw new DirectoryNotFoundException("Could not locate ServeLab.sln from test output directory.");
    }
}
