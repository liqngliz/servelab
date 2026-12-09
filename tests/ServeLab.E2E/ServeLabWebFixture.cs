using System.Diagnostics;
using System.Net;
using System.Net.Sockets;
using Microsoft.Playwright;

namespace ServeLab.E2E;

[CollectionDefinition(Name)]
public sealed class WebAppCollection : ICollectionFixture<ServeLabWebFixture>
{
    public const string Name = "ServeLabWeb";
}

public sealed class ServeLabWebFixture : IAsyncLifetime
{
    private Process? _server;
    private IPlaywright? _playwright;

    public string BaseUrl { get; private set; } = string.Empty;
    public string RepoRoot { get; private set; } = string.Empty;
    public IBrowser Browser { get; private set; } = null!;

    public async Task InitializeAsync()
    {
        RepoRoot = FindRepoRoot();
        var externalUrl = Environment.GetEnvironmentVariable("SERVELAB_E2E_BASE_URL");
        if (!string.IsNullOrWhiteSpace(externalUrl))
        {
            BaseUrl = externalUrl.TrimEnd('/');
        }
        else
        {
            var webProject = Path.Combine(RepoRoot, "src", "ServeLab.Web", "ServeLab.Web.csproj");
            var port = GetFreePort();
            BaseUrl = $"http://127.0.0.1:{port}";

            var ready = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

            _server = new Process
            {
                StartInfo = new ProcessStartInfo
                {
                    FileName = "dotnet",
                    Arguments = $"run --project \"{webProject}\" --no-build --no-launch-profile --urls {BaseUrl}",
                    WorkingDirectory = RepoRoot,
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

            if (!_server.Start())
                throw new InvalidOperationException("Failed to start ServeLab.Web dev server.");

            _server.BeginOutputReadLine();
            _server.BeginErrorReadLine();

            using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(20));
            await ready.Task.WaitAsync(cts.Token);
        }

        _playwright = await Playwright.CreateAsync();
        Browser = await LaunchBrowserAsync(_playwright);
    }

    public async Task DisposeAsync()
    {
        if (Browser is not null)
            await Browser.DisposeAsync();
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
            }

            _server.Dispose();
        }
    }

    private static async Task<IBrowser> LaunchBrowserAsync(IPlaywright playwright)
    {
        var args = new[] { "--enable-unsafe-webgpu" };
        try
        {
            return await playwright.Chromium.LaunchAsync(new BrowserTypeLaunchOptions
            {
                Headless = true,
                Channel = "chrome",
                Args = args
            });
        }
        catch (PlaywrightException)
        {
            return await playwright.Chromium.LaunchAsync(new BrowserTypeLaunchOptions
            {
                Headless = true,
                Args = args
            });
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
