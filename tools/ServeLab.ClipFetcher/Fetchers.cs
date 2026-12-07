using System.Diagnostics;
using System.Net.Http.Headers;
using System.Text.Json;

namespace ServeLab.ClipFetcher;

public sealed record FetchResult(string Status, string? FilePath, string Message, JsonElement? SourceInfo = null);

public sealed class FetchOptions
{
    public required string OutDir { get; init; }
    public int MaxHeight { get; init; } = 2160;
    public bool DryRun { get; init; }
    public string? PexelsKey { get; init; }
    public string? PixabayKey { get; init; }
    public string YtDlp { get; init; } = "yt-dlp";
    public string UserAgent { get; init; } = "ServeLab.ClipFetcher/0.1";
}

/// <summary>Downloads one manifest entry according to its 'fetch' column.</summary>
public sealed class Fetcher : IDisposable
{
    readonly FetchOptions _o;
    readonly HttpClient _http;

    public Fetcher(FetchOptions o)
    {
        _o = o;
        _http = new HttpClient { Timeout = TimeSpan.FromMinutes(30) };
        _http.DefaultRequestHeaders.UserAgent.ParseAdd(o.UserAgent);
    }

    public void Dispose() => _http.Dispose();

    public async Task<FetchResult> FetchAsync(ManifestEntry e, CancellationToken ct)
    {
        var method = e.Fetch.Split(':', 2)[0].Trim().ToLowerInvariant();
        return method switch
        {
            "pexels-api" => await PexelsAsync(e, ct),
            "pixabay-api" => await PixabayAsync(e, ct),
            "direct" => await DirectAsync(e, e.Fetch[(e.Fetch.IndexOf(':') + 1)..].Trim(), ".bin", ct),
            "yt-dlp" => await YtDlpAsync(e, ct),
            "manual" => Manual(e),
            _ => new FetchResult("error", null, $"Unknown fetch method '{e.Fetch}'.")
        };
    }

    // ---------- manual
    static FetchResult Manual(ManifestEntry e) =>
        new("manual", null, $"Open {e.Url} and save the file as '{e.Id}.<ext>' in the output folder. {e.Notes}");

    // ---------- Pexels Videos API: GET https://api.pexels.com/videos/videos/{id}
    async Task<FetchResult> PexelsAsync(ManifestEntry e, CancellationToken ct)
    {
        if (string.IsNullOrEmpty(_o.PexelsKey))
            return new("skipped", null, "Set PEXELS_API_KEY (free key at https://www.pexels.com/api/) or download manually from the page.");
        var id = e.Id.Split('-').Last();
        using var req = new HttpRequestMessage(HttpMethod.Get, $"https://api.pexels.com/videos/videos/{id}");
        req.Headers.TryAddWithoutValidation("Authorization", _o.PexelsKey);
        using var resp = await _http.SendAsync(req, ct);
        if (!resp.IsSuccessStatusCode) return new("error", null, $"Pexels API {(int)resp.StatusCode}.");
        using var doc = JsonDocument.Parse(await resp.Content.ReadAsStringAsync(ct));
        var files = doc.RootElement.GetProperty("video_files").EnumerateArray()
            .Where(f => f.TryGetProperty("height", out var h) && h.ValueKind == JsonValueKind.Number && h.GetInt32() <= _o.MaxHeight)
            .OrderByDescending(f => f.GetProperty("height").GetInt32())
            .ThenByDescending(f => f.TryGetProperty("fps", out var fps) && fps.ValueKind == JsonValueKind.Number ? fps.GetDouble() : 0)
            .ToList();
        if (files.Count == 0) return new("error", null, "Pexels: no file at or below max height.");
        var best = files[0];
        var link = best.GetProperty("link").GetString()!;
        var r = await DirectAsync(e, link, ".mp4", ct);
        return r with { SourceInfo = best.Clone() };
    }

    // ---------- Pixabay API: GET https://pixabay.com/api/videos/?key=KEY&id=ID
    async Task<FetchResult> PixabayAsync(ManifestEntry e, CancellationToken ct)
    {
        if (string.IsNullOrEmpty(_o.PixabayKey))
            return new("skipped", null, "Set PIXABAY_API_KEY (free key at https://pixabay.com/api/docs/) or download manually from the page.");
        var id = e.Id.Split('-').Last();
        var json = await _http.GetStringAsync($"https://pixabay.com/api/videos/?key={Uri.EscapeDataString(_o.PixabayKey)}&id={id}", ct);
        using var doc = JsonDocument.Parse(json);
        var hits = doc.RootElement.GetProperty("hits");
        if (hits.GetArrayLength() == 0) return new("error", null, "Pixabay: id not found.");
        var vids = hits[0].GetProperty("videos");
        JsonElement? best = null;
        foreach (var size in new[] { "large", "medium", "small", "tiny" })
        {
            if (!vids.TryGetProperty(size, out var v)) continue;
            var url = v.GetProperty("url").GetString();
            var h = v.TryGetProperty("height", out var hh) ? hh.GetInt32() : 0;
            if (!string.IsNullOrEmpty(url) && h > 0 && h <= _o.MaxHeight) { best = v.Clone(); break; }
        }
        if (best is null) return new("error", null, "Pixabay: no file at or below max height.");
        var r = await DirectAsync(e, best.Value.GetProperty("url").GetString()!, ".mp4", ct);
        return r with { SourceInfo = best };
    }

    // ---------- direct HTTP download
    async Task<FetchResult> DirectAsync(ManifestEntry e, string url, string fallbackExt, CancellationToken ct)
    {
        if (!Uri.TryCreate(url, UriKind.Absolute, out var uri) || uri.Scheme != Uri.UriSchemeHttps)
            return new("error", null, $"Refusing non-https URL '{url}'.");
        var ext = Path.GetExtension(uri.AbsolutePath);
        if (string.IsNullOrEmpty(ext) || ext.Length > 6) ext = fallbackExt;
        var target = Path.Combine(_o.OutDir, e.Id + ext.ToLowerInvariant());
        if (_o.DryRun) return new("dry-run", target, $"Would download {url}");
        var tmp = target + ".part";
        using (var resp = await _http.GetAsync(uri, HttpCompletionOption.ResponseHeadersRead, ct))
        {
            if (!resp.IsSuccessStatusCode) return new("error", null, $"HTTP {(int)resp.StatusCode} for {url}");
            await using var src = await resp.Content.ReadAsStreamAsync(ct);
            await using var dst = File.Create(tmp);
            await src.CopyToAsync(dst, ct);
        }
        File.Move(tmp, target, overwrite: true);
        return new("ok", target, "downloaded");
    }

    // ---------- yt-dlp (YouTube, Reddit, many others)
    async Task<FetchResult> YtDlpAsync(ManifestEntry e, CancellationToken ct)
    {
        var args = new List<string>
        {
            "--no-playlist", "--no-overwrites", "--restrict-filenames",
            // best video+audio, prefer <= max height, then highest frame rate (keeps original 50/60 fps)
            "-f", "bv*+ba/b",
            "-S", $"res:{_o.MaxHeight},fps",
            "--merge-output-format", "mp4",
            "--write-info-json",
            "-o", Path.Combine(_o.OutDir, e.Id + ".%(ext)s"),
        };
        if (!string.IsNullOrWhiteSpace(e.Section))
        {
            // e.g. "00:52-01:30" -> download only that part
            args.Add("--download-sections"); args.Add("*" + e.Section.Trim());
        }
        args.Add(e.Url);
        if (_o.DryRun) return new("dry-run", null, $"Would run: {_o.YtDlp} {string.Join(' ', args.Select(Quote))}");

        var psi = new ProcessStartInfo(_o.YtDlp) { RedirectStandardOutput = true, RedirectStandardError = true, UseShellExecute = false };
        foreach (var a in args) psi.ArgumentList.Add(a);
        Process? p;
        try { p = Process.Start(psi); }
        catch (System.ComponentModel.Win32Exception)
        {
            return new("error", null, $"'{_o.YtDlp}' not found. Install yt-dlp (https://github.com/yt-dlp/yt-dlp) or pass --yt-dlp <path>.");
        }
        if (p is null) return new("error", null, "Could not start yt-dlp.");
        var stdout = p.StandardOutput.ReadToEndAsync(ct);
        var stderr = p.StandardError.ReadToEndAsync(ct);
        await p.WaitForExitAsync(ct);
        var err = await stderr;
        await stdout;
        if (p.ExitCode != 0)
            return new("error", null, $"yt-dlp exit {p.ExitCode}: {LastLine(err)} (try 'yt-dlp -U'; YouTube also needs a JS runtime such as Deno or Node).");
        var file = Directory.EnumerateFiles(_o.OutDir, e.Id + ".*")
            .FirstOrDefault(f => !f.EndsWith(".json") && !f.EndsWith(".part"));
        JsonElement? info = null;
        var infoPath = Path.Combine(_o.OutDir, e.Id + ".info.json");
        if (File.Exists(infoPath))
        {
            using var d = JsonDocument.Parse(File.ReadAllText(infoPath));
            info = Pick(d.RootElement, "title", "uploader", "channel", "upload_date", "duration", "fps", "width", "height", "vcodec", "acodec", "license", "webpage_url");
        }
        return file is null ? new("error", null, "yt-dlp finished but no file was found.") : new("ok", file, "downloaded", info);
    }

    static JsonElement Pick(JsonElement src, params string[] keys)
    {
        var dict = new Dictionary<string, JsonElement>();
        foreach (var k in keys) if (src.TryGetProperty(k, out var v)) dict[k] = v.Clone();
        return JsonSerializer.SerializeToElement(dict);
    }

    static string LastLine(string s) => s.Split('\n', StringSplitOptions.RemoveEmptyEntries).LastOrDefault()?.Trim() ?? "";
    static string Quote(string a) => a.Contains(' ') ? $"\"{a}\"" : a;
}
