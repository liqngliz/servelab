using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using ServeLab.ClipFetcher;

// clipfetch: downloads the validation clips listed in validation/manifest.csv,
// keeps them OUTSIDE the repo, and writes a <id>.meta.json beside each clip with
// licence, source and ffprobe facts (resolution, rotation, fps, variable frame rate, audio).

const string Usage = """
clipfetch: fetch serve-analysis validation clips

  clipfetch list  [--manifest <csv>] [--tiers A,B,D]
  clipfetch fetch [--manifest <csv>] [--out <dir>] [--tiers A] [--ids id1,id2]
                  [--max-height 2160] [--dry-run] [--force] [--delay-ms 3000]
                  [--yt-dlp <path>] [--accept-reference-terms] [--allow-inside-repo]
  clipfetch probe <file>

Tiers:  A = licensed for download/internal use (stock, CC, CC0)   [default]
        D = research datasets (manual download, check each licence)
        B = reference only (YouTube/Reddit uploader copyright): needs --accept-reference-terms
Keys:   PEXELS_API_KEY, PIXABAY_API_KEY (free) for the stock APIs.
Needs:  ffprobe (FFmpeg) on PATH; yt-dlp on PATH for 'yt-dlp' rows.
Default output: ~/servelab-data/clips (never inside the git repo).
""";

if (args.Length == 0 || args[0] is "-h" or "--help") { Console.WriteLine(Usage); return 0; }
var cmd = args[0];
var opt = ParseOptions(args.Skip(1).ToArray());
using var cts = new CancellationTokenSource();
Console.CancelKeyPress += (_, e) => { e.Cancel = true; cts.Cancel(); };

try
{
    switch (cmd)
    {
        case "probe":
            {
                var file = opt.Positional.FirstOrDefault() ?? throw new ArgumentException("probe needs a file path.");
                var p = await MediaProbe.ProbeAsync(file, ct: cts.Token);
                Console.WriteLine(p is null ? "ffprobe failed or no video stream." : JsonSerializer.Serialize(p, Json.Indented));
                return p is null ? 1 : 0;
            }
        case "list":
            {
                var entries = Filter(Manifest.Load(ManifestPath(opt)), opt, defaultTiers: "A,B,D");
                foreach (var g in entries.GroupBy(e => e.Tier).OrderBy(g => g.Key))
                {
                    Console.WriteLine($"\nTier {g.Key} ({g.Count()})");
                    foreach (var e in g)
                        Console.WriteLine($"  {e.Id,-28} {e.Kind,-7} {e.Fetch.Split(':')[0],-11} {Trunc(e.Title, 60)}");
                }
                return 0;
            }
        case "fetch":
            return await FetchAll(opt, cts.Token);
        default:
            Console.Error.WriteLine($"Unknown command '{cmd}'.\n{Usage}");
            return 1;
    }
}
catch (Exception ex) when (ex is ArgumentException or InvalidDataException or FileNotFoundException or IOException)
{
    Console.Error.WriteLine("error: " + ex.Message);
    return 1;
}

static async Task<int> FetchAll(Options opt, CancellationToken ct)
{
    var manifestPath = ManifestPath(opt);
    var entries = Filter(Manifest.Load(manifestPath), opt, defaultTiers: "A");

    if (entries.Any(e => e.Tier == "B") && !opt.Flags.Contains("accept-reference-terms"))
    {
        Console.Error.WriteLine("""
            Tier B clips belong to their uploaders (YouTube / Reddit). Their terms generally do not allow
            downloading except through the platform's own features or with permission. Only continue if you
            have the uploader's permission or a private/internal-use exception applies where you are.
            Clips are for internal testing only: never commit, publish or redistribute them.
            Re-run with --accept-reference-terms to confirm.
            """);
        return 2;
    }

    var outDir = Path.GetFullPath(opt.Get("out") ?? Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "servelab-data", "clips"));
    var repo = FindGitRoot(outDir);
    if (repo is not null && !opt.Flags.Contains("allow-inside-repo"))
        throw new ArgumentException($"Output folder is inside the git repo '{repo}'. Choose --out outside it (videos must not be committed).");
    Directory.CreateDirectory(outDir);

    var fo = new FetchOptions
    {
        OutDir = outDir,
        MaxHeight = int.TryParse(opt.Get("max-height"), out var mh) ? mh : 2160,
        DryRun = opt.Flags.Contains("dry-run"),
        PexelsKey = Environment.GetEnvironmentVariable("PEXELS_API_KEY"),
        PixabayKey = Environment.GetEnvironmentVariable("PIXABAY_API_KEY"),
        YtDlp = opt.Get("yt-dlp") ?? "yt-dlp",
        UserAgent = "ServeLab.ClipFetcher/0.1 (+" + (Environment.GetEnvironmentVariable("SERVELAB_CONTACT") ?? "set SERVELAB_CONTACT") + ")",
    };
    int delay = int.TryParse(opt.Get("delay-ms"), out var dm) ? dm : 3000;
    bool force = opt.Flags.Contains("force");

    Console.WriteLine($"Manifest: {manifestPath}\nOutput:   {outDir}{(fo.DryRun ? "   (dry run)" : "")}\n");
    var log = new List<string>();
    int ok = 0, skipped = 0, manual = 0, failed = 0;
    using var fetcher = new Fetcher(fo);

    foreach (var e in entries)
    {
        ct.ThrowIfCancellationRequested();
        if (!e.IsDownloadable && !e.Fetch.StartsWith("manual"))
        {
            Console.WriteLine($"- {e.Id}: {e.Kind}, nothing to download ({e.Url})");
            continue;
        }
        var existing = ExistingMedia(outDir, e.Id);
        if (existing is not null && File.Exists(MetaPath(outDir, e.Id)) && !force)
        {
            Console.WriteLine($"= {e.Id}: already present ({Path.GetFileName(existing)})");
            skipped++; continue;
        }

        Console.WriteLine($"> {e.Id} [{e.Tier}] via {e.Fetch.Split(':')[0]}");
        FetchResult r;
        try { r = await fetcher.FetchAsync(e, ct); }
        catch (Exception ex) when (ex is HttpRequestException or TaskCanceledException or JsonException or KeyNotFoundException)
        { r = new FetchResult("error", null, ex.Message); }

        Console.WriteLine($"  {r.Status}: {r.Message}");
        switch (r.Status)
        {
            case "ok":
                ok++;
                await WriteMeta(outDir, e, r, ct);
                break;
            case "manual": manual++; break;
            case "dry-run": break;
            case "skipped": skipped++; break;
            default: failed++; break;
        }
        log.Add(string.Join(',', new[] { Now(), e.Id, e.Tier, e.Fetch.Split(':')[0], r.Status, r.FilePath ?? "", r.Message }.Select(Csv.Escape)));
        if (!fo.DryRun && r.Status == "ok" && delay > 0) await Task.Delay(delay, ct);   // be polite to the sites
    }

    if (!fo.DryRun)
    {
        var logPath = Path.Combine(outDir, "fetch_log.csv");
        if (!File.Exists(logPath)) await File.WriteAllTextAsync(logPath, "time,id,tier,method,status,file,message\n", ct);
        await File.AppendAllLinesAsync(logPath, log, ct);
        await WriteAttribution(outDir, ct);
    }
    Console.WriteLine($"\nDone: {ok} downloaded, {skipped} skipped/present, {manual} manual, {failed} failed.");
    return failed > 0 ? 3 : 0;
}

static async Task WriteMeta(string outDir, ManifestEntry e, FetchResult r, CancellationToken ct)
{
    var file = r.FilePath!;
    var probe = await MediaProbe.ProbeAsync(file, ct: ct);
    string sha;
    await using (var s = File.OpenRead(file)) sha = Convert.ToHexString(await SHA256.HashDataAsync(s, ct)).ToLowerInvariant();
    var warnings = new List<string>();
    if (probe is null) warnings.Add("ffprobe unavailable or failed: install FFmpeg and run 'clipfetch probe'.");
    else
    {
        if (probe.Timing.VariableFrameRate) warnings.Add("Variable frame rate: use per-frame timestamps, not nominal fps.");
        if (e.SlowMotion is "yes" or "check") warnings.Add("May be slow motion: playback time != real time. Do not use for speed/timing unless the capture fps is known.");
        if (probe.QualityHint.StartsWith("below")) warnings.Add(probe.QualityHint);
    }
    var meta = new
    {
        id = e.Id, file = Path.GetFileName(file), sha256 = sha, fetched_at = Now(),
        manifest = e, source_info = r.SourceInfo, probe, warnings
    };
    await File.WriteAllTextAsync(MetaPath(outDir, e.Id), JsonSerializer.Serialize(meta, Json.Indented), ct);
}

static async Task WriteAttribution(string outDir, CancellationToken ct)
{
    var sb = new StringBuilder("# Attribution and licences of downloaded clips\n\nInternal testing only. Do not commit or redistribute raw clips.\n\n");
    foreach (var m in Directory.EnumerateFiles(outDir, "*.meta.json").OrderBy(x => x))
    {
        using var d = JsonDocument.Parse(await File.ReadAllTextAsync(m, ct));
        var man = d.RootElement.GetProperty("manifest");
        string P(string k) => man.TryGetProperty(k, out var v) ? v.GetString() ?? "" : "";
        sb.AppendLine($"- **{P("Id")}** ({P("Tier")}): {P("Title")}. Source: {P("Url")}. Licence: {P("License")} ({P("LicenseUrl")}).");
    }
    await File.WriteAllTextAsync(Path.Combine(outDir, "ATTRIBUTION.md"), sb.ToString(), ct);
}

// ---------------------------------------------------------------- helpers
static List<ManifestEntry> Filter(List<ManifestEntry> all, Options opt, string defaultTiers)
{
    var tiers = (opt.Get("tiers") ?? defaultTiers).Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
        .Select(t => t.ToUpperInvariant()).ToHashSet();
    var ids = opt.Get("ids")?.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).ToHashSet(StringComparer.OrdinalIgnoreCase);
    var list = all.Where(e => tiers.Contains(e.Tier) && (ids is null || ids.Contains(e.Id))).ToList();
    if (ids is not null)
        foreach (var missing in ids.Where(i => list.All(e => !e.Id.Equals(i, StringComparison.OrdinalIgnoreCase))))
            Console.Error.WriteLine($"warning: id '{missing}' not found in selected tiers.");
    return list;
}

static string ManifestPath(Options opt)
{
    if (opt.Get("manifest") is { } m) return Path.GetFullPath(m);
    for (var dir = new DirectoryInfo(Directory.GetCurrentDirectory()); dir is not null; dir = dir.Parent)
    {
        var p = Path.Combine(dir.FullName, "validation", "manifest.csv");
        if (File.Exists(p)) return p;
    }
    throw new FileNotFoundException("validation/manifest.csv not found; pass --manifest <path>.");
}

static string? FindGitRoot(string path)
{
    for (var dir = new DirectoryInfo(path); dir is not null; dir = dir.Parent)
        if (Directory.Exists(Path.Combine(dir.FullName, ".git")) || File.Exists(Path.Combine(dir.FullName, ".git"))) return dir.FullName;
    return null;
}

static string? ExistingMedia(string outDir, string id) =>
    Directory.Exists(outDir)
        ? Directory.EnumerateFiles(outDir, id + ".*").FirstOrDefault(f => !f.EndsWith(".json") && !f.EndsWith(".part"))
        : null;

static string MetaPath(string outDir, string id) => Path.Combine(outDir, id + ".meta.json");
static string Now() => DateTimeOffset.Now.ToString("yyyy-MM-ddTHH:mm:sszzz", CultureInfo.InvariantCulture);
static string Trunc(string s, int n) => s.Length <= n ? s : s[..(n - 1)] + "…";

static Options ParseOptions(string[] a)
{
    var o = new Options();
    for (int i = 0; i < a.Length; i++)
    {
        if (a[i].StartsWith("--"))
        {
            var key = a[i][2..];
            if (i + 1 < a.Length && !a[i + 1].StartsWith("--") && Options.ValueKeys.Contains(key)) o.Values[key] = a[++i];
            else o.Flags.Add(key);
        }
        else o.Positional.Add(a[i]);
    }
    return o;
}

sealed class Options
{
    public static readonly HashSet<string> ValueKeys = new() { "manifest", "out", "tiers", "ids", "max-height", "delay-ms", "yt-dlp" };
    public Dictionary<string, string> Values { get; } = new();
    public HashSet<string> Flags { get; } = new();
    public List<string> Positional { get; } = new();
    public string? Get(string k) => Values.TryGetValue(k, out var v) ? v : null;
}

static class Json
{
    public static readonly JsonSerializerOptions Indented = new() { WriteIndented = true };
}
