using System.Globalization;
using System.Text;
using ServeLab.Pipeline;

namespace ServeLab.Validation;

public sealed record ValidationPaths(
    string RepoRoot,
    string ShotTimesCsvPath,
    string BenchmarkRoot,
    string ServeIndexCsvPath,
    string ClipsBlurredDir,
    string FullVideosDir,
    string ConvertedRoot,
    string BlindStagingRoot,
    string DetectorCacheRoot,
    string WasbOnnxModelPath,
    string MoveNetOnnxModelPath,
    string CorrectionsCsvPath)
{
    public static ValidationPaths Discover()
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "ServeLab.sln")))
            dir = dir.Parent;

        if (dir is null)
            throw new DirectoryNotFoundException("Could not locate ServeLab.sln from test output directory.");

        var repoRoot = dir.FullName;
        var parent = Directory.GetParent(repoRoot)?.FullName
            ?? throw new DirectoryNotFoundException("Could not resolve parent directory of Source.");

        var dataRoot = Path.Combine(parent, "serve-app-handoff", "servelab-data");
        var benchmarkRoot = Path.Combine(dataRoot, "serve-benchmark");

        return new ValidationPaths(
            RepoRoot: repoRoot,
            ShotTimesCsvPath: Path.Combine(repoRoot, "validation", "serve_shot_times.csv"),
            BenchmarkRoot: benchmarkRoot,
            ServeIndexCsvPath: Path.Combine(benchmarkRoot, "serve_index.csv"),
            ClipsBlurredDir: Path.Combine(benchmarkRoot, "clips_blurred"),
            FullVideosDir: Path.Combine(benchmarkRoot, "full_videos"),
            ConvertedRoot: Path.Combine(dataRoot, "converted"),
            BlindStagingRoot: Path.Combine(dataRoot, "blind-staging"),
            DetectorCacheRoot: Path.Combine(dataRoot, "cache"),
            WasbOnnxModelPath: Path.Combine(dataRoot, "models", "wasb_tennis.onnx"),
            MoveNetOnnxModelPath: Path.Combine(dataRoot, "models", "movenet_multipose_lightning.onnx"),
            CorrectionsCsvPath: Path.Combine(dataRoot, "label-audit", "corrections.csv"));
    }
}

public sealed record ServeIndexRow(
    int RowNumber,
    string ClipId,
    string NeutralId,
    string ClipFileName,
    string SourceVideo,
    string RecordingGroup,
    int ServeInVideo,
    double ContactSeconds,
    double ClipStartSeconds,
    double ClipEndSeconds,
    string Server,
    CourtEnd ServerEnd,
    ServeNumber ServeNumber,
    string ServeType,
    double? SpeedKmh,
    ServeResult Result,
    string Detail,
    double? BounceFromNetM,
    double? BounceFromCentreM,
    string Notes,
    bool SpeedExcludedByAudit = false)
{
    public double ClipRelativeContactSeconds => ContactSeconds - ClipStartSeconds;

    // HANDOFF.md section 5: two speeds are flagged as doubtful in the index notes (plus audit exclusions).
    public bool IsSpeedDoubtful => Notes.Contains("speed far ", StringComparison.OrdinalIgnoreCase) || SpeedExcludedByAudit;

    public bool HasBouncePosition => BounceFromNetM.HasValue && BounceFromCentreM.HasValue;
}

public sealed record ShotTimeRow(
    string VideoFileName,
    string Shot,
    double CardTimeSeconds,
    double ContactSeconds,
    double? ServeWindowStartSeconds,
    double? ServeWindowEndSeconds,
    string? ClipId,
    string ServeType,
    ServeResult Result,
    string Detail,
    string Server,
    CourtEnd ServerEnd,
    ServeNumber ServeNumber)
{
    public bool IsServe => string.Equals(Shot, "Serve", StringComparison.OrdinalIgnoreCase);
}

public sealed record BlindMediaItem(string NeutralId, string NeutralPath, string SourcePath);

public sealed record BlindManifest(
    IReadOnlyList<BlindMediaItem> Clips,
    IReadOnlyList<BlindMediaItem> FullVideos);

public static class ValidationDataset
{
    public static IReadOnlyList<ServeIndexRow> LoadServeIndex(string csvPath)
    {
        var table = ParseCsv(csvPath);
        var rows = new List<ServeIndexRow>(table.Count);
        for (var i = 0; i < table.Count; i++)
        {
            var r = table[i];
            var rowNumber = i + 1;
            var sourceVideo = r["source_video"].Trim();
            var group = Path.GetFileNameWithoutExtension(sourceVideo);

            rows.Add(new ServeIndexRow(
                RowNumber: rowNumber,
                ClipId: $"sv{rowNumber:000}",
                NeutralId: $"serve-{rowNumber:000}",
                ClipFileName: r["clip"].Trim(),
                SourceVideo: sourceVideo,
                RecordingGroup: group,
                ServeInVideo: ParseInt(r["serve_in_video"]),
                ContactSeconds: ParseDouble(r["contact_s"]),
                ClipStartSeconds: ParseDouble(r["clip_start_s"]),
                ClipEndSeconds: ParseDouble(r["clip_end_s"]),
                Server: r["server"].Trim(),
                ServerEnd: ParseCourtEnd(r["server_end"]),
                ServeNumber: ParseServeNumber(r["serve_number"]),
                ServeType: r["serve_type"].Trim(),
                SpeedKmh: ParseNullableDouble(r["speed_kmh"]),
                Result: ParseServeResult(r["result"]),
                Detail: r["detail"].Trim(),
                BounceFromNetM: ParseNullableDouble(r["bounce_from_net_m"]),
                BounceFromCentreM: ParseNullableDouble(r["bounce_from_centre_m"]),
                Notes: r["notes"].Trim()));
        }

        return rows;
    }

    public static IReadOnlyList<ServeIndexRow> LoadServeIndexWithCorrections(string csvPath, string? correctionsCsvPath)
    {
        var rows = LoadServeIndex(csvPath).ToList();
        if (string.IsNullOrWhiteSpace(correctionsCsvPath) || !File.Exists(correctionsCsvPath))
            return rows;

        var byClipId = rows.Select((row, idx) => (row.ClipId, idx)).ToDictionary(x => x.ClipId, x => x.idx, StringComparer.OrdinalIgnoreCase);
        foreach (var c in ParseCsv(correctionsCsvPath))
        {
            if (!string.Equals(c["target_file"].Trim(), "serve_index.csv", StringComparison.OrdinalIgnoreCase))
                continue;
            var clipId = c["clip_id"].Trim();
            if (!byClipId.TryGetValue(clipId, out var idx))
                continue;

            var row = rows[idx];
            var field = c["field"].Trim();
            var value = c["corrected_value"].Trim();
            rows[idx] = field switch
            {
                "contact_s" => row with { ContactSeconds = ParseDouble(value) },
                "server_end" => row with { ServerEnd = ParseCourtEnd(value) },
                "bounce_from_net_m" => row with { BounceFromNetM = ParseNullableDouble(value) },
                "bounce_from_centre_m" => row with { BounceFromCentreM = ParseNullableDouble(value) },
                "speed_scoring_status" when string.Equals(value, "exclude_from_speed_scoring", StringComparison.OrdinalIgnoreCase) =>
                    row with { SpeedExcludedByAudit = true },
                "result_confirmed" when value.StartsWith("IN", StringComparison.OrdinalIgnoreCase) =>
                    row with { Result = ServeResult.In },
                _ => row
            };
        }

        return rows;
    }

    public static IReadOnlyList<ShotTimeRow> LoadShotTimesWithCorrections(string csvPath, string? correctionsCsvPath)
    {
        var rows = LoadShotTimes(csvPath).ToList();
        if (string.IsNullOrWhiteSpace(correctionsCsvPath) || !File.Exists(correctionsCsvPath))
            return rows;

        var byClipId = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        for (var i = 0; i < rows.Count; i++)
        {
            if (!string.IsNullOrWhiteSpace(rows[i].ClipId))
                byClipId[rows[i].ClipId!] = i;
        }

        foreach (var c in ParseCsv(correctionsCsvPath))
        {
            if (!string.Equals(c["target_file"].Trim(), "serve_shot_times.csv", StringComparison.OrdinalIgnoreCase))
                continue;

            var field = c["field"].Trim();
            var value = c["corrected_value"].Trim();
            if (string.Equals(field, "add_serve_row", StringComparison.OrdinalIgnoreCase))
            {
                var kv = value.Split(';', StringSplitOptions.RemoveEmptyEntries)
                    .Select(part => part.Split('=', 2))
                    .Where(parts => parts.Length == 2)
                    .ToDictionary(parts => parts[0].Trim(), parts => parts[1].Trim(), StringComparer.OrdinalIgnoreCase);

                var contact = ParseDouble(kv["contact_s"]);
                rows.Add(new ShotTimeRow(
                    VideoFileName: kv["video"],
                    Shot: kv.GetValueOrDefault("shot", "Serve"),
                    CardTimeSeconds: contact,
                    ContactSeconds: contact,
                    ServeWindowStartSeconds: Math.Max(0.0, contact - 1.5),
                    ServeWindowEndSeconds: contact + 1.3,
                    ClipId: null,
                    ServeType: string.Empty,
                    Result: ServeResult.Unknown,
                    Detail: string.Empty,
                    Server: kv.GetValueOrDefault("server", string.Empty),
                    ServerEnd: ParseCourtEnd(kv.GetValueOrDefault("server_end", string.Empty)),
                    ServeNumber: ParseServeNumber(kv.GetValueOrDefault("first_or_second", string.Empty))));
                continue;
            }

            var clipId = c["clip_id"].Trim();
            if (!byClipId.TryGetValue(clipId, out var idx))
                continue;

            var row = rows[idx];
            rows[idx] = field switch
            {
                "contact_s" => row with { ContactSeconds = ParseDouble(value) },
                "server_end" => row with { ServerEnd = ParseCourtEnd(value) },
                _ => row
            };
        }

        return rows;
    }

    public static IReadOnlyList<ShotTimeRow> LoadShotTimes(string csvPath)
    {
        var table = ParseCsv(csvPath);
        var rows = new List<ShotTimeRow>(table.Count);
        foreach (var r in table)
        {
            var clipId = r["clip_id"].Trim();
            rows.Add(new ShotTimeRow(
                VideoFileName: r["video"].Trim(),
                Shot: r["shot"].Trim(),
                CardTimeSeconds: ParseDouble(r["card_time_s"]),
                ContactSeconds: ParseDouble(r["contact_s"]),
                ServeWindowStartSeconds: ParseNullableDouble(r["serve_window_start_s"]),
                ServeWindowEndSeconds: ParseNullableDouble(r["serve_window_end_s"]),
                ClipId: string.IsNullOrEmpty(clipId) ? null : clipId,
                ServeType: r["serve_type"].Trim(),
                Result: ParseServeResult(r["result"]),
                Detail: r["detail"].Trim(),
                Server: r["server"].Trim(),
                ServerEnd: ParseCourtEnd(r["server_end"]),
                ServeNumber: ParseServeNumber(r["first_or_second"])));
        }

        return rows;
    }

    /// <summary>
    /// Stages neutral-named links outside Git so original filenames and labels never enter the pipeline.
    /// </summary>
    public static BlindManifest StageBlindMedia(
        ValidationPaths paths,
        IReadOnlyList<ServeIndexRow> serveIndex,
        IReadOnlyList<ShotTimeRow> shotTimes)
    {
        var clipsDir = Path.Combine(paths.BlindStagingRoot, "clips");
        var fullDir = Path.Combine(paths.BlindStagingRoot, "full_videos");
        Directory.CreateDirectory(clipsDir);
        Directory.CreateDirectory(fullDir);

        var clips = new List<BlindMediaItem>(serveIndex.Count);
        foreach (var row in serveIndex)
        {
            var src = Path.Combine(paths.ClipsBlurredDir, row.ClipFileName);
            if (!File.Exists(src))
                throw new FileNotFoundException($"Indexed clip missing: {row.ClipFileName}", src);

            var ext = Path.GetExtension(row.ClipFileName);
            var dst = Path.Combine(clipsDir, row.NeutralId + ext);
            EnsureLinkOrCopy(src, dst);
            clips.Add(new BlindMediaItem(row.NeutralId, dst, src));
        }

        var fullVideoNames = shotTimes
            .Select(r => r.VideoFileName)
            .Distinct(StringComparer.Ordinal)
            .OrderBy(n => n, StringComparer.Ordinal)
            .ToList();

        var videos = new List<BlindMediaItem>(fullVideoNames.Count);
        for (var i = 0; i < fullVideoNames.Count; i++)
        {
            var name = fullVideoNames[i];
            var src = Path.Combine(paths.FullVideosDir, name);
            if (!File.Exists(src))
                throw new FileNotFoundException($"Full video missing: {name}", src);

            var neutralId = $"video-{i + 1}";
            var ext = Path.GetExtension(name);
            var dst = Path.Combine(fullDir, neutralId + ext);
            EnsureLinkOrCopy(src, dst);
            videos.Add(new BlindMediaItem(neutralId, dst, src));
        }

        return new BlindManifest(clips, videos);
    }

    private static void EnsureLinkOrCopy(string sourcePath, string destPath)
    {
        var fullSource = Path.GetFullPath(sourcePath);
        if (File.Exists(destPath))
        {
            var info = new FileInfo(destPath);
            if (info.LinkTarget is not null &&
                string.Equals(Path.GetFullPath(info.LinkTarget), fullSource, StringComparison.Ordinal))
            {
                return;
            }

            File.Delete(destPath);
        }

        try
        {
            File.CreateSymbolicLink(destPath, fullSource);
        }
        catch (IOException)
        {
            File.Copy(fullSource, destPath, overwrite: true);
        }
        catch (UnauthorizedAccessException)
        {
            File.Copy(fullSource, destPath, overwrite: true);
        }
    }

    internal static List<Dictionary<string, string>> ParseCsv(string path)
    {
        using var reader = new StreamReader(path, Encoding.UTF8);
        var headerLine = reader.ReadLine() ?? throw new InvalidDataException($"Empty CSV: {path}");
        var headers = SplitCsvLine(headerLine);
        var rows = new List<Dictionary<string, string>>();

        while (reader.ReadLine() is { } line)
        {
            if (string.IsNullOrWhiteSpace(line))
                continue;

            var fields = SplitCsvLine(line);
            var dict = new Dictionary<string, string>(headers.Count, StringComparer.OrdinalIgnoreCase);
            for (var i = 0; i < headers.Count; i++)
                dict[headers[i]] = i < fields.Count ? fields[i] : string.Empty;
            rows.Add(dict);
        }

        return rows;
    }

    private static List<string> SplitCsvLine(string line)
    {
        var result = new List<string>();
        var sb = new StringBuilder();
        var inQuotes = false;

        for (var i = 0; i < line.Length; i++)
        {
            var c = line[i];
            if (inQuotes)
            {
                if (c == '"')
                {
                    if (i + 1 < line.Length && line[i + 1] == '"')
                    {
                        sb.Append('"');
                        i++;
                    }
                    else
                    {
                        inQuotes = false;
                    }
                }
                else
                {
                    sb.Append(c);
                }
            }
            else if (c == '"')
            {
                inQuotes = true;
            }
            else if (c == ',')
            {
                result.Add(sb.ToString());
                sb.Clear();
            }
            else
            {
                sb.Append(c);
            }
        }

        result.Add(sb.ToString());
        return result;
    }

    private static int ParseInt(string value) =>
        int.Parse(value.Trim(), CultureInfo.InvariantCulture);

    private static double ParseDouble(string value) =>
        double.Parse(value.Trim(), CultureInfo.InvariantCulture);

    private static double? ParseNullableDouble(string value) =>
        string.IsNullOrWhiteSpace(value)
            ? null
            : double.Parse(value.Trim(), CultureInfo.InvariantCulture);

    private static CourtEnd ParseCourtEnd(string value) =>
        value.Trim().ToLowerInvariant() switch
        {
            "near" => CourtEnd.Near,
            "far" => CourtEnd.Far,
            _ => CourtEnd.Unknown
        };

    private static ServeNumber ParseServeNumber(string value) =>
        value.Trim().ToLowerInvariant() switch
        {
            "1st" or "1" => ServeNumber.First,
            "2nd" or "2" => ServeNumber.Second,
            _ => ServeNumber.Unknown
        };

    private static ServeResult ParseServeResult(string value) =>
        value.Trim().ToUpperInvariant() switch
        {
            "IN" => ServeResult.In,
            "FAULT" => ServeResult.Fault,
            _ => ServeResult.Unknown
        };
}
