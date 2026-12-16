using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.Json.Serialization;

namespace ServeLab.Pipeline;

/// <summary>
/// The saved analysis (analysis.json in the downloaded zip): the whole result and the serves used in the stats.
/// Opening it again restores the serve list, the stats and the per-serve calls without the source video.
/// </summary>
public static class AnalysisArchive
{
    public const string JsonName = "analysis.json";
    public const string CsvName = "serves.csv";
    public const int FormatVersion = 1;

    // IncludeFields: overlay polylines hold (X, Y) value tuples, which have fields only.
    public static readonly JsonSerializerOptions Options = new()
    {
        WriteIndented = true,
        IncludeFields = true,
        Converters = { new JsonStringEnumConverter() },
        NumberHandling = JsonNumberHandling.AllowNamedFloatingPointLiterals
    };

    /// <summary>File-name stem of serve <paramref name="index"/> (0-based): serve01, serve02, ...</summary>
    public static string ServeLabel(int index) => $"serve{index + 1:00}";

    public static string ToJson(VideoAnalysisResult result, IReadOnlySet<int> usedIndices, DateTime exportedUtc) =>
        JsonSerializer.Serialize(new
        {
            app = "ServeLab",
            format = FormatVersion,
            exportedUtc,
            servesUsedInStats = usedIndices.Order().Select(i => i + 1),
            result
        }, Options);

    /// <summary>
    /// Reads analysis.json. Returns the result and the 0-based indices the user had unticked
    /// (serves listed as used are kept; any other serve is excluded). Throws <see cref="FormatException"/> on a file
    /// that is not a saved analysis.
    /// </summary>
    public static (VideoAnalysisResult Result, HashSet<int> Excluded) FromJson(string json)
    {
        JsonNode? root;
        try
        {
            root = JsonNode.Parse(json);
        }
        catch (JsonException ex)
        {
            throw new FormatException("analysis.json is not valid JSON.", ex);
        }
        if (root is not JsonObject obj || obj["app"]?.GetValue<string>() != "ServeLab" || obj["result"] is not JsonObject resultNode)
            throw new FormatException("This zip is not a saved ServeLab analysis.");

        // Session statistics are recomputed from the serves; not needed to show the analysis.
        resultNode.Remove("Session");
        VideoAnalysisResult? result;
        try
        {
            result = resultNode.Deserialize<VideoAnalysisResult>(Options);
        }
        catch (JsonException ex)
        {
            throw new FormatException($"analysis.json could not be read: {ex.Message}", ex);
        }
        if (result is null)
            throw new FormatException("analysis.json holds no result.");

        var used = obj["servesUsedInStats"] is JsonArray arr
            ? arr.Select(n => n!.GetValue<int>() - 1).ToHashSet()
            : Enumerable.Range(0, result.Measurements.Count).ToHashSet();
        var excluded = Enumerable.Range(0, result.Measurements.Count).Where(i => !used.Contains(i)).ToHashSet();
        return (result, excluded);
    }

    public static string ToCsv(VideoAnalysisResult r, IReadOnlySet<int> used, Func<ServeMeasurement, string> call)
    {
        var csv = new StringBuilder("serve,contact_s,contact_height_m,used_in_stats,speed_kmh,speed_error_kmh,travel_kmh,end_kmh,topspin_rpm,sidespin_rpm,call,not_measured,contact_height_note\n");
        static string N(double? v) => v?.ToString("0.0", CultureInfo.InvariantCulture) ?? "";
        for (var i = 0; i < r.Measurements.Count; i++)
        {
            var m = r.Measurements[i];
            csv.Append(CultureInfo.InvariantCulture,
                $"{i + 1},{m.Serve.ContactSeconds.ToString("0.000", CultureInfo.InvariantCulture)},{(m.ContactHeightM is > 0 and var ch ? ch.ToString("0.00", CultureInfo.InvariantCulture) : "")},{(used.Contains(i) ? "yes" : "no")},{N(m.SpeedKmh)},{N(m.SpeedErrorBarKmh)},{N(m.FlightAverageSpeedKmh)},{N(m.FlightEndSpeedKmh)},{N(m.TopspinRpm)},{N(m.SidespinRpm)},\"{call(m).Replace("\"", "'")}\",\"{(m.NotMeasuredReason ?? "").Replace("\"", "'")}\",\"{(m.ContactHeightUnreliable ? "unreliable: " + m.ContactHeightNote : "")}\"\n");
        }
        return csv.ToString();
    }
}
