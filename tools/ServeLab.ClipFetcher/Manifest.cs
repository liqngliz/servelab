using System.Text;

namespace ServeLab.ClipFetcher;

/// <summary>One row of validation/manifest.csv.</summary>
public sealed record ManifestEntry(
    string Id, string Tier, string Kind, string Source, string Url, string Title,
    string License, string LicenseUrl, string CameraView, string FpsNote, string SlowMotion,
    string GroundTruth, string GtValue, string UseFor, string Fetch, string Section, string Notes)
{
    public bool IsDownloadable => Kind is "video" or "audio";
}

public static class Manifest
{
    static readonly string[] Columns =
    {
        "id","tier","kind","source","url","title","license","license_url","camera_view","fps_note",
        "slow_motion","ground_truth","gt_value","use_for","fetch","section","notes"
    };

    public static List<ManifestEntry> Load(string path)
    {
        var rows = Csv.Read(File.ReadAllText(path, Encoding.UTF8));
        if (rows.Count == 0) throw new InvalidDataException("Manifest is empty.");
        var header = rows[0].Select(h => h.Trim().ToLowerInvariant()).ToList();
        foreach (var c in Columns)
            if (!header.Contains(c)) throw new InvalidDataException($"Manifest is missing column '{c}'.");
        string Get(List<string> r, string c) { var i = header.IndexOf(c); return i < r.Count ? r[i].Trim() : ""; }

        var list = new List<ManifestEntry>();
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        for (int n = 1; n < rows.Count; n++)
        {
            var r = rows[n];
            if (r.All(string.IsNullOrWhiteSpace)) continue;
            var e = new ManifestEntry(Get(r, "id"), Get(r, "tier").ToUpperInvariant(), Get(r, "kind"), Get(r, "source"),
                Get(r, "url"), Get(r, "title"), Get(r, "license"), Get(r, "license_url"), Get(r, "camera_view"),
                Get(r, "fps_note"), Get(r, "slow_motion"), Get(r, "ground_truth"), Get(r, "gt_value"),
                Get(r, "use_for"), Get(r, "fetch"), Get(r, "section"), Get(r, "notes"));
            if (string.IsNullOrEmpty(e.Id)) throw new InvalidDataException($"Row {n + 1}: empty id.");
            if (!IsSafeId(e.Id)) throw new InvalidDataException($"Row {n + 1}: id '{e.Id}' may only use letters, digits, '-', '_' and '.'.");
            if (!seen.Add(e.Id)) throw new InvalidDataException($"Row {n + 1}: duplicate id '{e.Id}'.");
            if (e.Tier is not ("A" or "B" or "D")) throw new InvalidDataException($"Row {n + 1}: tier must be A, B or D.");
            list.Add(e);
        }
        return list;
    }

    static bool IsSafeId(string id) => id.All(ch => char.IsLetterOrDigit(ch) || ch is '-' or '_' or '.') && !id.StartsWith('.');
}

/// <summary>Minimal RFC 4180 CSV reader/writer (quotes, escaped quotes, newlines in fields).</summary>
public static class Csv
{
    public static List<List<string>> Read(string text)
    {
        var rows = new List<List<string>>();
        var row = new List<string>();
        var field = new StringBuilder();
        bool inQuotes = false;
        for (int i = 0; i < text.Length; i++)
        {
            char c = text[i];
            if (inQuotes)
            {
                if (c == '"')
                {
                    if (i + 1 < text.Length && text[i + 1] == '"') { field.Append('"'); i++; }
                    else inQuotes = false;
                }
                else field.Append(c);
            }
            else if (c == '"') inQuotes = true;
            else if (c == ',') { row.Add(field.ToString()); field.Clear(); }
            else if (c == '\n' || c == '\r')
            {
                if (c == '\r' && i + 1 < text.Length && text[i + 1] == '\n') i++;
                row.Add(field.ToString()); field.Clear();
                rows.Add(row); row = new List<string>();
            }
            else field.Append(c);
        }
        if (field.Length > 0 || row.Count > 0) { row.Add(field.ToString()); rows.Add(row); }
        return rows;
    }

    public static string Escape(string s) =>
        s.IndexOfAny(new[] { ',', '"', '\n', '\r' }) >= 0 ? "\"" + s.Replace("\"", "\"\"") + "\"" : s;
}
