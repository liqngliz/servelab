using System.Diagnostics;
using System.Globalization;
using System.Text.Json;

namespace ServeLab.ClipFetcher;

/// <summary>What the analysis pipeline needs to know about a clip, from ffprobe.</summary>
public sealed record ProbeSummary(
    int Width, int Height, int Rotation, string Orientation, double NominalFps, double AvgFps,
    double DurationS, string VideoCodec, string? PixFmt, int? AudioSampleRate, int? AudioChannels,
    FrameTiming Timing, string QualityHint);

public sealed record FrameTiming(int FramesSampled, double MeanDtMs, double SdDtMs, double MinDtMs, double MaxDtMs, bool VariableFrameRate);

public static class MediaProbe
{
    public static async Task<ProbeSummary?> ProbeAsync(string file, string ffprobe = "ffprobe", CancellationToken ct = default)
    {
        var json = await Run(ffprobe, ct, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", file);
        if (json is null) return null;
        using var doc = JsonDocument.Parse(json);
        var streams = doc.RootElement.GetProperty("streams").EnumerateArray().ToList();
        var v = streams.FirstOrDefault(s => s.GetProperty("codec_type").GetString() == "video");
        if (v.ValueKind == JsonValueKind.Undefined) return null;
        var a = streams.FirstOrDefault(s => s.GetProperty("codec_type").GetString() == "audio");

        int w = v.GetProperty("width").GetInt32(), h = v.GetProperty("height").GetInt32();
        int rot = Rotation(v);
        bool portrait = (rot % 180 != 0) ? w > h : h > w;
        double nominal = Rate(v, "r_frame_rate"), avg = Rate(v, "avg_frame_rate");
        double dur = double.TryParse(doc.RootElement.GetProperty("format").TryGetProperty("duration", out var d) ? d.GetString() : "0",
            NumberStyles.Float, CultureInfo.InvariantCulture, out var dd) ? dd : 0;

        var timing = await TimingAsync(file, ffprobe, ct);
        int shortSide = Math.Min(w, h);
        double fps = avg > 0 ? avg : nominal;
        var hint = shortSide < 720 || fps < 24 ? "below minimum (720p / 24 fps): low confidence"
                 : shortSide >= 2160 ? (fps >= 50 ? "4K high frame rate" : "4K")
                 : fps >= 50 ? "HD high frame rate" : "HD 30 fps baseline";

        return new ProbeSummary(w, h, rot, portrait ? "portrait" : "landscape", Math.Round(nominal, 3), Math.Round(avg, 3),
            Math.Round(dur, 3), v.GetProperty("codec_name").GetString() ?? "?",
            v.TryGetProperty("pix_fmt", out var pf) ? pf.GetString() : null,
            a.ValueKind != JsonValueKind.Undefined && a.TryGetProperty("sample_rate", out var sr) && int.TryParse(sr.GetString(), out var srv) ? srv : null,
            a.ValueKind != JsonValueKind.Undefined && a.TryGetProperty("channels", out var ch) ? ch.GetInt32() : null,
            timing, hint);
    }

    /// <summary>Frame timestamps of the first 30 s: detects variable frame rate (common on cheap phones).</summary>
    static async Task<FrameTiming> TimingAsync(string file, string ffprobe, CancellationToken ct)
    {
        var csv = await Run(ffprobe, ct, "-v", "error", "-select_streams", "v:0", "-read_intervals", "%+30",
            "-show_entries", "frame=best_effort_timestamp_time", "-of", "csv=p=0", file) ?? "";
        var t = csv.Split('\n', StringSplitOptions.RemoveEmptyEntries)
            .Select(s => double.TryParse(s.Trim().TrimEnd(','), NumberStyles.Float, CultureInfo.InvariantCulture, out var x) ? x : double.NaN)
            .Where(x => !double.IsNaN(x)).OrderBy(x => x).ToList();
        if (t.Count < 3) return new FrameTiming(t.Count, 0, 0, 0, 0, false);
        var dt = t.Zip(t.Skip(1), (p, q) => (q - p) * 1000).Where(x => x > 0).ToList();
        double mean = dt.Average(), sd = Math.Sqrt(dt.Sum(x => (x - mean) * (x - mean)) / Math.Max(1, dt.Count - 1));
        var sorted = dt.OrderBy(x => x).ToList();
        double median = sorted[sorted.Count / 2];
        bool vfr = sd / mean > 0.05 || sorted[^1] > 1.5 * median;
        return new FrameTiming(t.Count, Math.Round(mean, 3), Math.Round(sd, 3), Math.Round(sorted[0], 3), Math.Round(sorted[^1], 3), vfr);
    }

    static int Rotation(JsonElement v)
    {
        if (v.TryGetProperty("side_data_list", out var sdl))
            foreach (var s in sdl.EnumerateArray())
                if (s.TryGetProperty("rotation", out var r)) return Math.Abs(r.GetInt32()) % 360;
        if (v.TryGetProperty("tags", out var tags) && tags.TryGetProperty("rotate", out var rt) && int.TryParse(rt.GetString(), out var rr))
            return Math.Abs(rr) % 360;
        return 0;
    }

    static double Rate(JsonElement v, string key)
    {
        if (!v.TryGetProperty(key, out var r)) return 0;
        var p = (r.GetString() ?? "0/1").Split('/');
        return p.Length == 2 && double.TryParse(p[0], CultureInfo.InvariantCulture, out var n) && double.TryParse(p[1], CultureInfo.InvariantCulture, out var d) && d != 0 ? n / d : 0;
    }

    static async Task<string?> Run(string exe, CancellationToken ct, params string[] args)
    {
        var psi = new ProcessStartInfo(exe) { RedirectStandardOutput = true, RedirectStandardError = true, UseShellExecute = false };
        foreach (var a in args) psi.ArgumentList.Add(a);
        try
        {
            using var p = Process.Start(psi)!;
            var o = p.StandardOutput.ReadToEndAsync(ct);
            _ = p.StandardError.ReadToEndAsync(ct);
            await p.WaitForExitAsync(ct);
            return p.ExitCode == 0 ? await o : null;
        }
        catch (System.ComponentModel.Win32Exception) { return null; }
    }
}
