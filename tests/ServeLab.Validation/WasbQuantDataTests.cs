using System.Globalization;
using System.Security.Cryptography;
using System.Text.Json;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using ServeLab.Core.Detection;
using ServeLab.Pipeline;
using Xunit.Abstractions;

namespace ServeLab.Validation;

/// <summary>
/// HANDOFF.md section 1A: WASB input triples from real footage for the quantization study (tools/wasb-quant).
/// Calibration: the owner recording only, label-free (benchmark footage must not train or calibrate a model).
/// Evaluation: the three benchmark full videos, stratified by labelled shot times, scoring only.
/// Tensors: WasbBallCodec, default overlay masks, 30 fps triples (mobile cap). Reference: native ORT CPU, FP32.
/// Writes SERVELAB_QUANT_DIR (default ../serve-app-handoff/servelab-data/quant); skipped when unset.
/// </summary>
public sealed class WasbQuantDataTests(ITestOutputHelper output)
{
    private const int Seed = 7;
    private const int PreprocessVersion = 1;
    private const string OwnerRecording = "12-14-2026-Filtered-Rallies.mp4";

    private sealed record Sample(string Id, string Split, string Recording, string File, string Stratum, double T0, bool Crop, double? CropSide = null);

    [Fact]
    [Trait("Category", "Quantization")]
    public async Task WriteCalibrationAndEvaluationTriples()
    {
        var outDir = Environment.GetEnvironmentVariable("SERVELAB_QUANT_DIR");
        if (string.IsNullOrEmpty(outDir))
        {
            output.WriteLine("SERVELAB_QUANT_DIR unset: skipped.");
            return;
        }

        var paths = ValidationPaths.Discover();
        var fullDir = paths.FullVideosDir;
        Directory.CreateDirectory(Path.Combine(outDir, "tensors"));
        var rng = new Random(Seed);
        var samples = new List<Sample>();

        // Calibration: owner recording, uniform timestamps, no labels.
        var owner = Path.Combine(fullDir, OwnerRecording);
        var ownerDur = (await new FfprobeVideoSource("owner", owner).ProbeAsync()).DurationSeconds;
        for (var i = 0; i < 64; i++)
        {
            var t = Math.Round(0.2 + rng.NextDouble() * (ownerDur - 0.6), 3);
            samples.Add(new($"cal-{i:D3}", "calib", "owner", owner, "uniform", t, Crop: i % 2 == 1, CropSide: 0.18 + rng.NextDouble() * 0.47));
        }

        // Evaluation: benchmark recordings, strata from labelled shot times (scoring only).
        var shots = File.ReadAllLines(paths.ShotTimesCsvPath).Skip(1)
            .Select(l => l.Split(','))
            .Select(c => (Video: c[0], Shot: c[1], Contact: double.Parse(c[3], CultureInfo.InvariantCulture)))
            .ToList();
        foreach (var rec in new[] { "d1-match", "practice", "rec-match" })
        {
            var file = Path.Combine(fullDir, $"{rec}_full_blurred.mp4");
            var dur = (await new FfprobeVideoSource(rec, file).ProbeAsync()).DurationSeconds;
            var mine = shots.Where(s => s.Video.StartsWith(rec, StringComparison.Ordinal)).ToList();
            var serves = Pick(rng, mine.Where(s => s.Shot == "Serve").Select(s => s.Contact).ToList(), 12);
            var rally = Pick(rng, mine.Where(s => s.Shot != "Serve").Select(s => s.Contact).ToList(), 8);
            var n = 0;
            void Add(string stratum, double t, bool crop, double? side = null)
            {
                t = Math.Clamp(Math.Round(t, 3), 0.1, dur - 0.3);
                samples.Add(new($"{rec}-{n++:D3}", "eval", rec, file, stratum, t, crop, side ?? (crop ? 0.18 + rng.NextDouble() * 0.47 : null)));
            }

            foreach (var c in serves) { Add("contact", c - 1.0 / 30, false); Add("contact", c - 1.0 / 30, true); }
            foreach (var c in serves) { Add("flight", c + 0.15 + rng.NextDouble() * 0.45, false); }
            foreach (var c in serves.Take(6)) { Add("flight", c + 0.15 + rng.NextDouble() * 0.45, true); }
            foreach (var c in serves.Take(8)) { Add("bounce-approx", c + 0.6 + rng.NextDouble() * 0.4, false); }
            foreach (var c in serves.Take(4)) { Add("bounce-gap", c + 0.6 + rng.NextDouble() * 0.4, true, 0.36); }
            foreach (var c in rally) Add("rally", c - 1.0 / 30, false);
            var empty = 0;
            while (empty < 8)
            {
                var t = 0.2 + rng.NextDouble() * (dur - 0.6);
                if (mine.All(s => Math.Abs(s.Contact - t) > 2.0)) { Add("empty", t, false); empty++; }
            }
            for (var i = 0; i < 8; i++) Add("uniform", 0.2 + rng.NextDouble() * (dur - 0.6), false);
        }

        using var opts = new SessionOptions { GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL, IntraOpNumThreads = 4 };
        using var session = new InferenceSession(paths.WasbOnnxModelPath, opts);
        var input = session.InputMetadata.Keys.First();
        var masks = WasbBallCodec.DefaultOverlayMasks;
        var items = new List<object>();
        var tensor = new float[WasbBallCodec.InputTensorLength];

        foreach (var s in samples)
        {
            await using var video = new FfprobeVideoSource(s.Id, s.File);
            var frames = new List<VideoFrame>();
            await foreach (var f in video.ReadFramesAsync(s.T0, s.T0 + 0.2, targetFps: 30))
            {
                frames.Add(f);
                if (frames.Count == 3) break;
            }
            if (frames.Count < 3)
            {
                output.WriteLine($"{s.Id}: only {frames.Count} frames at {s.T0}");
                continue;
            }

            var (w, h) = (frames[0].Width, frames[0].Height);
            NormalizedRect? crop = null;
            if (s.Crop)
            {
                // Label-free crop placement, as production pass 2: centred on the FP32 full-frame detection.
                Fill(frames, tensor, masks, null);
                var full = Run(session, input, tensor);
                var best = WasbBallCodec.ExtractCandidates(full.AsSpan(WasbBallCodec.PlaneSize, WasbBallCodec.PlaneSize), w, h, 0.42f, masks, 1);
                var side = s.CropSide!.Value;
                var (cx, cy) = best.Count > 0 ? (best[0].X / w, best[0].Y / h) : (0.2 + rng.NextDouble() * 0.6, 0.2 + rng.NextDouble() * 0.6);
                crop = new NormalizedRect(Math.Clamp(cx - side / 2, 0, 1 - side), Math.Clamp(cy - side / 2, 0, 1 - side), side, side);
            }

            Fill(frames, tensor, masks, crop);
            var bytes = new byte[tensor.Length * 4];
            Buffer.BlockCopy(tensor, 0, bytes, 0, bytes.Length);
            await File.WriteAllBytesAsync(Path.Combine(outDir, "tensors", s.Id + ".f32"), bytes);

            var heat = Run(session, input, tensor);
            var threshold = crop is null ? 0.42f : 0.30f;
            var native = new List<double[]>();
            for (var slot = 0; slot < 3; slot++)
                foreach (var c in WasbBallCodec.ExtractCandidates(heat.AsSpan(slot * WasbBallCodec.PlaneSize, WasbBallCodec.PlaneSize), w, h, threshold, masks, crop is null ? 3 : 2, crop))
                    native.Add([slot, Math.Round(c.X, 3), Math.Round(c.Y, 3), Math.Round(c.PeakProbability, 5), Math.Round(c.ScoreSum, 4)]);

            items.Add(new
            {
                id = s.Id,
                split = s.Split,
                recording = s.Recording,
                stratum = s.Stratum,
                t0 = s.T0,
                times = frames.Select(f => Math.Round(f.TimestampSeconds, 4)).ToArray(),
                srcW = w,
                srcH = h,
                crop = crop is { } r ? new[] { Math.Round(r.X, 5), Math.Round(r.Y, 5), Math.Round(r.Width, 5), Math.Round(r.Height, 5) } : null,
                threshold,
                maxCandidates = crop is null ? 3 : 2,
                tensor = $"tensors/{s.Id}.f32",
                native
            });
        }

        var manifest = new
        {
            seed = Seed,
            preprocessVersion = PreprocessVersion,
            frameRate = 30,
            masks = masks.Select(m => new[] { m.X, m.Y, m.Width, m.Height }),
            model = Path.GetFileName(paths.WasbOnnxModelPath),
            modelSha256 = Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(paths.WasbOnnxModelPath))),
            reference = $"native ONNX Runtime {typeof(InferenceSession).Assembly.GetName().Version} CPU, FP32, ORT_ENABLE_ALL",
            calibrationSource = OwnerRecording,
            items
        };
        await File.WriteAllTextAsync(Path.Combine(outDir, "manifest.json"), JsonSerializer.Serialize(manifest, new JsonSerializerOptions { WriteIndented = true }));
        output.WriteLine($"{items.Count} triples -> {outDir}");
    }

    private static List<double> Pick(Random rng, List<double> from, int n) =>
        from.OrderBy(_ => rng.Next()).Take(n).Order().ToList();

    private static void Fill(List<VideoFrame> f, float[] dst, IReadOnlyList<NormalizedRect> masks, NormalizedRect? crop) =>
        WasbBallCodec.FillInputTensor(f[0].RgbaPixels.Span, f[1].RgbaPixels.Span, f[2].RgbaPixels.Span, f[0].Width, f[0].Height, dst, masks, crop);

    private static float[] Run(InferenceSession session, string input, float[] tensor)
    {
        var t = new DenseTensor<float>(tensor, [1, WasbBallCodec.ChannelsPerPass, WasbBallCodec.InputHeight, WasbBallCodec.InputWidth]);
        using var r = session.Run([NamedOnnxValue.CreateFromTensor(input, t)]);
        return r.First().AsEnumerable<float>().ToArray();
    }
}
