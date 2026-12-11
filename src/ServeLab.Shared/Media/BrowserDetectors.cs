using ServeLab.Core.Calibration;
using ServeLab.Core.Detection;
using ServeLab.Pipeline;

namespace ServeLab.Shared.Media;

/// <summary>
/// Browser WASB ball detector. Triple grouping, the 50-60 fps even/odd interleave and candidate decoding
/// match the native validation runner (OnnxWasbBallDetector); only the model run happens in the worker,
/// on full-resolution frames decoded there. Coordinates are full display pixels.
/// </summary>
internal sealed class BrowserBallDetector(
    BrowserMediaFileSession session, float scoreThreshold, IReadOnlyList<NormalizedRect> overlayMasks) : IBallDetector
{
    private int Width => session.Info.DisplayWidth;
    private int Height => session.Info.DisplayHeight;

    public async Task<IReadOnlyList<BallDetection>> DetectBallAsync(
        IReadOnlyList<VideoFrame> frames, CancellationToken cancellationToken = default) =>
        await RunSequenceAsync(frames, 1, scoreThreshold, null, cancellationToken);

    public async Task<IReadOnlyList<BallDetection>> DetectBallCandidatesAsync(
        IReadOnlyList<VideoFrame> frames,
        int maxCandidatesPerFrame = 3,
        float? threshold = null,
        CancellationToken cancellationToken = default)
    {
        var thresh = threshold ?? scoreThreshold;
        if (frames.Count < 6 || !IsHighFpsSequence(frames))
            return await RunSequenceAsync(frames, maxCandidatesPerFrame, thresh, null, cancellationToken);

        var even = new List<VideoFrame>((frames.Count + 1) / 2);
        var odd = new List<VideoFrame>(frames.Count / 2);
        for (var i = 0; i < frames.Count; i++)
            (i % 2 == 0 ? even : odd).Add(frames[i]);

        var merged = await RunSequenceAsync(even, maxCandidatesPerFrame, thresh, null, cancellationToken);
        merged.AddRange(await RunSequenceAsync(odd, maxCandidatesPerFrame, thresh, null, cancellationToken));
        merged.Sort((a, b) =>
        {
            var c = a.FrameIndex.CompareTo(b.FrameIndex);
            return c != 0 ? c : b.Confidence.CompareTo(a.Confidence);
        });
        return merged;
    }

    public async Task<IReadOnlyList<BallDetection>> DetectBallInCropAsync(
        IReadOnlyList<VideoFrame> frames,
        NormalizedRect cropRegion,
        int maxCandidatesPerFrame = 2,
        float? threshold = null,
        CancellationToken cancellationToken = default) =>
        await RunSequenceAsync(frames, maxCandidatesPerFrame, threshold ?? Math.Min(scoreThreshold, 0.35f), cropRegion, cancellationToken);

    private async Task<List<BallDetection>> RunSequenceAsync(
        IReadOnlyList<VideoFrame> frames, int maxCandidates, float thresh, NormalizedRect? crop, CancellationToken ct)
    {
        if (frames.Count == 0)
            return [];

        var triples = new List<(VideoFrame[] Frames, int From, int To)>();
        for (var i = 0; i < frames.Count; i += WasbBallCodec.FramesPerPass)
        {
            if (i + 2 < frames.Count)
                triples.Add(([frames[i], frames[i + 1], frames[i + 2]], 0, WasbBallCodec.FramesPerPass));
            else if (frames.Count >= 3)
            {
                var start = frames.Count - 3;
                triples.Add(([frames[start], frames[start + 1], frames[start + 2]], i - start, WasbBallCodec.FramesPerPass));
            }
            else
                triples.Add(([frames[0], frames[Math.Min(1, frames.Count - 1)], frames[^1]], 0, frames.Count));
        }

        var slots = await session.RunWasbAsync(
            triples.Select(t => new BrowserMediaFileSession.WasbTriple(t.Frames.Select(f => f.TimestampSeconds).ToArray(), t.From, t.To)).ToList(),
            crop, overlayMasks, thresh, ct);

        var detections = new List<BallDetection>();
        var heatmap = new float[WasbBallCodec.PlaneSize];
        var s = 0;
        foreach (var t in triples)
        {
            for (var slot = t.From; slot < t.To; slot++)
            {
                var (idx, val) = slots[s++];
                if (idx.Length == 0)
                    continue;
                Array.Clear(heatmap);
                for (var k = 0; k < idx.Length; k++)
                    heatmap[idx[k]] = val[k];
                var frame = t.Frames[slot];
                foreach (var c in WasbBallCodec.ExtractCandidates(heatmap, Width, Height, thresh, overlayMasks, maxCandidates, crop))
                    detections.Add(new BallDetection(frame.Index, frame.TimestampSeconds, c.X, c.Y, c.PeakProbability, c.StreakAngleRad));
            }
        }

        return detections;
    }

    private static bool IsHighFpsSequence(IReadOnlyList<VideoFrame> frames)
    {
        var dts = new List<double>();
        var limit = Math.Min(frames.Count, 21);
        for (var i = 1; i < limit; i++)
        {
            var dt = frames[i].TimestampSeconds - frames[i - 1].TimestampSeconds;
            if (dt > 0.001) dts.Add(dt);
        }
        if (dts.Count == 0) return false;
        dts.Sort();
        return dts[dts.Count / 2] < 0.022;
    }
}

/// <summary>Browser MoveNet MultiPose detector; decoding is MoveNetCodec.DecodeOutput, as in the native runner.</summary>
internal sealed class BrowserPoseDetector(
    BrowserMediaFileSession session, IReadOnlyList<NormalizedRect> overlayMasks,
    int maxSide = MoveNetCodec.DefaultMaxSide, double minPersonScore = MoveNetCodec.DefaultMinPersonScore) : IPoseDetector
{
    public async Task<IReadOnlyList<PoseDetection>> DetectPoseAsync(
        IReadOnlyList<VideoFrame> frames, CancellationToken cancellationToken = default)
    {
        if (frames.Count == 0)
            return [];

        var outputs = await session.RunPoseAsync(frames.Select(f => f.TimestampSeconds).ToArray(), overlayMasks, maxSide, cancellationToken);
        var geom = MoveNetCodec.ComputeGeometry(session.Info.DisplayWidth, session.Info.DisplayHeight, maxSide);
        var results = new List<PoseDetection>(frames.Count);
        for (var k = 0; k < frames.Count; k++)
        {
            var people = MoveNetCodec.DecodeOutput(outputs.AsSpan(k * MoveNetCodec.OutputLength, MoveNetCodec.OutputLength), geom, minPersonScore, overlayMasks);
            results.Add(new PoseDetection(frames[k].Index, frames[k].TimestampSeconds, people.Count > 0 ? people[0].Score : 0.0, people));
        }

        return results;
    }
}

/// <summary>
/// CourtDetector on full-size pixels: frames that arrive as handles (empty or downscaled pixels) are decoded again
/// at full size by time, so calibration runs on the same pixels as the native runner.
/// </summary>
internal sealed class BrowserCourtDetector(BrowserMediaFileSession session, CourtDetector inner) : ICourtDetector, ICourtSequenceDetector
{
    public async Task<CourtCalibration> CalibrateAsync(VideoFrame frame, CancellationToken cancellationToken = default) =>
        await inner.CalibrateAsync((await WithFullPixelsAsync([frame], cancellationToken))[0], cancellationToken);

    public async Task<CourtSequenceCalibration> CalibrateSequenceAsync(IReadOnlyList<VideoFrame> frames, CancellationToken cancellationToken = default) =>
        await inner.CalibrateSequenceAsync(await WithFullPixelsAsync(frames, cancellationToken), cancellationToken);

    private async Task<IReadOnlyList<VideoFrame>> WithFullPixelsAsync(IReadOnlyList<VideoFrame> frames, CancellationToken ct)
    {
        var missing = frames.Where(f => !f.HasFullSizePixels).Select(f => f.TimestampSeconds).Distinct().ToList();
        if (missing.Count == 0)
            return frames;

        var full = new Dictionary<long, VideoFrame>();
        await foreach (var f in session.ReadFramesAtAsync(missing, ct))
            full[Key(f.TimestampSeconds)] = f;

        return frames.Select(f =>
        {
            if (f.HasFullSizePixels)
                return f;
            if (!full.TryGetValue(Key(f.TimestampSeconds), out var px))
                throw new InvalidOperationException($"No decoded frame at {f.TimestampSeconds:F6} s for court detection.");
            return f with { RgbaPixels = px.RgbaPixels, PixelWidth = px.PixelWidth, PixelHeight = px.PixelHeight };
        }).ToList();
    }

    private static long Key(double seconds) => (long)Math.Round(seconds * 1e6);
}
