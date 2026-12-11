using System.Diagnostics;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using ServeLab.Core.Detection;
using ServeLab.Pipeline;

namespace ServeLab.Validation;

public sealed record BallStreamResult(
    int TotalFrames,
    int DisplayWidth,
    int DisplayHeight,
    IReadOnlyList<BallDetection> Detections,
    double ElapsedMs)
{
    public double Coverage => TotalFrames > 0 ? (double)Detections.Count / TotalFrames : 0.0;
    public double MsPerFrame => TotalFrames > 0 ? ElapsedMs / TotalFrames : 0.0;
}

/// <summary>
/// Test-only native ONNX Runtime IBallDetector backed by WASB-SBDT (wasb_tennis.onnx)
/// and shared pure-C# WasbBallCodec preprocessing/postprocessing.
/// </summary>
public sealed class OnnxWasbBallDetector : IBallDetector, IDisposable
{
    private readonly InferenceSession _session;
    private readonly string _inputName;
    private readonly string _outputName;
    private readonly float _scoreThreshold;
    private readonly IReadOnlyList<NormalizedRect> _overlayMasks;

    // Enabled only while the validation fixture scores two consumers of a short, buffered clip.
    private Dictionary<(VideoFrame First, VideoFrame Second, VideoFrame Third), float[]>? _fullFrameHeatmaps;

    internal object CacheParameters { get; }

    internal void SetFullFrameInferenceReuse(bool enabled) =>
        _fullFrameHeatmaps = enabled ? new() : null;

    public OnnxWasbBallDetector(
        string onnxModelPath,
        float scoreThreshold = WasbBallCodec.DefaultScoreThreshold,
        IReadOnlyList<NormalizedRect>? overlayMasks = null,
        int intraOpThreads = 4)
    {
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX ball detector weights missing: {onnxModelPath}", onnxModelPath);

        using var opts = new SessionOptions
        {
            GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            IntraOpNumThreads = intraOpThreads,
            InterOpNumThreads = 1
        };

        var coreMlEnabled = false;
        if (OperatingSystem.IsMacOS())
        {
            try
            {
                opts.AppendExecutionProvider_CoreML(CoreMLFlags.COREML_FLAG_USE_NONE);
                coreMlEnabled = true;
            }
            catch
            {
                // Fall back cleanly to CPU execution provider if CoreML is unavailable.
            }
        }

        _session = new InferenceSession(onnxModelPath, opts);
        _inputName = _session.InputMetadata.Keys.First();
        _outputName = _session.OutputMetadata.Keys.First();
        _scoreThreshold = scoreThreshold;
        _overlayMasks = overlayMasks ?? WasbBallCodec.DefaultOverlayMasks;
        CacheParameters = new { scoreThreshold, Masks = _overlayMasks, intraOpThreads, coreMlEnabled };
    }

    public Task<IReadOnlyList<BallDetection>> DetectBallAsync(
        IReadOnlyList<VideoFrame> frames,
        CancellationToken cancellationToken = default)
    {
        return Task.FromResult<IReadOnlyList<BallDetection>>(
            RunSequence(frames, maxCandidatesPerFrame: 1, scoreThreshold: _scoreThreshold, cropRegion: null, cancellationToken));
    }

    public Task<IReadOnlyList<BallDetection>> DetectBallCandidatesAsync(
        IReadOnlyList<VideoFrame> frames,
        int maxCandidatesPerFrame = 3,
        float? scoreThreshold = null,
        CancellationToken cancellationToken = default)
    {
        var thresh = scoreThreshold ?? _scoreThreshold;
        if (frames.Count < 6 || !IsHighFpsSequence(frames))
            return Task.FromResult<IReadOnlyList<BallDetection>>(
                RunSequence(frames, maxCandidatesPerFrame, thresh, cropRegion: null, cancellationToken));

        // On 50-60+ fps video (e.g. 59 fps practice), interleave even and odd frames so WASB-SBDT
        // sees its 30 fps training motion scale while returning detections for every single frame.
        var evenFrames = new List<VideoFrame>((frames.Count + 1) / 2);
        var oddFrames = new List<VideoFrame>(frames.Count / 2);
        for (var i = 0; i < frames.Count; i++)
        {
            if ((i & 1) == 0) evenFrames.Add(frames[i]);
            else oddFrames.Add(frames[i]);
        }

        var merged = RunSequence(evenFrames, maxCandidatesPerFrame, thresh, cropRegion: null, cancellationToken);
        merged.AddRange(RunSequence(oddFrames, maxCandidatesPerFrame, thresh, cropRegion: null, cancellationToken));
        merged.Sort((a, b) =>
        {
            var c = a.FrameIndex.CompareTo(b.FrameIndex);
            return c != 0 ? c : b.Confidence.CompareTo(a.Confidence);
        });
        return Task.FromResult<IReadOnlyList<BallDetection>>(merged);
    }

    public Task<IReadOnlyList<BallDetection>> DetectBallInCropAsync(
        IReadOnlyList<VideoFrame> frames,
        NormalizedRect cropRegion,
        int maxCandidatesPerFrame = 2,
        float? scoreThreshold = null,
        CancellationToken cancellationToken = default)
    {
        var thresh = scoreThreshold ?? Math.Min(_scoreThreshold, 0.35f);
        return Task.FromResult<IReadOnlyList<BallDetection>>(
            RunSequence(frames, maxCandidatesPerFrame, thresh, cropRegion, cancellationToken));
    }

    private List<BallDetection> RunSequence(
        IReadOnlyList<VideoFrame> frames,
        int maxCandidatesPerFrame,
        float scoreThreshold,
        NormalizedRect? cropRegion,
        CancellationToken cancellationToken)
    {
        if (frames.Count == 0)
            return [];

        var detections = new List<BallDetection>();
        var inputBuffer = new float[WasbBallCodec.InputTensorLength];

        for (var i = 0; i < frames.Count; i += WasbBallCodec.FramesPerPass)
        {
            cancellationToken.ThrowIfCancellationRequested();

            VideoFrame f0, f1, f2;
            int emitFromSlot;
            int emitToSlotExclusive;
            if (i + 2 < frames.Count)
            {
                f0 = frames[i];
                f1 = frames[i + 1];
                f2 = frames[i + 2];
                emitFromSlot = 0;
                emitToSlotExclusive = WasbBallCodec.FramesPerPass;
            }
            else if (frames.Count >= 3)
            {
                var start = frames.Count - 3;
                f0 = frames[start];
                f1 = frames[start + 1];
                f2 = frames[start + 2];
                emitFromSlot = i - start;
                emitToSlotExclusive = WasbBallCodec.FramesPerPass;
            }
            else
            {
                f0 = frames[0];
                f1 = frames[Math.Min(1, frames.Count - 1)];
                f2 = frames[^1];
                emitFromSlot = 0;
                emitToSlotExclusive = frames.Count;
            }

            RunTriple(f0, f1, f2, emitFromSlot, emitToSlotExclusive, inputBuffer, detections, maxCandidatesPerFrame, scoreThreshold, cropRegion);
        }

        return detections;
    }

    private static bool IsHighFpsSequence(IReadOnlyList<VideoFrame> frames)
    {
        var dts = new List<double>(Math.Min(frames.Count - 1, 20));
        var limit = Math.Min(frames.Count, 21);
        for (var i = 1; i < limit; i++)
        {
            var dt = frames[i].TimestampSeconds - frames[i - 1].TimestampSeconds;
            if (dt > 0.001) dts.Add(dt);
        }
        if (dts.Count == 0) return false;
        dts.Sort();
        return dts[dts.Count / 2] < 0.022; // > ~45 fps
    }

    /// <summary>
    /// Streams frames 3 at a time from IVideoSource so even 4K clips never hold the whole video in memory.
    /// </summary>
    public async Task<BallStreamResult> DetectStreamAsync(
        IVideoSource video,
        double? startSeconds = null,
        double? endSeconds = null,
        int? targetFps = null,
        CancellationToken cancellationToken = default)
    {
        var t0 = Stopwatch.GetTimestamp();
        var detections = new List<BallDetection>();
        var inputBuffer = new float[WasbBallCodec.InputTensorLength];
        var window = new List<VideoFrame>(3);
        var lastTriplet = new VideoFrame[3];
        var totalFrames = 0;
        var width = 0;
        var height = 0;

        await foreach (var frame in video.ReadFramesAsync(startSeconds, endSeconds, targetFps, cancellationToken))
        {
            width = frame.Width;
            height = frame.Height;
            totalFrames++;
            window.Add(frame);

            if (window.Count == 3)
            {
                RunTriple(window[0], window[1], window[2], emitFromSlot: 0, emitToSlotExclusive: WasbBallCodec.FramesPerPass, inputBuffer, detections);
                lastTriplet[0] = window[0];
                lastTriplet[1] = window[1];
                lastTriplet[2] = window[2];
                window.Clear();
            }
        }

        // Flush remaining 1 or 2 tail frames using previous frames for temporal context.
        if (window.Count > 0)
        {
            if (totalFrames >= 3)
            {
                var f0 = window.Count == 1 ? lastTriplet[1] : lastTriplet[2];
                var f1 = window.Count == 1 ? lastTriplet[2] : window[0];
                var f2 = window[^1];
                var emitFrom = 3 - window.Count;
                RunTriple(f0, f1, f2, emitFromSlot: emitFrom, emitToSlotExclusive: WasbBallCodec.FramesPerPass, inputBuffer, detections);
            }
            else
            {
                var f0 = window[0];
                var f1 = window[Math.Min(1, window.Count - 1)];
                var f2 = window[^1];
                RunTriple(f0, f1, f2, emitFromSlot: 0, emitToSlotExclusive: window.Count, inputBuffer, detections);
            }
        }

        var elapsedMs = Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
        return new BallStreamResult(totalFrames, width, height, detections, elapsedMs);
    }

    private void RunTriple(
        VideoFrame f0,
        VideoFrame f1,
        VideoFrame f2,
        int emitFromSlot,
        int emitToSlotExclusive,
        float[] inputBuffer,
        List<BallDetection> output,
        int maxCandidatesPerFrame = 1,
        float? scoreThreshold = null,
        NormalizedRect? cropRegion = null)
    {
        var thresh = scoreThreshold ?? _scoreThreshold;
        var triplet = (f0, f1, f2);
        var reusableHeatmaps = cropRegion is null ? _fullFrameHeatmaps : null;
        if (reusableHeatmaps is not null && reusableHeatmaps.TryGetValue(triplet, out var heatmap))
        {
            ExtractDetections(heatmap, f0, f1, f2, emitFromSlot, emitToSlotExclusive, output, maxCandidatesPerFrame, thresh, cropRegion);
            return;
        }

        WasbBallCodec.FillInputTensor(
            f0.RgbaPixels.Span,
            f1.RgbaPixels.Span,
            f2.RgbaPixels.Span,
            f0.Width,
            f0.Height,
            inputBuffer,
            _overlayMasks,
            cropRegion);

        var tensor = new DenseTensor<float>(inputBuffer, [1, WasbBallCodec.ChannelsPerPass, WasbBallCodec.InputHeight, WasbBallCodec.InputWidth]);
        using var results = _session.Run([NamedOnnxValue.CreateFromTensor(_inputName, tensor)]);
        var outTensor = results.First(r => r.Name == _outputName).AsTensor<float>();

        var dense = outTensor as DenseTensor<float> ?? outTensor.ToDenseTensor();
        var span = dense.Buffer.Span;
        if (reusableHeatmaps is not null)
            reusableHeatmaps.Add(triplet, span.ToArray());
        ExtractDetections(span, f0, f1, f2, emitFromSlot, emitToSlotExclusive, output, maxCandidatesPerFrame, thresh, cropRegion);
    }

    private void ExtractDetections(
        ReadOnlySpan<float> span,
        VideoFrame f0,
        VideoFrame f1,
        VideoFrame f2,
        int emitFromSlot,
        int emitToSlotExclusive,
        List<BallDetection> output,
        int maxCandidatesPerFrame,
        float thresh,
        NormalizedRect? cropRegion)
    {
        ReadOnlySpan<VideoFrame> slotFrames = [f0, f1, f2];

        for (var slot = emitFromSlot; slot < emitToSlotExclusive; slot++)
        {
            var frame = slotFrames[slot];

            var hm = span.Slice(slot * WasbBallCodec.PlaneSize, WasbBallCodec.PlaneSize);
            var cands = WasbBallCodec.ExtractCandidates(hm, frame.Width, frame.Height, thresh, _overlayMasks, maxCandidatesPerFrame, cropRegion);
            foreach (var c in cands)
            {
                output.Add(new BallDetection(
                    FrameIndex: frame.Index,
                    TimestampSeconds: frame.TimestampSeconds,
                    X: c.X,
                    Y: c.Y,
                    Confidence: c.PeakProbability,
                    StreakAngleRad: c.StreakAngleRad));
            }
        }
    }

    public void Dispose() => _session.Dispose();
}
