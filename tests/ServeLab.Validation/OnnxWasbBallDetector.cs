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

    public OnnxWasbBallDetector(
        string onnxModelPath,
        float scoreThreshold = WasbBallCodec.DefaultScoreThreshold,
        IReadOnlyList<NormalizedRect>? overlayMasks = null,
        int intraOpThreads = 4)
    {
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX ball detector weights missing: {onnxModelPath}", onnxModelPath);

        var opts = new SessionOptions
        {
            GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            IntraOpNumThreads = intraOpThreads,
            InterOpNumThreads = 1
        };

        if (OperatingSystem.IsMacOS())
        {
            try
            {
                opts.AppendExecutionProvider_CoreML(CoreMLFlags.COREML_FLAG_USE_NONE);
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
    }

    public Task<IReadOnlyList<BallDetection>> DetectBallAsync(
        IReadOnlyList<VideoFrame> frames,
        CancellationToken cancellationToken = default)
    {
        if (frames.Count == 0)
            return Task.FromResult<IReadOnlyList<BallDetection>>([]);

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

            RunTriple(f0, f1, f2, emitFromSlot, emitToSlotExclusive, inputBuffer, detections);
        }

        return Task.FromResult<IReadOnlyList<BallDetection>>(detections);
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
        List<BallDetection> output)
    {
        WasbBallCodec.FillInputTensor(
            f0.RgbaPixels.Span,
            f1.RgbaPixels.Span,
            f2.RgbaPixels.Span,
            f0.Width,
            f0.Height,
            inputBuffer,
            _overlayMasks);

        var tensor = new DenseTensor<float>(inputBuffer, [1, WasbBallCodec.ChannelsPerPass, WasbBallCodec.InputHeight, WasbBallCodec.InputWidth]);
        using var results = _session.Run([NamedOnnxValue.CreateFromTensor(_inputName, tensor)]);
        var outTensor = results.First(r => r.Name == _outputName).AsTensor<float>();

        var dense = outTensor as DenseTensor<float> ?? outTensor.ToDenseTensor();
        var span = dense.Buffer.Span;
        ReadOnlySpan<VideoFrame> slotFrames = [f0, f1, f2];

        for (var slot = emitFromSlot; slot < emitToSlotExclusive; slot++)
        {
            var frame = slotFrames[slot];

            var hm = span.Slice(slot * WasbBallCodec.PlaneSize, WasbBallCodec.PlaneSize);
            var cand = WasbBallCodec.ExtractBestCandidate(hm, frame.Width, frame.Height, _scoreThreshold, _overlayMasks);
            if (cand is { } c)
            {
                output.Add(new BallDetection(
                    FrameIndex: frame.Index,
                    TimestampSeconds: frame.TimestampSeconds,
                    X: c.X,
                    Y: c.Y,
                    Confidence: c.PeakProbability));
            }
        }
    }

    public void Dispose() => _session.Dispose();
}
