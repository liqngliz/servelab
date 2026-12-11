using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using ServeLab.Core.Detection;
using ServeLab.Pipeline;

namespace ServeLab.Validation;

/// <summary>
/// Test-only native ONNX Runtime IPoseDetector backed by MoveNet MultiPose Lightning
/// (movenet_multipose_lightning.onnx, Apache-2.0) behind the model-agnostic IPoseDetector interface.
/// </summary>
public sealed class OnnxMoveNetPoseDetector : IPoseDetector, IDisposable
{
    private readonly InferenceSession _session;
    private readonly string _inputName;
    private readonly string _outputName;
    private readonly int _maxSide;
    private readonly double _minPersonScore;
    private readonly IReadOnlyList<NormalizedRect> _overlayMasks;

    internal object CacheParameters { get; }

    public OnnxMoveNetPoseDetector(
        string onnxModelPath,
        int maxSide = MoveNetCodec.DefaultMaxSide,
        double minPersonScore = MoveNetCodec.DefaultMinPersonScore,
        IReadOnlyList<NormalizedRect>? overlayMasks = null,
        int intraOpThreads = 4)
    {
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX pose detector weights missing: {onnxModelPath}", onnxModelPath);

        using var opts = new SessionOptions
        {
            GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            IntraOpNumThreads = intraOpThreads,
            InterOpNumThreads = 1
        };

        _session = new InferenceSession(onnxModelPath, opts);
        _inputName = _session.InputMetadata.Keys.First();
        _outputName = _session.OutputMetadata.Keys.First();
        _maxSide = maxSide;
        _minPersonScore = minPersonScore;
        _overlayMasks = overlayMasks ?? WasbBallCodec.DefaultOverlayMasks;
        CacheParameters = new { maxSide, minPersonScore, Masks = _overlayMasks, intraOpThreads };
    }

    public Task<IReadOnlyList<PoseDetection>> DetectPoseAsync(
        IReadOnlyList<VideoFrame> frames,
        CancellationToken cancellationToken = default)
    {
        if (frames.Count == 0)
            return Task.FromResult<IReadOnlyList<PoseDetection>>([]);

        var results = new List<PoseDetection>(frames.Count);
        MoveNetGeometry? cachedGeom = null;
        int[]? inputBuffer = null;

        foreach (var frame in frames)
        {
            cancellationToken.ThrowIfCancellationRequested();

            if (cachedGeom is null ||
                cachedGeom.Value.SourceWidth != frame.Width ||
                cachedGeom.Value.SourceHeight != frame.Height)
            {
                cachedGeom = MoveNetCodec.ComputeGeometry(frame.Width, frame.Height, _maxSide);
                inputBuffer = new int[cachedGeom.Value.TensorLength];
            }

            var geom = cachedGeom.Value;
            MoveNetCodec.FillInputTensor(frame.RgbaPixels.Span, geom, inputBuffer!, _overlayMasks);

            var tensor = new DenseTensor<int>(inputBuffer!, [1, geom.TensorHeight, geom.TensorWidth, 3]);
            using var outputs = _session.Run([NamedOnnxValue.CreateFromTensor(_inputName, tensor)]);
            var outTensor = outputs.First(r => r.Name == _outputName).AsTensor<float>();
            var dense = outTensor as DenseTensor<float> ?? outTensor.ToDenseTensor();

            var people = MoveNetCodec.DecodeOutput(dense.Buffer.Span, geom, _minPersonScore, _overlayMasks);
            var maxScore = people.Count > 0 ? people[0].Score : 0.0;
            results.Add(new PoseDetection(frame.Index, frame.TimestampSeconds, maxScore, people));
        }

        return Task.FromResult<IReadOnlyList<PoseDetection>>(results);
    }

    public void Dispose() => _session.Dispose();
}
