using ServeLab.Core.Analysis;
using ServeLab.Core.Audio;
using ServeLab.Core.Calibration;
using ServeLab.Core.Detection;
using ServeLab.Core.Physics;

namespace ServeLab.Pipeline;

/// <summary>
/// Full end-to-end IServeAnalysisPipeline connecting Steps 3-12 (HANDOFF.md section 3):
/// serve detection (ServeDetector), court calibration + ball tracking + pose + audio timing (ServeWindowTracker),
/// session-level A/V sync & rolling-shutter readout calibration, 3D RK4 LM physics fitting (ServePhysicsFitter),
/// session statistics + recommendation (SessionAnalyzer), and upload quality score (QualityScorer).
/// </summary>
public sealed class ServeAnalysisPipeline(
    IServeDetector serveDetector,
    CourtDetector courtDetector,
    IBallDetector ballDetector,
    IPoseDetector poseDetector,
    CourtSurface? surface = null) : IServeAnalysisPipeline
{
    private readonly ServeWindowTracker _windowTracker = new(courtDetector, ballDetector, poseDetector);
    private readonly CourtSurface _surface = surface ?? CourtSurface.Hard;

    public Task<IReadOnlyList<DetectedServe>> DetectServesAsync(
        IVideoSource video,
        IAudioSource? audio,
        CancellationToken cancellationToken = default) =>
        serveDetector.DetectServesAsync(video, audio, cancellationToken);

    public async Task<ServeMeasurement> AnalyzeServeClipAsync(
        IVideoSource video,
        IAudioSource? audio,
        CancellationToken cancellationToken = default)
    {
        var track = audio is not null ? await audio.ReadAudioAsync(cancellationToken) : null;
        var window = await _windowTracker.TrackServeWindowAsync(video, track, knownServe: null, cancellationToken: cancellationToken);
        return FitTrackedWindow(window, sessionReadoutSeconds: null, _surface).Measurement;
    }

    public async Task<VideoAnalysisResult> AnalyzeVideoAsync(
        IVideoSource video,
        IAudioSource? audio,
        CancellationToken cancellationToken = default)
    {
        var meta = await video.ProbeAsync(cancellationToken);
        var track = audio is not null ? await audio.ReadAudioAsync(cancellationToken) : null;

        // Decode audio once and reuse both in serve detection and per-window timing!
        IAudioSource? cachedAudio = track is not null ? new InMemoryAudioSource(track) : null;
        var detectedServes = await serveDetector.DetectServesAsync(video, cachedAudio, cancellationToken);

        IReadOnlyList<AudioOnset> contactOnsets = [];
        IReadOnlyList<AudioOnset> bounceOnsets = [];
        if (track is { Samples.Length: > 0 })
        {
            contactOnsets = ServeTimingEstimator.DetectContactOnsets(track.Samples, track.SampleRateHz, track.Channels);
            bounceOnsets = ServeTimingEstimator.DetectBounceOnsets(track.Samples, track.SampleRateHz, track.Channels);
        }

        // Track every detected serve window (steps 4-7).
        var rawWindows = new List<TrackedServeWindow>(detectedServes.Count);
        foreach (var serve in detectedServes)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var tw = await _windowTracker.TrackServeWindowAsync(
                video,
                audio: null,
                knownServe: serve,
                sessionAvOffset: null,
                precomputedContactOnsets: contactOnsets,
                precomputedBounceOnsets: bounceOnsets,
                cancellationToken: cancellationToken);
            rawWindows.Add(tw);
        }

        return FinalizeSession(meta, detectedServes, rawWindows, _surface);
    }

    /// <summary>
    /// Runs session-level A/V sync offset, 3D LM physics fitting, session-level rolling-shutter refinement,
    /// session statistics, and quality scoring over a batch of already-tracked serve windows.
    /// Useful for both AnalyzeVideoAsync and parallel clip-group validation sweeps.
    /// </summary>
    public static VideoAnalysisResult FinalizeSession(
        VideoMetadata metadata,
        IReadOnlyList<DetectedServe> detectedServes,
        IReadOnlyList<TrackedServeWindow> rawWindows,
        CourtSurface? surface = null)
    {
        var surf = surface ?? CourtSurface.Hard;
        var (avOffset, windows) = ServeWindowTracker.ApplySessionTimingOffset(rawWindows);

        // Pass 1 physics LM fit across all serves in session.
        var firstPassFits = new List<(ServeFitResult Fit, ServeMeasurement Measurement)>(windows.Count);
        foreach (var tw in windows)
            firstPassFits.Add(FitTrackedWindow(tw, sessionReadoutSeconds: null, surf));

        // Session-level rolling shutter calibration (HANDOFF.md steps 8 & 9):
        // if >= 3 well-constrained serves agree on a readout time, re-fit with that tight session prior.
        var sessionReadout = ServePhysicsFitter.EstimateSessionReadoutSeconds(firstPassFits.Select(x => x.Fit).ToList());
        var finalFits = sessionReadout.HasValue
            ? windows.Select(tw => FitTrackedWindow(tw, sessionReadout, surf)).ToList()
            : firstPassFits;

        var measurements = finalFits.Select(x => x.Measurement).ToList();

        // Build SessionStats (step 11).
        var samples = new List<AnalyzedServeSample>(finalFits.Count);
        for (var i = 0; i < finalFits.Count; i++)
        {
            var (fit, meas) = finalFits[i];
            if (!fit.IsValid) continue;
            samples.Add(new AnalyzedServeSample(
                ServeNumber: ToDetectedNumber(meas.Serve.ServeNumber),
                SpeedKmh: fit.SpeedKmh,
                SpeedSigmaKmh: fit.SpeedSigmaKmh,
                LaunchAngleDeg: fit.LaunchAngleDeg,
                LaunchAngleSigmaDeg: fit.LaunchAngleSigmaDeg,
                TopspinRpm: fit.TopspinRpm,
                SidespinRpm: fit.SidespinRpm,
                SpinSigmaRpm: fit.SpinSigmaRpm,
                ContactHeightM: fit.ContactHeightM,
                BounceFromNetM: fit.BounceFromNetM,
                BounceFromCentreM: fit.BounceFromCentreM,
                IsIn: fit.IsIn,
                IsNetFault: fit.IsNetFault,
                CallDetail: fit.CallDetail,
                ClearedNet: !fit.IsNetFault && fit.BounceFromNetM is > 0.05));
        }

        var sessionStats = SessionAnalyzer.Compute(
            samples,
            sessionAvOffsetSeconds: avOffset.IsReliable ? avOffset.OffsetSeconds : null,
            sessionReadoutSeconds: sessionReadout);

        // Build UploadQualityScore (step 12).
        var repCam = windows.Select(w => w.RepresentativeCamera).FirstOrDefault(c => c is not null);
        var calResList = windows
            .Select(w => w.CourtCalibration.MedianReprojectionResidualPx)
            .Where(double.IsFinite)
            .OrderBy(v => v)
            .ToArray();
        double? medCalRes = calResList.Length > 0 ? calResList[calResList.Length / 2] : null;
        var anyStab = windows.Any(w => w.CourtCalibration.IsStabilizedLikely);
        var meanCov = windows.Count > 0 ? windows.Average(w => w.FinalTrajectory.FlightCoverage) : 0.0;
        var audHitRate = windows.Count > 0 ? (double)windows.Count(w => w.Timing.AudioContactAccepted) / windows.Count : 0.0;
        var audBncRate = windows.Count > 0 ? (double)windows.Count(w => w.Timing.AudioBounceAccepted) / windows.Count : 0.0;

        var quality = QualityScorer.Score(new UploadQualityInput(
            Width: metadata.Width,
            Height: metadata.Height,
            NominalFps: metadata.NominalFps,
            RepresentativeCamera: repCam,
            MedianCalibrationResidualPx: medCalRes,
            IsStabilizedOrHandheld: anyStab,
            MeanTrackingCoverage: meanCov,
            AudioContactAcceptedRate: audHitRate,
            AudioBounceAcceptedRate: audBncRate,
            MedianSpinSigmaRpm: samples.Count > 0 ? sessionStats.AllServes.MedianSpinSigmaRpm : null));

        return new VideoAnalysisResult(metadata, detectedServes, measurements, sessionStats, quality);
    }

    public static (ServeFitResult Fit, ServeMeasurement Measurement) FitTrackedWindow(
        TrackedServeWindow tw,
        double? sessionReadoutSeconds = null,
        CourtSurface? surface = null)
    {
        var calRes = double.IsFinite(tw.CourtCalibration.MedianReprojectionResidualPx)
            ? tw.CourtCalibration.MedianReprojectionResidualPx
            : (double?)null;

        if (tw.RepresentativeCamera is null || tw.FinalTrajectory.FlightPoints.Count < 3)
        {
            var fallback = new ServeMeasurement(
                Serve: tw.Serve,
                SpeedKmh: null,
                LaunchAngleDeg: null,
                SpinRpm: null,
                ContactHeightM: tw.PosePrior.IsReliable ? tw.PosePrior.ContactHeightM : null,
                BounceFromNetM: tw.FinalTrajectory.BounceFromNetMeters,
                BounceFromCentreM: tw.FinalTrajectory.BounceFromCentreMeters,
                Result: ServeResult.Unknown,
                TrackingCoverage: tw.FinalTrajectory.FlightCoverage,
                CalibrationResidualPx: calRes,
                AudioContactAccepted: tw.Timing.AudioContactAccepted,
                AudioBounceAccepted: tw.Timing.AudioBounceAccepted);
            return (ServePhysicsFitter.Fit(new ServeFitInput([], [], CameraModel.FromLookAt(1280, 720, 900, new(-6, 0, 2), new(12, 0, 0)), DetectedCourtEnd.Near, tw.PosePrior, tw.Timing)), fallback);
        }

        var fitInput = new ServeFitInput(
            FlightPoints: tw.FinalTrajectory.FlightPoints,
            PostBouncePoints: tw.FinalTrajectory.PostBouncePoints,
            RepresentativeCamera: tw.RepresentativeCamera,
            ServerEnd: ToDetectedEnd(tw.Serve.ServerEnd),
            PosePrior: tw.PosePrior,
            Timing: tw.Timing,
            FrameCameras: tw.FrameCameras,
            LastTossSeconds: tw.FinalTrajectory.LastTossSeconds,
            BouncePixel: tw.FinalTrajectory.BouncePixel,
            BounceWorldHint: tw.FinalTrajectory.BounceWorldOnGround,
            NetFaultHint: tw.FinalTrajectory.NetFaultLikely,
            IsStabilizedCamera: tw.CourtCalibration.IsStabilizedLikely,
            SessionReadoutSeconds: sessionReadoutSeconds,
            Surface: surface ?? CourtSurface.Hard);

        var fit = ServePhysicsFitter.Fit(fitInput);
        if (!fit.IsValid)
        {
            var failed = new ServeMeasurement(
                Serve: tw.Serve,
                SpeedKmh: null,
                LaunchAngleDeg: null,
                SpinRpm: null,
                ContactHeightM: tw.PosePrior.ContactHeightM,
                BounceFromNetM: tw.FinalTrajectory.BounceFromNetMeters,
                BounceFromCentreM: tw.FinalTrajectory.BounceFromCentreMeters,
                Result: ServeResult.Unknown,
                TrackingCoverage: tw.FinalTrajectory.FlightCoverage,
                CalibrationResidualPx: calRes,
                AudioContactAccepted: tw.Timing.AudioContactAccepted,
                AudioBounceAccepted: tw.Timing.AudioBounceAccepted);
            return (fit, failed);
        }

        var measurement = new ServeMeasurement(
            Serve: tw.Serve with { ContactSeconds = fit.ContactTimeSeconds },
            SpeedKmh: fit.SpeedKmh,
            LaunchAngleDeg: fit.LaunchAngleDeg,
            SpinRpm: fit.TotalSpinRpm,
            ContactHeightM: fit.ContactHeightM,
            BounceFromNetM: fit.BounceFromNetM,
            BounceFromCentreM: fit.BounceFromCentreM,
            Result: fit.IsIn ? ServeResult.In : ServeResult.Fault,
            TrackingCoverage: tw.FinalTrajectory.FlightCoverage,
            CalibrationResidualPx: calRes,
            SpeedErrorBarKmh: fit.SpeedSigmaKmh,
            LaunchAngleErrorBarDeg: fit.LaunchAngleSigmaDeg,
            SpinErrorBarRpm: fit.SpinSigmaRpm,
            TopspinRpm: fit.TopspinRpm,
            SidespinRpm: fit.SidespinRpm,
            ContactHeightErrorBarM: fit.ContactHeightSigmaM,
            IsNetFault: fit.IsNetFault,
            CallDetail: fit.CallDetail,
            ReprojectionRmsPx: fit.ReprojectionRmsPx,
            AudioContactAccepted: tw.Timing.AudioContactAccepted,
            AudioBounceAccepted: tw.Timing.AudioBounceAccepted,
            FittedPathWorld: fit.FittedPathWorld);

        return (fit, measurement);
    }

    private static DetectedCourtEnd ToDetectedEnd(CourtEnd end) => end switch
    {
        CourtEnd.Near => DetectedCourtEnd.Near,
        CourtEnd.Far => DetectedCourtEnd.Far,
        _ => DetectedCourtEnd.Unknown
    };

    private static DetectedServeNumber ToDetectedNumber(ServeNumber num) => num switch
    {
        ServeNumber.First => DetectedServeNumber.First,
        ServeNumber.Second => DetectedServeNumber.Second,
        _ => DetectedServeNumber.Unknown
    };

    private sealed class InMemoryAudioSource(AudioTrack track) : IAudioSource
    {
        public Task<AudioTrack?> ReadAudioAsync(CancellationToken cancellationToken = default) =>
            Task.FromResult<AudioTrack?>(track);

        public ValueTask DisposeAsync() => ValueTask.CompletedTask;
    }
}
