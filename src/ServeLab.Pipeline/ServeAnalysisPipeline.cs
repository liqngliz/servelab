using ServeLab.Core.Analysis;
using ServeLab.Core.Audio;
using ServeLab.Core.Calibration;
using ServeLab.Core.Detection;
using ServeLab.Core.Physics;
using ServeLab.Core.Tracking;

namespace ServeLab.Pipeline;

/// <summary>
/// Full end-to-end IServeAnalysisPipeline connecting Steps 3-12 (HANDOFF.md section 3):
/// serve detection (ServeDetector), court calibration + ball tracking + pose + audio timing (ServeWindowTracker),
/// session-level A/V sync & rolling-shutter readout calibration, 3D RK4 LM physics fitting (ServePhysicsFitter),
/// session statistics + recommendation (SessionAnalyzer), and upload quality score (QualityScorer).
/// </summary>
public sealed class ServeAnalysisPipeline(
    IServeDetector serveDetector,
    ICourtSequenceDetector courtDetector,
    IBallDetector ballDetector,
    IPoseDetector poseDetector,
    CourtSurface? surface = null,
    bool includeOtherServerEnds = false,
    IProgress<AnalysisProgress>? progress = null) : IServeAnalysisPipeline
{
    // Effective rigid-sphere post-bounce surface for real outdoor acrylic hard courts (omits ball horizontal e_x).
    // ponytail: single default surface; expose court-surface selector in UI if clay/grass uploads are added.
    private static readonly CourtSurface DefaultVideoCourtSurface = new("hard-acrylic", "Hard", 0.70, 0.45);

    private readonly ServeWindowTracker _windowTracker = new(courtDetector, ballDetector, poseDetector);
    private readonly CourtSurface _surface = surface ?? DefaultVideoCourtSurface;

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
        progress?.Report(new AnalysisProgress("Reading audio", 0.0));
        var track = audio is not null ? await audio.ReadAudioAsync(cancellationToken) : null;
        progress?.Report(new AnalysisProgress("Tracking the ball", 0.05));
        var window = await _windowTracker.TrackServeWindowAsync(video, track, knownServe: null, cancellationToken: cancellationToken);
        if (!CanAnalyze(window.Serve))
        {
            return new ServeMeasurement(
                Serve: window.Serve,
                SpeedKmh: null,
                LaunchAngleDeg: null,
                SpinRpm: null,
                ContactHeightM: null,
                BounceFromNetM: null,
                BounceFromCentreM: null,
                Result: ServeResult.Unknown,
                TrackingCoverage: window.FinalTrajectory.FlightCoverage,
                CalibrationResidualPx: null,
                CallDetail: "Serve from the baseline closest to the camera.");
        }

        progress?.Report(new AnalysisProgress("Fitting the serve", 0.95));
        var measurement = FitTrackedWindow(window, sessionReadoutSeconds: null, _surface).Measurement;
        progress?.Report(new AnalysisProgress("Done", 1.0));
        return measurement;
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
        var eligibleServes = detectedServes.Where(CanAnalyze).ToArray();
        var excludedCount = detectedServes.Count - eligibleServes.Length;

        IReadOnlyList<AudioOnset> contactOnsets = [];
        IReadOnlyList<AudioOnset> bounceOnsets = [];
        if (eligibleServes.Length > 0 && track is { Samples.Length: > 0 })
        {
            contactOnsets = ServeTimingEstimator.DetectContactOnsets(track.Samples, track.SampleRateHz, track.Channels);
            bounceOnsets = ServeTimingEstimator.DetectBounceOnsets(track.Samples, track.SampleRateHz, track.Channels);
        }

        // Track eligible serve windows only (steps 4-7).
        var rawWindows = new List<TrackedServeWindow>(eligibleServes.Length);
        const double trackingStart = ServeDetector.Pass1Share + ServeDetector.Pass2Share;
        const double trackingShare = 0.95 - trackingStart;
        for (var i = 0; i < eligibleServes.Length; i++)
        {
            var serve = eligibleServes[i];
            cancellationToken.ThrowIfCancellationRequested();
            progress?.Report(new AnalysisProgress($"Measuring serve {i + 1} of {eligibleServes.Length}", trackingStart + trackingShare * i / eligibleServes.Length));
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

        progress?.Report(new AnalysisProgress("Fitting serves", 0.95));
        var result = FinalizeSession(meta, eligibleServes, rawWindows, _surface) with
        {
            SkippedNonNearServeCount = excludedCount
        };
        progress?.Report(new AnalysisProgress("Done", 1.0));
        return result;
    }

    private bool CanAnalyze(DetectedServe serve) => includeOtherServerEnds || serve.ServerEnd == CourtEnd.Near;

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
        var surf = surface ?? DefaultVideoCourtSurface;
        var repairedWindows = RepairSessionPoseHeights(RepairSessionCameras(rawWindows));
        var (avOffset, windows) = ServeWindowTracker.ApplySessionTimingOffset(repairedWindows);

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

        var disputed = FindDisputedCameras(windows.Select(w => (w.RepresentativeCamera, w.CourtCalibration.MedianReprojectionResidualPx)).ToList(), metadata.DisplayWidth);
        var measurements = finalFits
            .Select((x, i) => disputed.Contains(i) ? x.Measurement with { CameraDisputed = true } : x.Measurement)
            .ToList();

        // Build SessionStats (step 11).
        var samples = new List<AnalyzedServeSample>(finalFits.Count);
        for (var i = 0; i < finalFits.Count; i++)
        {
            var (fit, meas) = finalFits[i];
            if (!fit.IsValid || fit.SpeedAtLimit || meas.NotMeasuredReason is not null || disputed.Contains(i)) continue;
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
                ClearedNet: !fit.IsNetFault && fit.BounceFromNetM is > 0.05,
                SpinMeasured: fit.SpinMeasured));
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
            Width: metadata.DisplayWidth,
            Height: metadata.DisplayHeight,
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
                AudioBounceAccepted: tw.Timing.AudioBounceAccepted,
                Overlay: ServeOverlayBuilder.Build(tw, fit: null));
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
            Surface: surface ?? DefaultVideoCourtSurface,
            ObservedBounceBeyondNet: HasTrackedBounceBeyondNet(tw));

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
                AudioBounceAccepted: tw.Timing.AudioBounceAccepted,
                Overlay: ServeOverlayBuilder.Build(tw, fit: null));
            return (fit, failed);
        }

        // A launch speed on a solver bound means the fit did not find the serve's flight: no speed, call, landing or
        // spin from it. The detected serve, its contact time and the pose contact height stay. Portrait video gets the
        // same treatment when its gate fails (PortraitNotMeasuredReason).
        var portraitReason = PortraitNotMeasuredReason(tw, fit);
        if (fit.SpeedAtLimit || portraitReason is not null)
        {
            var limited = new ServeMeasurement(
                Serve: tw.Serve,
                SpeedKmh: null,
                LaunchAngleDeg: null,
                SpinRpm: null,
                ContactHeightM: tw.PosePrior.IsReliable ? tw.PosePrior.ContactHeightM : null,
                BounceFromNetM: null,
                BounceFromCentreM: null,
                Result: ServeResult.Unknown,
                TrackingCoverage: tw.FinalTrajectory.FlightCoverage,
                CalibrationResidualPx: calRes,
                CallDetail: "unknown",
                ReprojectionRmsPx: fit.ReprojectionRmsPx,
                AudioContactAccepted: tw.Timing.AudioContactAccepted,
                AudioBounceAccepted: tw.Timing.AudioBounceAccepted,
                Overlay: ServeOverlayBuilder.Build(tw, fit: null),
                NotMeasuredReason: portraitReason ?? (fit.SpeedKmh <= ServePhysicsFitter.MinLaunchSpeedKmh + 1.0
                    ? "fit stopped at the lowest speed it allows"
                    : "fit stopped at the highest speed it allows"));
            return (fit, limited);
        }

        var spinMeasured = fit.SpinMeasured;
        var measurement = new ServeMeasurement(
            Serve: tw.Serve with { ContactSeconds = fit.ContactTimeSeconds },
            SpeedKmh: fit.SpeedKmh,
            LaunchAngleDeg: fit.LaunchAngleDeg,
            SpinRpm: spinMeasured ? fit.TotalSpinRpm : null,
            ContactHeightM: fit.ContactHeightM,
            BounceFromNetM: fit.BounceFromNetM,
            BounceFromCentreM: fit.BounceFromCentreM,
            Result: fit.IsIn ? ServeResult.In : ServeResult.Fault,
            TrackingCoverage: tw.FinalTrajectory.FlightCoverage,
            CalibrationResidualPx: calRes,
            SpeedErrorBarKmh: fit.SpeedSigmaKmh,
            LaunchAngleErrorBarDeg: fit.LaunchAngleSigmaDeg,
            SpinErrorBarRpm: spinMeasured ? fit.SpinSigmaRpm : null,
            TopspinRpm: spinMeasured ? fit.TopspinRpm : null,
            SidespinRpm: spinMeasured ? fit.SidespinRpm : null,
            ContactHeightErrorBarM: fit.ContactHeightSigmaM,
            IsNetFault: fit.IsNetFault,
            CallDetail: fit.CallDetail,
            ReprojectionRmsPx: fit.ReprojectionRmsPx,
            AudioContactAccepted: tw.Timing.AudioContactAccepted,
            AudioBounceAccepted: tw.Timing.AudioBounceAccepted,
            FittedPathWorld: fit.FittedPathWorld,
            FlightAverageSpeedKmh: fit.FlightAverageSpeedKmh,
            FlightEndSpeedKmh: fit.FlightEndSpeedKmh,
            BounceSigmaNetM: fit.BounceSigmaNetM,
            BounceSigmaCentreM: fit.BounceSigmaCentreM,
            IsCloseCall: fit.IsCloseCall,
            Overlay: ServeOverlayBuilder.Build(tw, fit),
            ContactHeightUnreliable: ContactHeightNote(tw, fit) is not null,
            ContactHeightNote: ContactHeightNote(tw, fit),
            SpinNotMeasuredReason: spinMeasured ? null
                : fit.SpinAtLimit ? "fit stopped at a spin limit"
                : "the flight does not pin the spin down");

        return (fit, measurement);
    }

    /// <summary>
    /// Smallest share of the contact-to-bounce flight a portrait serve must track (owner decision 14 Dec 2026). At this
    /// cut, with every bounce cue removed, the 72 landscape validation serves scored speed ±15% 34/70, in/fault 44/71
    /// and median landing 1.91 m (FlightTruncationValidationTests).
    /// </summary>
    public const double MinPortraitFlightFraction = 0.5;

    /// <summary>
    /// Lowest plausible portrait focal length as a share of the long image side. Phone main lenses sit near 0.8; the
    /// portrait crops that mismeasured (190.2 and 59.3 km/h against 164.9 and 155.0) calibrated to 0.30 and 0.41.
    /// The same 0.58 ratio already marks a landscape court anchor as suspicious (CourtDetector).
    /// </summary>
    public const double MinPortraitFocalToLongSide = 0.58;

    /// <summary>
    /// Share of the contact-to-bounce (or net) time covered by tracked flight points; 1 when a bounce was tracked.
    /// </summary>
    public static double TrackedFlightFraction(ServeFitResult fit, TrackedServeTrajectory track)
    {
        if (track.PostBouncePoints.Count > 0 || track.BouncePixel is not null)
            return 1.0;
        if (track.FlightPoints.Count == 0)
            return 0.0;
        var end = fit.BounceTimeSeconds ?? (fit.FittedPathTimes is { Count: > 0 } t ? t[^1] : (double?)null);
        if (end is not { } e || e <= fit.ContactTimeSeconds)
            return 0.0;
        return Math.Clamp((track.FlightPoints[^1].TimestampSeconds - fit.ContactTimeSeconds) / (e - fit.ContactTimeSeconds), 0.0, 1.0);
    }

    /// <summary>Why a portrait serve is withheld, or null when it passes (always null for landscape).</summary>
    public static string? PortraitNotMeasuredReason(TrackedServeWindow tw, ServeFitResult fit)
    {
        if (!tw.Metadata.IsPortrait)
            return null;
        if (tw.RepresentativeCamera is { } cam
            && cam.FocalLengthPx < MinPortraitFocalToLongSide * HomographySolver.FocalScalePx(cam.ImageWidth, cam.ImageHeight))
            return "portrait video: the court calibration does not fit this view";
        if (TrackedFlightFraction(fit, tw.FinalTrajectory) < MinPortraitFlightFraction)
            return "portrait video: less than half the flight was tracked";
        return null;
    }

    /// <summary>
    /// Why the fitted contact height cannot be trusted, or null. Racket impact is pinned by the impact sound or by a toss
    /// point and a flight point either side of it; without both, the height rests on extrapolating the flight back.
    /// </summary>
    public static string? ContactHeightNote(TrackedServeWindow tw, ServeFitResult fit)
    {
        var tr = tw.FinalTrajectory;
        var bracketed = tr.LastTossSeconds is { } toss && tr.FirstFlightSeconds is { } first && first - toss is > 0.0 and <= 0.12;
        if (fit.ContactTimeAtLimit)
            return "impact time not pinned down";
        // Unbracketed: the fit and the flight-start prior should agree; apart by more than 25 ms caught 5 of the 6 impacts
        // over 40 ms off on the near-end clips (11 of 72 flagged).
        if (!tw.Timing.AudioContactAccepted && !bracketed && tr.FirstFlightSeconds is { } f &&
            Math.Abs(fit.ContactTimeSeconds - (f - ServePhysicsFitter.UnbracketedContactLeadSeconds)) > MaxContactPriorDisagreementSeconds)
            return "the ball was not tracked near impact";
        if (tw.PosePrior.IsReliable && Math.Abs(fit.ContactHeightM - tw.PosePrior.ContactHeightM) > MaxContactPoseDisagreementM)
            return "ball and arm disagree on the impact height";
        return null;
    }

    /// <summary>Largest gap between an unbracketed fitted impact and the flight-start impact prior.</summary>
    public const double MaxContactPriorDisagreementSeconds = 0.025;

    /// <summary>Largest gap between the fitted impact height and the arm-reach estimate from the pose.</summary>
    public const double MaxContactPoseDisagreementM = 0.50;

    private static bool HasTrackedBounceBeyondNet(TrackedServeWindow window)
    {
        var track = window.FinalTrajectory;
        var gap = track.FirstPostBounceSeconds - track.LastPreBounceSeconds;
        var maxGap = track.PostBouncePoints.Count >= 4 ? 0.30 : 0.14;
        if (track.NetFaultLikely
            || track.BounceFromNetMeters is not (>= 2.0 and <= 15.0)
            || track.PostBouncePoints.Count < 2
            || gap is not (> 0) || gap.Value > maxGap)
            return false;

        // Require clear upward court rebound on early post-bounce frames (rejects net-cord drops).
        var p0 = track.PostBouncePoints[0];
        var pLast = track.PostBouncePoints[Math.Min(3, track.PostBouncePoints.Count - 1)];
        var dt = pLast.TimestampSeconds - p0.TimestampSeconds;
        if (dt <= 0.008 || (pLast.Y - p0.Y) / dt > -window.Metadata.DisplayHeight * 0.04)
            return false;

        return track.VisualBounceSeconds is { } bSec && bSec - track.VisualContactSeconds >= 0.24;
    }

    /// <summary>
    /// Serves whose court camera disagrees with another serve of the session (focal length >12% or position >1.5 m)
    /// while their court fit is clearly worse (median residual >2 px at 720p and >=1.6x the other's). One phone on a
    /// fence does not change lens or move metres between serves, so the worse fit locked onto the wrong lines.
    /// </summary>
    public static HashSet<int> FindDisputedCameras(IReadOnlyList<(CameraModel? Camera, double ResidualPx)> serves, int imageWidth)
    {
        var scale = imageWidth > 0 ? 1280.0 / imageWidth : 1.0;
        var disputed = new HashSet<int>();
        for (var i = 0; i < serves.Count; i++)
        {
            var ci = serves[i].Camera;
            var ri = serves[i].ResidualPx * scale;
            if (ci is null || !double.IsFinite(ri) || ri <= DisputedResidualPx)
                continue;
            for (var j = 0; j < serves.Count; j++)
            {
                var cj = serves[j].Camera;
                var rj = serves[j].ResidualPx * scale;
                if (j == i || cj is null || !double.IsFinite(rj) || ri < rj * DisputedResidualRatio)
                    continue;
                if (Math.Abs(ci.FocalLengthPx - cj.FocalLengthPx) > cj.FocalLengthPx * 0.12 ||
                    (ci.Position - cj.Position).Length() > 1.5)
                {
                    disputed.Add(i);
                    break;
                }
            }
        }
        return disputed;
    }

    public const double DisputedResidualPx = 2.0;
    public const double DisputedResidualRatio = 1.6;

    private static IReadOnlyList<TrackedServeWindow> RepairSessionCameras(IReadOnlyList<TrackedServeWindow> windows)
    {
        var validCams = windows
            .Select(w => (Win: w, Cam: w.RepresentativeCamera))
            .Where(x => x.Cam is not null)
            .ToList();
        if (validCams.Count < 3)
            return windows;

        var medF = Median(validCams.Select(x => x.Cam!.FocalLengthPx));
        var medX = Median(validCams.Select(x => x.Cam!.Position.X));
        var medY = Median(validCams.Select(x => x.Cam!.Position.Y));
        var medZ = Median(validCams.Select(x => x.Cam!.Position.Z));
        var medPos = new Vec3(medX, medY, medZ);

        var inliers = validCams
            .Where(x => Math.Abs(x.Cam!.FocalLengthPx - medF) <= medF * 0.12 &&
                        (x.Cam!.Position - medPos).Length() <= 1.5)
            .ToList();

        // Only repair when >= 60% of valid windows share one steady physical camera lens/position.
        if (inliers.Count < Math.Max(3, (int)Math.Ceiling(validCams.Count * 0.60)))
            return windows;

        var consensusCam = inliers
            .OrderBy(x => Math.Abs(x.Cam!.FocalLengthPx - medF) / medF + (x.Cam!.Position - medPos).Length() * 0.25)
            .First().Cam!;

        static bool IsOutlier(CameraModel? c, CameraModel cons) =>
            c is null ||
            Math.Abs(c.FocalLengthPx - cons.FocalLengthPx) > cons.FocalLengthPx * 0.15 ||
            (c.Position - cons.Position).Length() > 1.5;

        var result = new List<TrackedServeWindow>(windows.Count);
        for (var wi = 0; wi < windows.Count; wi++)
        {
            var w = windows[wi];
            var repBad = IsOutlier(w.RepresentativeCamera, consensusCam);
            var anyFrameBad = w.FrameCameras.Any(fc => fc.Camera is not null && IsOutlier(fc.Camera, consensusCam));
            if (!repBad && !anyFrameBad)
            {
                result.Add(w);
                continue;
            }

            var validCamsIndexed = windows
                .Select((w, i) => (Win: w, Cam: w.RepresentativeCamera, Idx: i))
                .Where(x => x.Cam is not null)
                .ToList();
            // On a panned tripod (steady lens & position, different pan/tilt between games), pick the inlier
            // whose far service-line T projection AND session position best match this window's framing.
            var replacementCam = consensusCam;
            if (repBad)
            {
                var farT = new Vec3(w.Serve.ServerEnd == CourtEnd.Far ? CourtGeometry.XNearServiceLine : CourtGeometry.XFarServiceLine, 0.0, 0.0);
                var badCam = w.RepresentativeCamera;
                var badCamSeverelyCorrupt = badCam is null ||
                    Math.Abs(badCam.FocalLengthPx - medF) > medF * 0.20 ||
                    (badCam.Position - medPos).Length() > 1.5;
                var badT = badCam?.TryProject(farT);
                replacementCam = validCamsIndexed
                    .Where(x => inliers.Any(inl => ReferenceEquals(inl.Win, x.Win)))
                    .OrderBy(x =>
                    {
                        var timeTerm = Math.Abs(x.Idx - wi) * (badCamSeverelyCorrupt ? 0.15 : 0.10);
                        var pxTerm = badT is { } bt && x.Cam!.TryProject(farT) is { } candT
                            ? double.Hypot((candT.U - bt.U) * 0.6, (candT.V - bt.V) * 1.5) / (badCamSeverelyCorrupt ? 20.0 : 15.0)
                            : 0.0;
                        return timeTerm + pxTerm + Math.Abs(x.Cam!.FocalLengthPx - medF) / medF * 5.0 + (x.Cam.Position - medPos).Length() * 0.5;
                    })
                    .First().Cam!;
            }

            var newRep = repBad ? replacementCam : w.RepresentativeCamera!;
            var newFrameCams = anyFrameBad
                ? w.FrameCameras.Select(fc => (fc.FrameIndex, fc.TimestampSeconds, IsOutlier(fc.Camera, consensusCam) ? newRep : fc.Camera)).ToList()
                : w.FrameCameras;

            // Reproject visual bounce from BouncePixel with the repaired camera so corrupted frame cameras
            // don't leave a bogus BounceWorldOnGround / NetFaultLikely (e.g. f=575 calling an IN serve net-fault).
            var newTraj = w.FinalTrajectory;
            var isFar = w.Serve.ServerEnd == CourtEnd.Far;
            var postDropsDownward = newTraj.PostBouncePoints.Count >= 3 &&
                newTraj.PostBouncePoints[Math.Min(3, newTraj.PostBouncePoints.Count - 1)].Y >
                newTraj.PostBouncePoints[0].Y + 6.0 * (w.Metadata.DisplayHeight / 720.0);
            if (newTraj.BouncePixel is { } bp && (!newTraj.NetFaultLikely || (repBad && !postDropsDownward)) &&
                newRep.UnprojectToPlaneZ(bp.U, bp.V, PhysicsConstants.Radius) is { } bw &&
                bw.X >= -6.0 && bw.X <= 30.0 && Math.Abs(bw.Y) <= 10.0)
            {
                var bn = isFar ? CourtGeometry.XNet - bw.X : bw.X - CourtGeometry.XNet;
                var netLikely = bn <= 1.115;
                newTraj = newTraj with
                {
                    BounceWorldOnGround = bw,
                    BounceFromNetMeters = bn,
                    BounceFromCentreMeters = -bw.Y,
                    NetFaultLikely = netLikely
                };
            }

            // Recompute 3D pose prior from stored foot & peak-wrist pixels when RepresentativeCamera was repaired.
            var newPose = w.PosePrior;
            if (repBad && newPose.FootPixel is { } footPx &&
                newRep.UnprojectToPlaneZ(footPx.U, footPx.V, 0.0) is { } fw)
            {
                var baseLineX = isFar ? CourtGeometry.XFarBaseline : 0.0;
                var clampedFootX = isFar
                    ? Math.Clamp(fw.X, baseLineX - 0.35, baseLineX + 0.90)
                    : Math.Clamp(fw.X, baseLineX - 0.90, baseLineX + 0.35);
                var contactX = clampedFootX + (isFar ? -1.0 : 1.0) * ServeLab.Core.Tracking.ServerPoseEstimator.DefaultJumpInMeters;
                var contactY = fw.Y;
                var contactH = ServeLab.Core.Tracking.ServerPoseEstimator.DefaultContactHeightM;
                var hSig = 0.25;
                if (newPose.PeakWristPixel is { } wpx &&
                    newRep.UnprojectToPlaneX(wpx.U, wpx.V, contactX) is { } wh &&
                    wh.Z is >= 1.25 and <= 2.95)
                {
                    contactH = Math.Clamp(wh.Z + 0.50, 1.75, 3.40);
                    contactY = wh.Y;
                    hSig = 0.22;
                }
                newPose = newPose with
                {
                    FootWorld = fw,
                    EstimatedContactWorld = new Vec3(contactX, contactY, contactH),
                    ContactHeightM = contactH,
                    ContactHeightSigmaM = hSig
                };
            }

            result.Add(w with
            {
                RepresentativeCamera = newRep,
                FrameCameras = newFrameCams,
                FinalTrajectory = newTraj,
                PosePrior = newPose
            });
        }

        return result;
    }

    private static IReadOnlyList<TrackedServeWindow> RepairSessionPoseHeights(IReadOnlyList<TrackedServeWindow> windows)
    {
        if (windows.Count < 5)
            return windows;

        var medByEnd = new Dictionary<CourtEnd, double>();
        foreach (var grp in windows.GroupBy(w => w.Serve.ServerEnd))
        {
            var heights = grp
                .Where(w => w.PosePrior.IsReliable)
                .Select(w => w.PosePrior.ContactHeightM)
                .ToArray();
            if (heights.Length < 5)
                continue;
            var med = Median(heights);
            var mad = Median(heights.Select(h => Math.Abs(h - med)));
            if (mad <= 0.12)
                medByEnd[grp.Key] = med;
        }

        if (medByEnd.Count == 0)
            return windows;

        var result = new List<TrackedServeWindow>(windows.Count);
        foreach (var w in windows)
        {
            if (medByEnd.TryGetValue(w.Serve.ServerEnd, out var medH) &&
                w.PosePrior.ContactHeightM < medH - 0.50)
            {
                var p = w.PosePrior;
                result.Add(w with
                {
                    PosePrior = p with
                    {
                        EstimatedContactWorld = p.EstimatedContactWorld with { Z = medH },
                        ContactHeightM = medH,
                        ContactHeightSigmaM = Math.Max(p.ContactHeightSigmaM, 0.22)
                    }
                });
            }
            else
            {
                result.Add(w);
            }
        }

        return result;
    }

    private static double Median(IEnumerable<double> values)
    {
        var arr = values.OrderBy(v => v).ToArray();
        return arr.Length % 2 == 1 ? arr[arr.Length / 2] : 0.5 * (arr[arr.Length / 2 - 1] + arr[arr.Length / 2]);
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
