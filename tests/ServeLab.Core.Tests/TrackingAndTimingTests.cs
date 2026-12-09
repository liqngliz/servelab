using ServeLab.Core.Audio;
using ServeLab.Core.Calibration;
using ServeLab.Core.Detection;
using ServeLab.Core.Physics;
using ServeLab.Core.Tracking;

namespace ServeLab.Core.Tests;

public sealed class TrackingAndTimingTests
{
    [Fact]
    public void WasbBallCodec_ExtractCandidates_FindsMultipleBlobsStreakAngleAndCropRoundTrip()
    {
        var hm = new float[WasbBallCodec.PlaneSize];

        // Blob 1: elongated motion-blur streak centered near (200, 140) at angle ~30 deg.
        const double cx1 = 200.0;
        const double cy1 = 140.0;
        var rad = 30.0 * Math.PI / 180.0;
        var ca = Math.Cos(rad);
        var sa = Math.Sin(rad);
        for (var y = 125; y <= 155; y++)
        {
            for (var x = 180; x <= 220; x++)
            {
                var dx = x - cx1;
                var dy = y - cy1;
                var along = dx * ca + dy * sa;
                var perp = -dx * sa + dy * ca;
                var v = Math.Exp(-(along * along) / (2.0 * 5.0 * 5.0) - (perp * perp) / (2.0 * 1.1 * 1.1));
                if (v > 0.05)
                    hm[y * WasbBallCodec.InputWidth + x] = (float)v;
            }
        }

        // Blob 2: smaller circular distractor blob at (360, 180).
        for (var y = 175; y <= 185; y++)
        {
            for (var x = 355; x <= 365; x++)
            {
                var dx = x - 360.0;
                var dy = y - 180.0;
                var v = 0.85 * Math.Exp(-(dx * dx + dy * dy) / (2.0 * 1.6 * 1.6));
                if (v > 0.05)
                    hm[y * WasbBallCodec.InputWidth + x] = (float)v;
            }
        }

        // Test full-frame extraction.
        var cands = WasbBallCodec.ExtractCandidates(hm, 1280, 720, scoreThreshold: 0.45f, overlayMasks: [], maxCandidates: 3);
        Assert.Equal(2, cands.Count);
        Assert.True(cands[0].ScoreSum > cands[1].ScoreSum);
        Assert.InRange(cands[0].X, 200.0 * 2.5 - 1.5, 200.0 * 2.5 + 1.5);
        Assert.InRange(cands[0].Y, 140.0 * 2.5 - 1.5, 140.0 * 2.5 + 1.5);
        Assert.True(cands[0].StreakAngleRad.HasValue, "Expected elongated streak orientation.");
        var streakRad = cands[0].StreakAngleRad!.Value;
        var angDiff = Math.Abs(Math.Sin(streakRad - rad));
        Assert.True(angDiff < 0.08, $"Streak angle mismatch: got {streakRad * 180 / Math.PI:F1} deg vs 30 deg");
        Assert.False(cands[1].StreakAngleRad.HasValue, "Circular blob should not report a streak orientation.");

        // Test 4K crop round-trip mapping: a crop centered on (0.50, 0.50) of size 0.25x0.25 in 3840x2160.
        var crop = new NormalizedRect(0.375, 0.375, 0.25, 0.25);
        var hmCrop = new float[WasbBallCodec.PlaneSize];
        hmCrop[144 * WasbBallCodec.InputWidth + 256] = 0.95f;
        hmCrop[144 * WasbBallCodec.InputWidth + 255] = 0.80f;
        hmCrop[144 * WasbBallCodec.InputWidth + 257] = 0.80f;
        var cropCands = WasbBallCodec.ExtractCandidates(hmCrop, 3840, 2160, scoreThreshold: 0.5f, overlayMasks: [], maxCandidates: 2, cropRegion: crop);
        Assert.Single(cropCands);
        Assert.InRange(cropCands[0].X, 1920.0 - 2.0, 1920.0 + 2.0);
        Assert.InRange(cropCands[0].Y, 1080.0 - 2.0, 1080.0 + 2.0);
    }

    [Fact]
    public void BallTracker_SyntheticNearServeWithClutterGapAndVfr_RecoversContactBounceAndPass2Window()
    {
        var cam = CameraModel.FromLookAt(
            width: 1280,
            height: 720,
            focalLengthPx: 980.0,
            position: new Vec3(-6.2, -0.5, 2.0),
            lookAt: new Vec3(12.0, 0.0, 0.5));

        const double tContact = 1.00;
        var pos0 = new Vec3(0.20, -0.80, 2.50);
        var speedMs = 145.0 / 3.6;
        var elevRad = -2.2 * PhysicsConstants.DegToRad;
        var azimRad = 4.5 * PhysicsConstants.DegToRad;
        var vel0 = new Vec3(
            speedMs * Math.Cos(elevRad) * Math.Cos(azimRad),
            speedMs * Math.Cos(elevRad) * Math.Sin(azimRad),
            speedMs * Math.Sin(elevRad));
        var omega0 = new Vec3(0.0, 1200.0 * PhysicsConstants.RpmToRadPerSec, 0.0);

        var sim = ServePhysics.Simulate(pos0, vel0, omega0, new SimulationOptions(Dt: 1e-3, TMax: 1.8, XReceiver: PhysicsConstants.ReceiverX, DoBounce: true, RecordPath: true));
        Assert.True(sim.TLand.HasValue && sim.XLand.HasValue && sim.YLand.HasValue && sim.Path is not null);
        var trueBounceTime = tContact + sim.TLand!.Value;

        // Build VFR frame timeline from 0.2 s to 2.2 s (~30 fps with slight jitter).
        var rng = new Random(42);
        var frames = new List<(int FrameIndex, double TimestampSeconds)>();
        var rawCandidates = new List<TrackedBallPoint>();
        var t = 0.20;
        var fi = 0;
        while (t <= 2.20)
        {
            frames.Add((fi, t));

            // Add static background clutter ball lying along the court sideline on every frame.
            var clutterPx = cam.TryProject(new Vec3(11.5, 4.8, PhysicsConstants.Radius));
            if (clutterPx is { } cp)
                rawCandidates.Add(new TrackedBallPoint(fi, t, cp.U + (rng.NextDouble() - 0.5) * 1.0, cp.V + (rng.NextDouble() - 0.5) * 1.0, 0.72));

            // Add synthetic rising/falling toss in [0.40 .. 0.985].
            if (t is >= 0.40 and <= 0.985)
            {
                var dtToHit = tContact - t;
                // Simple parabola passing through pos0 at tContact with apex ~3.05 m.
                var zToss = pos0.Z + 1.8 * dtToHit - 0.5 * 9.81 * dtToHit * dtToHit + 0.55 * dtToHit;
                var tossWorld = new Vec3(pos0.X - 0.05 * dtToHit, pos0.Y, Math.Max(1.0, zToss));
                var tp = cam.TryProject(tossWorld);
                if (tp is { } p && p.U is >= 0 and < 1280 && p.V is >= 0 and < 720)
                    rawCandidates.Add(new TrackedBallPoint(fi, t, p.U + (rng.NextDouble() - 0.5) * 1.6, p.V + (rng.NextDouble() - 0.5) * 1.6, 0.88));
            }
            else if (t > tContact)
            {
                // Intentionally drop 1 frame mid-flight around tContact + 0.20 s to test Pass-2 gap window generation!
                var dtSinceHit = t - tContact;
                var dropMid = Math.Abs(dtSinceHit - 0.20) < 0.017;
                var idxMs = (int)Math.Round(dtSinceHit * 1000.0);
                if (!dropMid && idxMs >= 0 && idxMs < sim.Path.Count)
                {
                    var wp = sim.Path[idxMs];
                    var bp = cam.TryProject(wp);
                    if (bp is { } p && p.U is >= 0 and < 1280 && p.V is >= 0 and < 720)
                        rawCandidates.Add(new TrackedBallPoint(fi, t, p.U + (rng.NextDouble() - 0.5) * 1.8, p.V + (rng.NextDouble() - 0.5) * 1.8, 0.92));
                }
            }

            t += 0.033 + (rng.NextDouble() - 0.5) * 0.004; // VFR 28-32 fps
            fi++;
        }

        var tracked = BallTracker.TrackServe(
            rawCandidates,
            frames,
            1280,
            720,
            approxContactSeconds: 1.03,
            serverEnd: DetectedCourtEnd.Near,
            camera: cam);

        Assert.True(tracked.TossPoints.Count >= 4, $"Expected toss track, got {tracked.TossPoints.Count}");
        Assert.True(tracked.FlightPoints.Count >= 10, $"Expected flight points, got {tracked.FlightPoints.Count}");
        Assert.True(tracked.PostBouncePoints.Count >= 3, $"Expected post-bounce points, got {tracked.PostBouncePoints.Count}");
        Assert.InRange(Math.Abs(tracked.VisualContactSeconds - tContact), 0.0, 0.030);
        Assert.True(tracked.VisualBounceSeconds.HasValue, "Expected bounce V-reversal.");
        Assert.InRange(Math.Abs(tracked.VisualBounceSeconds!.Value - trueBounceTime), 0.0, 0.018);

        Assert.True(tracked.BounceWorldOnGround.HasValue, "Expected ground-plane bounce projection.");
        var errM = double.Hypot(
            tracked.BounceWorldOnGround!.Value.X - sim.XLand!.Value,
            tracked.BounceWorldOnGround.Value.Y - sim.YLand!.Value);
        Assert.True(errM <= 0.18, $"Bounce ground unprojection error {errM:F3} m > 0.18 m");
        Assert.True(tracked.BounceFromNetMeters > 0.0);

        // Verify the intentionally dropped mid-flight frame triggers a Pass-2 crop window.
        Assert.NotEmpty(tracked.MissingFlightFrameIndices);
        var crops = BallTracker.BuildPass2CropWindows(tracked, frames, 1280, 720);
        Assert.NotEmpty(crops);
        Assert.All(crops, w => Assert.True(w.EndFrameOffsetExclusive - w.StartFrameOffset >= 3));
    }

    [Fact]
    public void BallTracker_SyntheticFarEndServe_RecoversFlightAndGroundBounce()
    {
        var cam = CameraModel.FromLookAt(
            width: 1280,
            height: 720,
            focalLengthPx: 920.0,
            position: new Vec3(-6.2, 0.2, 2.1),
            lookAt: new Vec3(12.0, 0.0, 0.4));

        const double tContact = 0.80;
        // Far serve starts at X=23.5 m heading toward near service box (-X direction).
        var pos0 = new Vec3(23.50, 0.60, 2.45);
        var speedMs = 132.0 / 3.6;
        var elevRad = -1.8 * PhysicsConstants.DegToRad;
        var azimRad = (180.0 + 4.0) * PhysicsConstants.DegToRad;
        var vel0 = new Vec3(
            speedMs * Math.Cos(elevRad) * Math.Cos(azimRad),
            speedMs * Math.Cos(elevRad) * Math.Sin(azimRad),
            speedMs * Math.Sin(elevRad));
        var omega0 = new Vec3(0.0, -1000.0 * PhysicsConstants.RpmToRadPerSec, 0.0);

        var sim = ServePhysics.Simulate(pos0, vel0, omega0, new SimulationOptions(Dt: 1e-3, TMax: 1.8, XReceiver: PhysicsConstants.ReceiverX, DoBounce: true, RecordPath: true, StopAtReceiver: false));
        Assert.True(sim.TLand.HasValue && sim.XLand.HasValue && sim.YLand.HasValue && sim.Path is not null);

        var frames = new List<(int FrameIndex, double TimestampSeconds)>();
        var rawCandidates = new List<TrackedBallPoint>();
        for (var fi = 0; fi < 60; fi++)
        {
            var t = 0.20 + fi / 30.0;
            frames.Add((fi, t));
            if (t >= tContact + 0.015)
            {
                var idxMs = (int)Math.Round((t - tContact) * 1000.0);
                if (idxMs < sim.Path.Count)
                {
                    var p = cam.TryProject(sim.Path[idxMs]);
                    if (p is { } px && px.U is >= 0 and < 1280 && px.V is >= 0 and < 720)
                        rawCandidates.Add(new TrackedBallPoint(fi, t, px.U, px.V, 0.86));
                }
            }
        }

        var tracked = BallTracker.TrackServe(rawCandidates, frames, 1280, 720, approxContactSeconds: 0.82, serverEnd: DetectedCourtEnd.Far, camera: cam);
        Assert.True(tracked.FlightPoints.Count >= 10);
        Assert.True(tracked.VisualBounceSeconds.HasValue, "Expected bounce reversal on far-end serve.");
        Assert.True(tracked.BounceWorldOnGround.HasValue);

        var errM = double.Hypot(
            tracked.BounceWorldOnGround!.Value.X - sim.XLand!.Value,
            tracked.BounceWorldOnGround.Value.Y - sim.YLand!.Value);
        Assert.True(errM <= 0.22, $"Far serve bounce ground error {errM:F3} m > 0.22 m");
        Assert.True(tracked.BounceFromNetMeters > 0.0, "Far serve BounceFromNetMeters must be positive past net into near half.");
    }

    [Fact]
    public void ServerPoseEstimator_RecoversPlantedFootAndContactHeightPrior()
    {
        var cam = CameraModel.FromLookAt(
            width: 1280,
            height: 720,
            focalLengthPx: 980.0,
            position: new Vec3(-6.2, -0.4, 2.0),
            lookAt: new Vec3(12.0, 0.0, 0.5));

        const double tContact = 1.00;
        var trueFoot = new Vec3(-0.10, -1.05, 0.0);
        var trueContact = new Vec3(trueFoot.X + ServerPoseEstimator.DefaultJumpInMeters, -1.00, 2.52);
        var contactPx = cam.TryProject(trueContact);
        Assert.NotNull(contactPx);

        var poses = new List<FramePose>();
        // 4 planted stance frames before jump + 1 airborne contact frame (ankles lifted 0.35 m).
        double[] times = [0.55, 0.68, 0.80, 0.90, 1.00];
        for (var i = 0; i < times.Length; i++)
        {
            var t = times[i];
            var airborne = i == times.Length - 1;
            var footZ = airborne ? 0.35 : 0.0;
            var footX = airborne ? trueFoot.X + 0.25 : trueFoot.X;
            var wristZ = airborne ? 2.02 : 1.70;

            var p = MakeSyntheticPersonPose(cam, new Vec3(footX, trueFoot.Y, footZ), wristZ, score: 0.78);
            // Also add a distant receiver at the far baseline to verify server filtering!
            var receiver = MakeSyntheticPersonPose(cam, new Vec3(24.5, 1.2, 0.0), 1.2, score: 0.65);
            poses.Add(new FramePose(i, t, 1280, 720, [receiver, p]));
        }

        // Case 1: With ball contact pixel.
        var prior = ServerPoseEstimator.Estimate(poses, tContact, DetectedCourtEnd.Near, cam, contactPx);
        Assert.True(prior.IsReliable);
        Assert.InRange(Math.Abs(prior.FootWorld.X - trueFoot.X), 0.0, 0.12);
        Assert.InRange(Math.Abs(prior.FootWorld.Y - trueFoot.Y), 0.0, 0.12);
        Assert.InRange(Math.Abs(prior.ContactHeightM - trueContact.Z), 0.0, 0.10);

        // Case 2: Wrist+reach fallback when contactPixel is null.
        var wristFallback = ServerPoseEstimator.Estimate(poses, tContact, DetectedCourtEnd.Near, cam, contactPixel: null);
        Assert.True(wristFallback.IsReliable);
        Assert.InRange(Math.Abs(wristFallback.ContactHeightM - (2.02 + 0.50)), 0.0, 0.15);
    }

    [Fact]
    public void ServeTimingEstimator_CorrectsSpeedOfSoundRecoversSessionOffsetAndEnforcesFourGates()
    {
        var cam = CameraModel.FromLookAt(
            width: 1280,
            height: 720,
            focalLengthPx: 980.0,
            position: new Vec3(-6.0, 0.0, 2.0),
            lookAt: new Vec3(12.0, 0.0, 0.5));

        // Check speed of sound: 6 m -> ~17.5 ms, 30 m -> ~87.5 ms.
        var nearTravel = ServeTimingEstimator.ComputeSoundTravelSeconds(cam, new Vec3(0.0, 0.0, 2.0));
        var farTravel = ServeTimingEstimator.ComputeSoundTravelSeconds(cam, new Vec3(24.0, 0.0, 2.0));
        Assert.InRange(nearTravel, 0.016, 0.019);
        Assert.InRange(farTravel, 0.086, 0.089);

        // 1. Multi-serve session A/V offset estimation with +65 ms injected offset + 1 corrupted outlier.
        const double injectedAvOffset = 0.065;
        var samples = new List<SessionTimingSample>
        {
            new(1.000, 1.000 + nearTravel + injectedAvOffset + 0.002, nearTravel, 8.0),
            new(2.000, 2.000 + nearTravel + injectedAvOffset - 0.003, nearTravel, 7.5),
            new(3.000, 3.000 + farTravel + injectedAvOffset + 0.001, farTravel, 6.2),
            new(4.000, 4.000 + nearTravel + injectedAvOffset + 0.000, nearTravel, 9.1),
            new(5.000, 5.000 + nearTravel + injectedAvOffset + 0.180, nearTravel, 5.0), // outlier!
        };
        var sessionOffset = ServeTimingEstimator.EstimateSessionAvOffset(samples);
        Assert.True(sessionOffset.IsReliable);
        Assert.Equal(4, sessionOffset.InlierCount);
        Assert.InRange(Math.Abs(sessionOffset.OffsetSeconds - injectedAvOffset), 0.0, 0.005);

        // 2. Synthesize 44.1 kHz audio with clean racket pop (1800 Hz) at true t=1.000 s
        //    and court bounce thud (600 Hz) at true t=1.620 s, delayed by speed-of-sound + injectedAvOffset!
        const int sr = 44100;
        const double trueHit = 1.000;
        const double trueBounce = 1.620;
        var contactWorld = new Vec3(0.2, 0.0, 2.4);
        var bounceWorld = new Vec3(16.5, -1.0, PhysicsConstants.Radius);
        var tauHit = ServeTimingEstimator.ComputeSoundTravelSeconds(cam, contactWorld);
        var tauBounce = ServeTimingEstimator.ComputeSoundTravelSeconds(cam, bounceWorld);

        var pcm = SynthesizeAudio(sr, durationSec: 2.5,
            (trueHit + tauHit + injectedAvOffset, 1800.0, 0.85, 0.012),
            (trueBounce + tauBounce + injectedAvOffset, 650.0, 0.45, 0.015));

        var contactOnsets = ServeTimingEstimator.DetectContactOnsets(pcm, sr, 1);
        var bounceOnsets = ServeTimingEstimator.DetectBounceOnsets(pcm, sr, 1);

        var traj = new TrackedServeTrajectory(
            TossPoints: [],
            FlightPoints: [],
            PostBouncePoints: [],
            LastTossSeconds: 0.980,
            FirstFlightSeconds: 1.015,
            VisualContactSeconds: 0.998,
            ContactPixel: new PixelPoint(640, 200),
            LastPreBounceSeconds: 1.600,
            FirstPostBounceSeconds: 1.635,
            VisualBounceSeconds: 1.617,
            BouncePixel: new PixelPoint(650, 410),
            BounceWorldOnGround: bounceWorld,
            BounceFromNetMeters: bounceWorld.X - CourtGeometry.XNet,
            BounceFromCentreMeters: -bounceWorld.Y,
            NetFaultLikely: false,
            FlightCoverage: 1.0,
            MissingFlightFrameIndices: []);

        var prior = new ServerContactPrior(
            new Vec3(0, 0, 0), contactWorld, contactWorld.Z, 0.16, 0.45, 0.28, null, null, 0.8, 4, true);

        var timing = ServeTimingEstimator.RefineServeTiming(
            contactOnsets, bounceOnsets, traj, prior, DetectedCourtEnd.Near, cam, sessionOffset);

        Assert.True(timing.AudioContactAccepted, $"Contact rejected: {timing.ContactStatusReason}");
        Assert.True(timing.AudioBounceAccepted, $"Bounce rejected: {timing.BounceStatusReason}");
        Assert.InRange(Math.Abs(timing.ContactSeconds - trueHit), 0.0, 0.008);
        Assert.InRange(Math.Abs(timing.BounceSeconds!.Value - trueBounce), 0.0, 0.008);
        Assert.InRange(Math.Abs(timing.FlightTimeSeconds!.Value - (trueBounce - trueHit)), 0.0, 0.006);

        // 3. Gate rejection check: two competing spikes inside contact bracket -> must reject and fall back to visual!
        var ambiguousOnsets = new List<AudioOnset>
        {
            new(trueHit + tauHit + injectedAvOffset - 0.010, 0.25, 7.0, 4.0),
            new(trueHit + tauHit + injectedAvOffset + 0.012, 0.22, 6.0, 3.5)
        };
        var rejected = ServeTimingEstimator.RefineServeTiming(
            ambiguousOnsets, [], traj, prior, DetectedCourtEnd.Near, cam, sessionOffset);

        Assert.False(rejected.AudioContactAccepted);
        Assert.StartsWith("ambiguous", rejected.ContactStatusReason);
        Assert.Equal(traj.VisualContactSeconds, rejected.ContactSeconds, 6);
        Assert.False(rejected.AudioBounceAccepted);
        Assert.Equal(traj.VisualBounceSeconds, rejected.BounceSeconds);
    }

    private static PersonPose MakeSyntheticPersonPose(CameraModel cam, Vec3 footWorld, double wristZ, double score)
    {
        var kps = new PoseKeypoint[CocoKeypoint.Count];
        var ankleL = cam.Project(new Vec3(footWorld.X, footWorld.Y + 0.15, footWorld.Z + 0.05));
        var ankleR = cam.Project(new Vec3(footWorld.X, footWorld.Y - 0.15, footWorld.Z));
        var hipL = cam.Project(new Vec3(footWorld.X, footWorld.Y + 0.15, footWorld.Z + 0.95));
        var hipR = cam.Project(new Vec3(footWorld.X, footWorld.Y - 0.15, footWorld.Z + 0.95));
        var shL = cam.Project(new Vec3(footWorld.X, footWorld.Y + 0.20, footWorld.Z + 1.45));
        var shR = cam.Project(new Vec3(footWorld.X, footWorld.Y - 0.20, footWorld.Z + 1.45));
        var nose = cam.Project(new Vec3(footWorld.X, footWorld.Y, footWorld.Z + 1.65));
        var wristR = cam.Project(new Vec3(footWorld.X, footWorld.Y - 0.10, wristZ));
        var elbowR = cam.Project(new Vec3(footWorld.X, footWorld.Y - 0.15, 0.5 * (wristZ + footWorld.Z + 1.45)));

        for (var i = 0; i < kps.Length; i++)
            kps[i] = new PoseKeypoint(nose.U, nose.V, 0.10);

        kps[CocoKeypoint.Nose] = new(nose.U, nose.V, score);
        kps[CocoKeypoint.LeftShoulder] = new(shL.U, shL.V, score);
        kps[CocoKeypoint.RightShoulder] = new(shR.U, shR.V, score);
        kps[CocoKeypoint.RightElbow] = new(elbowR.U, elbowR.V, score);
        kps[CocoKeypoint.RightWrist] = new(wristR.U, wristR.V, score);
        kps[CocoKeypoint.LeftHip] = new(hipL.U, hipL.V, score);
        kps[CocoKeypoint.RightHip] = new(hipR.U, hipR.V, score);
        kps[CocoKeypoint.LeftAnkle] = new(ankleL.U, ankleL.V, score);
        kps[CocoKeypoint.RightAnkle] = new(ankleR.U, ankleR.V, score);

        var minX = kps.Min(k => k.X) - 10;
        var maxX = kps.Max(k => k.X) + 10;
        var minY = kps.Min(k => k.Y) - 10;
        var maxY = kps.Max(k => k.Y) + 5;
        return new PersonPose(score, minX, minY, maxX - minX, maxY - minY, kps);
    }

    private static float[] SynthesizeAudio(int sampleRate, double durationSec, params (double TimeSec, double FreqHz, double Amp, double DecaySec)[] bursts)
    {
        var n = (int)(sampleRate * durationSec);
        var buf = new float[n];
        var rng = new Random(123);
        for (var i = 0; i < n; i++)
            buf[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * 0.008); // steady quiet court ambient noise

        foreach (var (t0, freq, amp, decay) in bursts)
        {
            var start = Math.Max(0, (int)(t0 * sampleRate));
            var len = Math.Min(n - start, (int)(decay * 6.0 * sampleRate));
            for (var k = 0; k < len; k++)
            {
                var dt = (double)k / sampleRate;
                var env = Math.Exp(-dt / decay) * (1.0 - Math.Exp(-dt / 0.001));
                buf[start + k] += (float)(amp * env * Math.Sin(2.0 * Math.PI * freq * dt));
            }
        }
        return buf;
    }
}
