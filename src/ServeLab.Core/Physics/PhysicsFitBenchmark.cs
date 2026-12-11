using System.Diagnostics;
using ServeLab.Core.Audio;
using ServeLab.Core.Calibration;
using ServeLab.Core.Detection;
using ServeLab.Core.Tracking;

namespace ServeLab.Core.Physics;

public sealed record PhysicsFitBenchmarkResult(
    int Iterations,
    double TotalMs,
    double MsPerFit,
    double FittedSpeedKmh,
    bool FitValid);

/// <summary>
/// Times one full serve fit (ServePhysicsFitter.Fit) on a synthetic 150 km/h near-end serve filmed at 30 fps:
/// rolling shutter, 1 px jitter and one 45 px outlier, the same case as the Core fit test.
/// </summary>
public static class PhysicsFitBenchmark
{
    public static PhysicsFitBenchmarkResult Run(int iterations = 3)
    {
        var input = SyntheticNearServe();
        var warm = ServePhysicsFitter.Fit(input);

        var t0 = Stopwatch.GetTimestamp();
        var last = warm;
        for (var i = 0; i < iterations; i++)
            last = ServePhysicsFitter.Fit(input);
        var totalMs = Stopwatch.GetElapsedTime(t0).TotalMilliseconds;

        return new PhysicsFitBenchmarkResult(iterations, totalMs, totalMs / iterations, last.SpeedKmh, last.IsValid);
    }

    public static ServeFitInput SyntheticNearServe()
    {
        var cam = CameraModel.FromLookAt(1280, 720, 980.0, new Vec3(-5.8, -0.5, 2.0), new Vec3(12.0, 0.0, 0.5));
        const double speedKmh = 150.0, elevDeg = -1.8, azimDeg = 6.2, topspinRpm = 1500.0;
        const double t0 = 1.000, readoutSec = 0.014, fps = 30.0, jitterPx = 1.0;
        var pos0 = new Vec3(0.25, -1.10, 2.50);

        var v0 = speedKmh / 3.6;
        var el = elevDeg * PhysicsConstants.DegToRad;
        var az = azimDeg * PhysicsConstants.DegToRad;
        var vel0 = new Vec3(v0 * Math.Cos(el) * Math.Cos(az), v0 * Math.Cos(el) * Math.Sin(az), v0 * Math.Sin(el));
        var omg0 = new Vec3(0.0, topspinRpm * PhysicsConstants.RpmToRadPerSec, 0.0);
        var sim = ServePhysics.Simulate(pos0, vel0, omg0, new SimulationOptions(
            Dt: 1e-3, TMax: 2.0, XReceiver: PhysicsConstants.ReceiverX, DoBounce: true, RecordPath: true));
        var tLand = sim.TLand!.Value;

        var rng = new Random(7);
        var flight = new List<TrackedBallPoint>();
        var post = new List<TrackedBallPoint>();
        var fi = 0;
        for (var tf = t0 + 0.015; tf <= t0 + tLand + 0.30; tf += 1.0 / fps, fi++)
        {
            var tEval = tf - t0;
            PixelPoint? proj = null;
            for (var iter = 0; iter < 3; iter++)
            {
                var idxMs = Math.Clamp((int)Math.Round(tEval * 1000.0), 0, sim.Path!.Count - 1);
                proj = cam.TryProject(sim.Path[idxMs]);
                if (proj is not { } pp) break;
                tEval = tf + readoutSec * (pp.V / cam.ImageHeight - 0.5) - t0;
            }

            if (proj is not { } p) continue;
            var u = p.U + NextGaussian(rng) * jitterPx;
            var v = p.V + NextGaussian(rng) * jitterPx;
            var pt = new TrackedBallPoint(fi, tf, u, v, 0.92, null, u, v);
            if (tEval < tLand) flight.Add(pt);
            else post.Add(pt);
        }

        var mid = flight.Count / 2;
        flight[mid] = flight[mid] with { X = flight[mid].X + 45.0, Y = flight[mid].Y - 30.0 };

        var land = new Vec3(sim.XLand!.Value, sim.YLand!.Value, PhysicsConstants.Radius);
        var posePrior = new ServerContactPrior(new Vec3(0.0, -1.10, 0.0), pos0, pos0.Z, 0.14, 0.40, 0.25, null, null, 0.85, 5, true);
        var timing = new ServeTimingResult(
            ContactSeconds: t0 + 0.002, ContactSigmaSeconds: 0.006, AudioContactAccepted: true, t0, 14.0,
            BounceSeconds: t0 + tLand - 0.002, BounceSigmaSeconds: 0.006, AudioBounceAccepted: true, t0 + tLand, 8.0,
            FlightTimeSeconds: tLand, FlightTimeSigmaSeconds: 0.006, 0.018, 0.065, 0.0, "accepted", "accepted");

        return new ServeFitInput(
            FlightPoints: flight,
            PostBouncePoints: post,
            RepresentativeCamera: cam,
            ServerEnd: DetectedCourtEnd.Near,
            PosePrior: posePrior,
            Timing: timing,
            BouncePixel: cam.TryProject(land),
            BounceWorldHint: land,
            ObservedBounceBeyondNet: true);
    }

    private static double NextGaussian(Random rng)
    {
        var u1 = Math.Max(1e-12, rng.NextDouble());
        var u2 = rng.NextDouble();
        return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
    }
}
