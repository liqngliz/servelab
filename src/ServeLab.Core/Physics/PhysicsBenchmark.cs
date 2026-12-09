using System.Diagnostics;

namespace ServeLab.Core.Physics;

public sealed record PhysicsBenchmarkResult(
    int SimIterations,
    double SimTotalMs,
    double SimMsPerRun,
    int WindowIterations,
    double WindowTotalMs,
    double WindowMsPerRun,
    double Checksum);

public static class PhysicsBenchmark
{
    public static PhysicsBenchmarkResult Run(int simIterations = 200, int windowIterations = 20)
    {
        const double h = 2.35;
        const double speedMs = 100.0 / 3.6;
        const double rpm = 1800.0;
        const double launchDeg = 3.018;

        var pos0 = new Vec3(0.0, 0.0, h);
        var vel0 = ServePhysics.LaunchVelocity(speedMs, launchDeg);
        var omega0 = ServePhysics.SpinVector(rpm);
        var simOpts = new SimulationOptions(XReceiver: PhysicsConstants.ReceiverX, DoBounce: true);

        // Warmup
        var acc = 0.0;
        for (var i = 0; i < 10; i++)
            acc += ServePhysics.Simulate(pos0, vel0, omega0, simOpts).XLand ?? 0.0;
        for (var i = 0; i < 2; i++)
            acc += ServePhysics.ServeWindow(h, speedMs, rpm).WidthDeg;

        var t0 = Stopwatch.GetTimestamp();
        for (var i = 0; i < simIterations; i++)
        {
            var r = ServePhysics.Simulate(pos0, vel0, omega0, simOpts);
            acc += (r.XLand ?? 0.0) + (r.ZReceiver ?? 0.0);
        }
        var simTotalMs = Stopwatch.GetElapsedTime(t0).TotalMilliseconds;

        var t1 = Stopwatch.GetTimestamp();
        for (var i = 0; i < windowIterations; i++)
        {
            var w = ServePhysics.ServeWindow(h, speedMs, rpm);
            acc += w.WidthDeg;
        }
        var windowTotalMs = Stopwatch.GetElapsedTime(t1).TotalMilliseconds;

        return new PhysicsBenchmarkResult(
            SimIterations: simIterations,
            SimTotalMs: simTotalMs,
            SimMsPerRun: simTotalMs / simIterations,
            WindowIterations: windowIterations,
            WindowTotalMs: windowTotalMs,
            WindowMsPerRun: windowTotalMs / windowIterations,
            Checksum: acc);
    }
}
