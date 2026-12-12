using ServeLab.Core.Physics;

namespace ServeLab.Core.Tests;

public sealed class ServeLabSolverTests
{
    [Fact]
    public void AllFourPresets_ProduceFeasibleWindowsAndValidTrajectories()
    {
        Assert.Equal(["Rec flat", "Rec kick", "Pro flat", "Pro kick"], ServeLabSolver.Presets.Select(p => p.Name));

        foreach (var preset in ServeLabSolver.Presets)
        {
            var state = ServeLabSolver.ApplyPreset(ServeLabState.Default, preset);
            var sol = ServeLabSolver.Solve(state);

            Assert.True(sol.Window.IsFeasible, $"Preset {preset.Name} should have a feasible window.");
            Assert.False(sol.HitsNet, $"Preset {preset.Name} at safest target should clear the net.");
            Assert.NotNull(sol.SafeTarget);
            Assert.True(sol.Odds.PIn > 0.25, $"Preset {preset.Name} expected reasonable in-rate, got {sol.Odds.PIn:P1}");
            Assert.NotEmpty(sol.DisplayPath);
        }
    }

    [Fact]
    public void ServeSpeedsUseOnlyTheFlightBeforeTheFirstBounce()
    {
        var state = ServeLabSolver.ApplyPreset(ServeLabState.Default, ServeLabSolver.Presets[0]);
        var solution = ServeLabSolver.Solve(state);
        var flight = solution.Main;

        Assert.NotNull(solution.TravelSpeedKmh);
        Assert.NotNull(solution.BounceSpeedKmh);
        var travel = solution.TravelSpeedKmh.Value;
        var bounce = solution.BounceSpeedKmh.Value;
        var contact = new Vec3(-state.BehindBaselineM, 0, state.ContactHeightM);
        var firstBounce = new Vec3(flight.XLand!.Value, flight.YLand!.Value, PhysicsConstants.Radius);
        var chordSpeedKmh = 3.6 * (firstBounce - contact).Length() / flight.TLand!.Value;
        Assert.InRange(travel, chordSpeedKmh, chordSpeedKmh + 0.5);
        Assert.Equal(flight.VLandMs!.Value * 3.6, bounce, 6);
        Assert.True(state.SpeedKmh > travel && travel > bounce);
    }

    [Fact]
    public void StandingBackSweep_DoesNotIncreaseMarginForFlatRecServe()
    {
        var flat = ServeLabSolver.ApplyPreset(ServeLabState.Default, ServeLabSolver.Presets[0]);
        var sweep = ServeLabSolver.ComputeStandingBackSweep(flat);

        Assert.Equal(15, sweep.Count);
        var atBaseline = sweep.Single(p => Math.Abs(p.BehindM) < 1e-6);
        var at3mBack = sweep.Single(p => Math.Abs(p.BehindM - 3.0) < 1e-6);

        // HANDOFF.md section 2 finding: standing further back does not increase the margin.
        Assert.True(at3mBack.BestInRate <= atBaseline.BestInRate + 0.01,
            $"Expected standing 3 m back ({at3mBack.BestInRate:P1}) not to beat baseline ({atBaseline.BestInRate:P1}).");
    }
}

public sealed class ServeLabSpinAxisTests
{
    [Fact]
    public void SidespinTilt_CurvesTheServeSideways()
    {
        var state = ServeLab.Core.Physics.ServeLabState.Default with { SpeedKmh = 160, SpinRpm = 3000 };
        var straight = ServeLab.Core.Physics.ServeLabSolver.Solve(state);
        var left = ServeLab.Core.Physics.ServeLabSolver.Solve(state with { SpinTiltDeg = 60 });
        var right = ServeLab.Core.Physics.ServeLabSolver.Solve(state with { SpinTiltDeg = -60 });
        Assert.InRange(Math.Abs(straight.Main.YLand ?? 0), 0, 0.01);
        Assert.True(left.Main.YLand > 0.3, $"left YLand={left.Main.YLand}");
        Assert.True(right.Main.YLand < -0.3, $"right YLand={right.Main.YLand}");
    }
}
