using ServeLab.Core.Physics;

namespace ServeLab.Core.Tests;

public sealed class PhysicsFitBenchmarkTests
{
    [Fact]
    public void FitBenchmark_SyntheticServe_FitsValidSpeedAndReportsTime()
    {
        var result = PhysicsFitBenchmark.Run(iterations: 1);

        Assert.True(result.FitValid);
        Assert.InRange(result.FittedSpeedKmh, 146.5, 153.5);
        Assert.True(result.MsPerFit > 0);
    }
}
