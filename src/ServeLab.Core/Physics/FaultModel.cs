namespace ServeLab.Core.Physics;

public readonly record struct FaultProbabilities(double PNet, double PIn, double PLong);

/// <summary>
/// Gaussian launch-angle fault model (HANDOFF.md section 2).
/// </summary>
public static class FaultModel
{
    /// <summary>
    /// Standard normal CDF Phi(x) via Abramowitz and Stegun 7.1.26 (max error 7.5e-8).
    /// </summary>
    public static double NormalCdf(double x)
    {
        var absX = Math.Abs(x);
        var t = 1.0 / (1.0 + 0.2316419 * absX);
        var d = 0.3989422804014327 * Math.Exp(-0.5 * absX * absX);
        var p = d * t * (0.319381530 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
        return x >= 0.0 ? 1.0 - p : p;
    }

    public static FaultProbabilities Compute(ServeWindowResult window, double aimDeg, double sigmaDeg)
    {
        if (sigmaDeg <= 0.0)
            throw new ArgumentOutOfRangeException(nameof(sigmaDeg), "Aim scatter sigma must be positive.");

        var pNet = NormalCdf((window.LowDeg - aimDeg) / sigmaDeg);
        var pLong = window.IsFeasible
            ? 1.0 - NormalCdf((window.HighDeg - aimDeg) / sigmaDeg)
            : 1.0 - pNet;
        var pIn = window.IsFeasible ? Math.Max(0.0, 1.0 - pNet - pLong) : 0.0;
        return new FaultProbabilities(pNet, pIn, pLong);
    }

    public static double BestAimInRate(ServeWindowResult window, double sigmaDeg)
    {
        if (sigmaDeg <= 0.0)
            throw new ArgumentOutOfRangeException(nameof(sigmaDeg), "Aim scatter sigma must be positive.");

        return window.IsFeasible
            ? Math.Max(0.0, 2.0 * NormalCdf(0.5 * window.WidthDeg / sigmaDeg) - 1.0)
            : 0.0;
    }
}
