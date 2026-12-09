namespace ServeLab.Core.Physics;

public readonly record struct ServeSpeedReading(double FittedKmh, double ReferenceKmh);

public static class ServeSpeedCalibration
{
    /// <summary>Returns the median reference-to-fit ratio for paired readings of the same serves.</summary>
    public static double? GetMultiplier(IEnumerable<ServeSpeedReading> readings)
    {
        var ratios = readings
            .Where(reading => IsPositive(reading.FittedKmh) && IsPositive(reading.ReferenceKmh))
            .Select(reading => reading.ReferenceKmh / reading.FittedKmh)
            .Where(IsPositive)
            .Order()
            .ToArray();

        if (ratios.Length == 0)
            return null;

        var middle = ratios.Length / 2;
        return ratios.Length % 2 == 1
            ? ratios[middle]
            : ratios[middle - 1] + (ratios[middle] - ratios[middle - 1]) / 2;
    }

    private static bool IsPositive(double value) => double.IsFinite(value) && value > 0;
}
