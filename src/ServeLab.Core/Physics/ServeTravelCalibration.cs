namespace ServeLab.Core.Physics;

public static class ServeTravelCalibration
{
    public const int DefaultBounceWeightPercent = 70;

    public static int SuggestBounceWeightPercent(double? framesPerSecond)
    {
        if (framesPerSecond is not { } fps || !IsPositive(fps))
            return DefaultBounceWeightPercent;

        // Use the baseline at 60 fps and add 10 percentage points for each halving of FPS.
        var weight = DefaultBounceWeightPercent - 10 * (Math.Log2(fps) - Math.Log2(60));
        return (int)Math.Clamp(Math.Round(weight), 0, 100);
    }

    public static double? BlendTravelAndBounce(double? travelKmh, double? bounceKmh, int bounceWeightPercent)
    {
        if (travelKmh is not { } travel || bounceKmh is not { } bounce)
            return null;

        var bounceWeight = Math.Clamp(bounceWeightPercent, 0, 100) / 100.0;
        return (1 - bounceWeight) * travel + bounceWeight * bounce;
    }

    private static bool IsPositive(double value) => double.IsFinite(value) && value > 0;
}
