using System.Globalization;
using System.Text.Json;
using ServeLab.Core.Physics;

namespace ServeLab.Core.Tests;

public sealed class ReferenceVectorTests
{
    private static readonly JsonDocument VectorsDoc = LoadVectors();

    [Fact]
    public void Constants_MatchReferenceVectorsJson()
    {
        var c = VectorsDoc.RootElement.GetProperty("constants");
        Assert.Equal(PhysicsConstants.G, c.GetProperty("g").GetDouble());
        Assert.Equal(PhysicsConstants.Rho, c.GetProperty("rho").GetDouble());
        Assert.Equal(PhysicsConstants.Mass, c.GetProperty("mass").GetDouble());
        Assert.Equal(PhysicsConstants.Radius, c.GetProperty("radius").GetDouble());
        Assert.Equal(PhysicsConstants.IFactor, c.GetProperty("I_factor").GetDouble());
        Assert.Equal(PhysicsConstants.XNet, c.GetProperty("x_net").GetDouble());
        Assert.Equal(PhysicsConstants.XServiceLine, c.GetProperty("x_service_line").GetDouble());
        Assert.Equal(PhysicsConstants.XFarBaseline, c.GetProperty("x_far_baseline").GetDouble());
        Assert.Equal(PhysicsConstants.NetHeightCentre, c.GetProperty("net_height_centre").GetDouble());
        Assert.Equal(PhysicsConstants.BounceE, c.GetProperty("bounce_e").GetDouble());
        Assert.Equal(PhysicsConstants.BounceMu, c.GetProperty("bounce_mu").GetDouble());
        Assert.Equal(PhysicsConstants.ReceiverX, c.GetProperty("receiver_x").GetDouble());
    }

    [Fact]
    public void Case0_ProFlat200Kmh_MatchesReferenceVector() => AssertCaseMatches(0, "pro flat 200 km/h from 2.775 m");

    [Fact]
    public void Case1_RecFlat120Kmh_MatchesReferenceVector() => AssertCaseMatches(1, "rec flat 120 km/h from 2.35 m");

    [Fact]
    public void Case2_RecBrushed100Kmh_MatchesReferenceVector() => AssertCaseMatches(2, "rec brushed 100 km/h 1800 rpm");

    [Fact]
    public void Case3_RecSecond85Kmh_MatchesReferenceVector() => AssertCaseMatches(3, "rec 2nd 85 km/h 1200 rpm");

    [Fact]
    public void Case4_Topspin180Kmh_MatchesReferenceVector() => AssertCaseMatches(4, "topspin 180 km/h 2500 rpm from 2.625 m");

    [Fact]
    public void Case5_Flat190KmhFrom2mBack_MatchesReferenceVector() => AssertCaseMatches(5, "flat 190 km/h from 2 m behind baseline");

    [Fact]
    public void Case6_Backspin150Kmh_MatchesReferenceVector() => AssertCaseMatches(6, "backspin 150 km/h -1000 rpm");

    private static void AssertCaseMatches(int index, string expectedName)
    {
        var cases = VectorsDoc.RootElement.GetProperty("cases");
        var item = cases[index];
        Assert.Equal(expectedName, item.GetProperty("name").GetString());

        var h = item.GetProperty("H").GetDouble();
        var kmh = item.GetProperty("kmh").GetDouble();
        var rpm = item.GetProperty("rpm").GetDouble();
        var back = item.GetProperty("back").GetDouble();
        var speedMs = kmh / 3.6;

        var window = ServePhysics.ServeWindow(contactHeightM: h, speedMs: speedMs, rpm: rpm, behindM: back);
        AssertMatchesJsonNumber(item.GetProperty("window_low_deg"), window.LowDeg, $"{expectedName}.window_low_deg");
        AssertMatchesJsonNumber(item.GetProperty("window_high_deg"), window.HighDeg, $"{expectedName}.window_high_deg");
        AssertMatchesJsonNumber(item.GetProperty("test_launch_deg"), window.MidDeg, $"{expectedName}.test_launch_deg");

        // reference_vectors.json was generated at the unrounded midpoint 0.5 * (lo + hi) of serve_window.
        var sim = ServePhysics.Simulate(
            pos0: new Vec3(-back, 0.0, h),
            vel0: ServePhysics.LaunchVelocity(speedMs, window.MidDeg),
            omega0: ServePhysics.SpinVector(rpm),
            options: new SimulationOptions(XReceiver: PhysicsConstants.ReceiverX, DoBounce: true));

        var at = item.GetProperty("at_test_launch");
        AssertMatchesJsonNumber(at.GetProperty("z_net"), sim.ZNet, $"{expectedName}.z_net");
        AssertMatchesJsonNumber(at.GetProperty("x_land"), sim.XLand, $"{expectedName}.x_land");
        AssertMatchesJsonNumber(at.GetProperty("t_land"), sim.TLand, $"{expectedName}.t_land");
        AssertMatchesJsonNumber(at.GetProperty("v_land_ms"), sim.VLandMs, $"{expectedName}.v_land_ms");
        AssertMatchesJsonNumber(at.GetProperty("angle_in_deg"), sim.AngleInDeg, $"{expectedName}.angle_in_deg");
        AssertMatchesJsonNumber(at.GetProperty("angle_out_deg"), sim.AngleOutDeg, $"{expectedName}.angle_out_deg");
        AssertMatchesJsonNumber(at.GetProperty("v_after_ms"), sim.VAfterMs, $"{expectedName}.v_after_ms");
        AssertMatchesJsonNumber(at.GetProperty("bounce_peak_z"), sim.BouncePeakZ, $"{expectedName}.bounce_peak_z");
        AssertMatchesJsonNumber(at.GetProperty("z_receiver"), sim.ZReceiver, $"{expectedName}.z_receiver");
        AssertMatchesJsonNumber(at.GetProperty("t_receiver"), sim.TReceiver, $"{expectedName}.t_receiver");
    }

    private static void AssertMatchesJsonNumber(JsonElement expectedEl, double? actual, string label)
    {
        if (expectedEl.ValueKind == JsonValueKind.Null)
        {
            Assert.True(actual is null, $"{label}: expected null, got {actual}");
            return;
        }

        Assert.True(actual.HasValue, $"{label}: expected {expectedEl.GetRawText()}, got null");
        var raw = expectedEl.GetRawText().Trim();
        var dot = raw.IndexOf('.');
        var decimals = dot >= 0 ? raw.Length - dot - 1 : 0;
        var expected = double.Parse(raw, CultureInfo.InvariantCulture);

        // Allow at most 2 units in the last printed decimal digit (START_HERE.md task 3).
        var tol = 2.0 * Math.Pow(10.0, -decimals) + 1e-12;
        var diff = Math.Abs(actual!.Value - expected);
        Assert.True(
            diff <= tol,
            $"{label}: expected {raw} (±{2.0 * Math.Pow(10.0, -decimals):G}), got {actual.Value.ToString("F6", CultureInfo.InvariantCulture)} (diff {diff:G})");
    }

    private static JsonDocument LoadVectors()
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "ServeLab.sln")))
            dir = dir.Parent;

        if (dir is null)
            throw new DirectoryNotFoundException("Could not locate ServeLab.sln.");

        var path = Path.Combine(dir.FullName, "reference", "reference_vectors.json");
        return JsonDocument.Parse(File.ReadAllText(path));
    }
}
