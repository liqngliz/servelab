using ServeLab.Core.Physics;

namespace ServeLab.Core.Calibration;

public readonly record struct CourtLineSegment(
    string Name,
    double X0,
    double Y0,
    double X1,
    double Y1,
    bool IsTransverse);

public readonly record struct CourtKeypoint3D(string Name, double X, double Y, double Z);

/// <summary>
/// Standard ITF tennis court geometry in ServePhysics world coordinates:
/// +X down court from near baseline (0) to far baseline (23.77 m),
/// +Y server's left (screen-left in back view), +Z up.
/// </summary>
public static class CourtGeometry
{
    public const double XNearBaseline = 0.0;
    public const double XNearServiceLine = PhysicsConstants.XNet - 6.40; // 5.485 m
    public const double XNet = PhysicsConstants.XNet;                     // 11.885 m
    public const double XFarServiceLine = PhysicsConstants.XServiceLine;  // 18.285 m
    public const double XFarBaseline = PhysicsConstants.XFarBaseline;     // 23.77 m

    public const double SinglesWidth = 8.23;
    public const double DoublesWidth = 10.97;
    public const double HalfSinglesWidth = SinglesWidth * 0.5;            // 4.115 m
    public const double HalfDoublesWidth = DoublesWidth * 0.5;            // 5.485 m
    public const double NetPostOffsetY = HalfDoublesWidth + 0.914;        // 6.399 m

    public const double NetHeightCentre = PhysicsConstants.NetHeightCentre; // 0.914 m
    public const double NetHeightPost = PhysicsConstants.NetHeightPost;     // 1.07 m

    /// <summary>
    /// Ground-plane (Z = 0) painted white court line segments within their true ITF extents.
    /// </summary>
    public static readonly IReadOnlyList<CourtLineSegment> GroundLines =
    [
        // Transverse lines (constant X)
        new("NearBaseline",    XNearBaseline,    -HalfDoublesWidth, XNearBaseline,    HalfDoublesWidth, true),
        new("NearServiceLine", XNearServiceLine, -HalfSinglesWidth, XNearServiceLine, HalfSinglesWidth, true),
        new("FarServiceLine",  XFarServiceLine,  -HalfSinglesWidth, XFarServiceLine,  HalfSinglesWidth, true),
        new("FarBaseline",     XFarBaseline,     -HalfDoublesWidth, XFarBaseline,     HalfDoublesWidth, true),

        // Longitudinal lines (constant Y)
        new("DoublesLeft",     XNearBaseline,     HalfDoublesWidth, XFarBaseline,     HalfDoublesWidth, false),
        new("SinglesLeft",     XNearBaseline,     HalfSinglesWidth, XFarBaseline,     HalfSinglesWidth, false),
        new("CenterService",   XNearServiceLine,  0.0,              XFarServiceLine,  0.0,              false),
        new("SinglesRight",    XNearBaseline,    -HalfSinglesWidth, XFarBaseline,    -HalfSinglesWidth, false),
        new("DoublesRight",    XNearBaseline,    -HalfDoublesWidth, XFarBaseline,    -HalfDoublesWidth, false),
    ];

    /// <summary>
    /// Canonical 14 ground-plane court line intersections (Z = 0).
    /// </summary>
    public static readonly IReadOnlyList<CourtKeypoint3D> GroundKeypoints =
    [
        new("NearDoublesLeft",   XNearBaseline,     HalfDoublesWidth, 0.0),
        new("NearSinglesLeft",   XNearBaseline,     HalfSinglesWidth, 0.0),
        new("NearSinglesRight",  XNearBaseline,    -HalfSinglesWidth, 0.0),
        new("NearDoublesRight",  XNearBaseline,    -HalfDoublesWidth, 0.0),

        new("NearServiceLeft",   XNearServiceLine,  HalfSinglesWidth, 0.0),
        new("NearServiceT",      XNearServiceLine,  0.0,              0.0),
        new("NearServiceRight",  XNearServiceLine, -HalfSinglesWidth, 0.0),

        new("FarServiceLeft",    XFarServiceLine,   HalfSinglesWidth, 0.0),
        new("FarServiceT",       XFarServiceLine,   0.0,              0.0),
        new("FarServiceRight",   XFarServiceLine,  -HalfSinglesWidth, 0.0),

        new("FarDoublesLeft",    XFarBaseline,      HalfDoublesWidth, 0.0),
        new("FarSinglesLeft",    XFarBaseline,      HalfSinglesWidth, 0.0),
        new("FarSinglesRight",   XFarBaseline,     -HalfSinglesWidth, 0.0),
        new("FarDoublesRight",   XFarBaseline,     -HalfDoublesWidth, 0.0),
    ];

    /// <summary>
    /// Net tape height Z(Y) interpolating between centre strap (0.914 m) and net posts (1.07 m at +-6.399 m).
    /// </summary>
    public static double NetHeightAtY(double yMeters)
    {
        var frac = Math.Clamp(Math.Abs(yMeters) / NetPostOffsetY, 0.0, 1.0);
        return NetHeightCentre + (NetHeightPost - NetHeightCentre) * frac;
    }
}
