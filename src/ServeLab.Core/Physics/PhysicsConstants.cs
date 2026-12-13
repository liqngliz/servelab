namespace ServeLab.Core.Physics;

/// <summary>
/// Physical and ITF court constants verbatim from reference/reference_vectors.json and reference/serve_sim.py.
/// </summary>
public static class PhysicsConstants
{
    public const double G = 9.81;
    public const double Rho = 1.21;
    public const double Mass = 0.0577;
    public const double Radius = 0.0335;
    public const double IFactor = 0.55;

    public const double XNet = 11.885;
    public const double XServiceLine = 18.285;
    public const double XFarBaseline = 23.77;
    public const double NetHeightCentre = 0.914;

    /// <summary>
    /// Contact height range for serves (m). Owner decision 14 Dec 2026: underarm serves count, so the floor is 0.30 m
    /// (was 1.5 m in the fitter and 1.8 m in the Serve Lab). Upper end unchanged.
    /// </summary>
    public const double MinContactHeightM = 0.30;
    public const double MaxLabContactHeightM = 3.30;
    public const double NetHeightPost = 1.07;

    public const double BounceE = 0.75;
    public const double BounceMu = 0.6;
    public const double ReceiverX = 25.77;

    public const double Area = Math.PI * Radius * Radius;
    public const double KAero = 0.5 * Rho * Area / Mass;
    public const double RpmToRadPerSec = 2.0 * Math.PI / 60.0;
    public const double DegToRad = Math.PI / 180.0;
    public const double RadToDeg = 180.0 / Math.PI;
}

public sealed record CourtSurface(string Key, string Name, double RestitutionE, double FrictionMu)
{
    public static readonly CourtSurface Hard = new("hard", "Hard", PhysicsConstants.BounceE, PhysicsConstants.BounceMu);
    public static readonly CourtSurface Clay = new("clay", "Clay", 0.78, 0.80);
    public static readonly CourtSurface Grass = new("grass", "Grass", 0.70, 0.45);

    public static readonly IReadOnlyList<CourtSurface> All = [Hard, Clay, Grass];

    public static CourtSurface FromKey(string? key) => key?.ToLowerInvariant() switch
    {
        "clay" => Clay,
        "grass" => Grass,
        _ => Hard
    };
}
