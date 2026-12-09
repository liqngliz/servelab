using ServeLab.Core.Physics;

namespace ServeLab.Core.Calibration;

public readonly record struct PixelPoint(double U, double V);

/// <summary>
/// Full 3D pinhole camera model with optional radial distortion k1, matching reference/camera_views.py.
/// World frame: +X down court, +Y server's left, +Z up.
/// Camera basis rows: Right (+u), Down (+v), Forward (+depth).
/// </summary>
public sealed record CameraModel(
    int ImageWidth,
    int ImageHeight,
    double FocalLengthPx,
    double PrincipalX,
    double PrincipalY,
    Vec3 Position,
    Vec3 Right,
    Vec3 Down,
    Vec3 Forward,
    double RadialK1 = 0.0)
{
    public static CameraModel FromLookAt(
        int width,
        int height,
        double focalLengthPx,
        Vec3 position,
        Vec3 lookAt,
        double rollRad = 0.0,
        double radialK1 = 0.0)
    {
        var fwd = (lookAt - position).Normalized();
        var worldUp = new Vec3(0, 0, 1);
        var right0 = Vec3.Cross(fwd, worldUp).Normalized();
        var down0 = Vec3.Cross(fwd, right0).Normalized();

        var c = Math.Cos(rollRad);
        var s = Math.Sin(rollRad);
        var right = right0 * c + down0 * s;
        var down = down0 * c - right0 * s;

        return new CameraModel(
            ImageWidth: width,
            ImageHeight: height,
            FocalLengthPx: focalLengthPx,
            PrincipalX: width * 0.5,
            PrincipalY: height * 0.5,
            Position: position,
            Right: right,
            Down: down,
            Forward: fwd,
            RadialK1: radialK1);
    }

    public static CameraModel FromYawPitchRoll(
        int width,
        int height,
        double focalLengthPx,
        Vec3 position,
        double yawRad,
        double pitchRad,
        double rollRad,
        double radialK1 = 0.0)
    {
        // yaw = 0 looks along +X; positive yaw turns left toward +Y; positive pitch looks upward (+Z).
        var cp = Math.Cos(pitchRad);
        var sp = Math.Sin(pitchRad);
        var cy = Math.Cos(yawRad);
        var sy = Math.Sin(yawRad);

        var fwd = new Vec3(cp * cy, cp * sy, sp).Normalized();
        var right0 = new Vec3(sy, -cy, 0.0).Normalized(); // Cross(fwd_horiz, +Z)
        var down0 = Vec3.Cross(fwd, right0).Normalized();

        var cr = Math.Cos(rollRad);
        var sr = Math.Sin(rollRad);
        var right = right0 * cr + down0 * sr;
        var down = down0 * cr - right0 * sr;

        return new CameraModel(
            ImageWidth: width,
            ImageHeight: height,
            FocalLengthPx: focalLengthPx,
            PrincipalX: width * 0.5,
            PrincipalY: height * 0.5,
            Position: position,
            Right: right,
            Down: down,
            Forward: fwd,
            RadialK1: radialK1);
    }

    public (double YawRad, double PitchRad, double RollRad) ToYawPitchRoll()
    {
        var yaw = Math.Atan2(Forward.Y, Forward.X);
        var pitch = Math.Asin(Math.Clamp(Forward.Z, -1.0, 1.0));
        var right0 = new Vec3(Math.Sin(yaw), -Math.Cos(yaw), 0.0).Normalized();
        var down0 = Vec3.Cross(Forward, right0).Normalized();
        var roll = Math.Atan2(Vec3.Dot(Right, down0), Vec3.Dot(Right, right0));
        return (yaw, pitch, roll);
    }

    public PixelPoint? TryProject(Vec3 worldPoint)
    {
        var d = worldPoint - Position;
        var qz = Vec3.Dot(d, Forward);
        if (qz <= 0.05)
            return null;

        var qx = Vec3.Dot(d, Right);
        var qy = Vec3.Dot(d, Down);
        var xn = qx / qz;
        var yn = qy / qz;

        if (RadialK1 != 0.0)
        {
            var r2 = xn * xn + yn * yn;
            var factor = 1.0 + RadialK1 * r2;
            xn *= factor;
            yn *= factor;
        }

        return new PixelPoint(
            FocalLengthPx * xn + PrincipalX,
            FocalLengthPx * yn + PrincipalY);
    }

    public PixelPoint Project(Vec3 worldPoint) =>
        TryProject(worldPoint) ?? new PixelPoint(double.NaN, double.NaN);

    /// <summary>
    /// Unit ray direction in world coordinates through pixel (u, v), inverting radial distortion k1 if non-zero.
    /// </summary>
    public Vec3 PixelRayWorld(double u, double v)
    {
        var xd = (u - PrincipalX) / FocalLengthPx;
        var yd = (v - PrincipalY) / FocalLengthPx;
        var xn = xd;
        var yn = yd;

        if (RadialK1 != 0.0)
        {
            // Invert x_d = x_n * (1 + k1 * r^2) via 4 fixed-point steps.
            for (var iter = 0; iter < 4; iter++)
            {
                var r2 = xn * xn + yn * yn;
                var denom = 1.0 + RadialK1 * r2;
                if (Math.Abs(denom) < 1e-6) break;
                xn = xd / denom;
                yn = yd / denom;
            }
        }

        return (Right * xn + Down * yn + Forward).Normalized();
    }

    /// <summary>
    /// Intersects the camera ray through pixel (u, v) with horizontal plane Z = zPlaneMeters.
    /// </summary>
    public Vec3? UnprojectToPlaneZ(double u, double v, double zPlaneMeters = 0.0)
    {
        var rayWorld = PixelRayWorld(u, v);
        if (Math.Abs(rayWorld.Z) < 1e-7)
            return null;

        var s = (zPlaneMeters - Position.Z) / rayWorld.Z;
        if (s <= 0.0)
            return null;

        return Position + rayWorld * s;
    }

    /// <summary>
    /// Intersects the camera ray through pixel (u, v) with vertical plane X = xPlaneMeters.
    /// </summary>
    public Vec3? UnprojectToPlaneX(double u, double v, double xPlaneMeters)
    {
        var rayWorld = PixelRayWorld(u, v);
        if (Math.Abs(rayWorld.X) < 1e-7)
            return null;

        var s = (xPlaneMeters - Position.X) / rayWorld.X;
        if (s <= 0.0)
            return null;

        return Position + rayWorld * s;
    }

    /// <summary>
    /// 3x3 ground-plane homography H mapping (X, Y, 1) on Z = 0 to homogeneous pixel coordinates (u, v, 1)
    /// for the undistorted pinhole camera.
    /// </summary>
    public double[] ComputeGroundHomography()
    {
        // P_cam = R * (X, Y, 0)^T + t, where t = -R * Position
        var tx = -Vec3.Dot(Right, Position);
        var ty = -Vec3.Dot(Down, Position);
        var tz = -Vec3.Dot(Forward, Position);

        // Columns of M = [r1, r2, t]
        double m00 = Right.X,   m01 = Right.Y,   m02 = tx;
        double m10 = Down.X,    m11 = Down.Y,    m12 = ty;
        double m20 = Forward.X, m21 = Forward.Y, m22 = tz;

        // H = K * M
        var h = new double[9];
        h[0] = FocalLengthPx * m00 + PrincipalX * m20;
        h[1] = FocalLengthPx * m01 + PrincipalX * m21;
        h[2] = FocalLengthPx * m02 + PrincipalX * m22;

        h[3] = FocalLengthPx * m10 + PrincipalY * m20;
        h[4] = FocalLengthPx * m11 + PrincipalY * m21;
        h[5] = FocalLengthPx * m12 + PrincipalY * m22;

        h[6] = m20;
        h[7] = m21;
        h[8] = m22;

        if (Math.Abs(h[8]) > 1e-9)
        {
            var inv = 1.0 / h[8];
            for (var i = 0; i < 9; i++)
                h[i] *= inv;
        }

        return h;
    }
}
