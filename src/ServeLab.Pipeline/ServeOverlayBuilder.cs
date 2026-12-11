using ServeLab.Core.Calibration;
using ServeLab.Core.Physics;

namespace ServeLab.Pipeline;

/// <summary>Builds the serve review overlay (court lines, ball detections, fitted path) for one tracked serve.</summary>
public static class ServeOverlayBuilder
{
    private const int SamplesPerLine = 24;

    public static ServeOverlay Build(TrackedServeWindow tw, ServeFitResult? fit)
    {
        var camera = tw.RepresentativeCamera;
        var width = camera?.ImageWidth ?? tw.Metadata.Width;
        var height = camera?.ImageHeight ?? tw.Metadata.Height;

        var traj = tw.FinalTrajectory;
        var ball = traj.TossPoints.Concat(traj.FlightPoints).Concat(traj.PostBouncePoints)
            .OrderBy(p => p.TimestampSeconds)
            .Select(p => new OverlayPoint(p.TimestampSeconds, p.X, p.Y))
            .ToList();

        var lines = new List<OverlayLine>();
        var path = new List<OverlayPoint>();
        if (camera is not null)
        {
            foreach (var seg in CourtGeometry.GroundLines)
                AddProjected(lines, camera, new Vec3(seg.X0, seg.Y0, 0), new Vec3(seg.X1, seg.Y1, 0));

            // Net: posts and the top of the net (1.07 m at the posts, 0.914 m at the centre strap).
            var post = CourtGeometry.NetPostOffsetY;
            AddProjected(lines, camera, new Vec3(CourtGeometry.XNet, -post, 0), new Vec3(CourtGeometry.XNet, -post, CourtGeometry.NetHeightPost));
            AddProjected(lines, camera, new Vec3(CourtGeometry.XNet, post, 0), new Vec3(CourtGeometry.XNet, post, CourtGeometry.NetHeightPost));
            AddProjected(lines, camera, new Vec3(CourtGeometry.XNet, -post, CourtGeometry.NetHeightPost), new Vec3(CourtGeometry.XNet, 0, CourtGeometry.NetHeightCentre));
            AddProjected(lines, camera, new Vec3(CourtGeometry.XNet, 0, CourtGeometry.NetHeightCentre), new Vec3(CourtGeometry.XNet, post, CourtGeometry.NetHeightPost));

            if (fit is { IsValid: true, FittedPathTimes: { } times } && times.Count == fit.FittedPathWorld.Count)
            {
                for (var i = 0; i < times.Count; i++)
                {
                    if (camera.TryProject(fit.FittedPathWorld[i]) is { } px)
                        path.Add(new OverlayPoint(times[i], px.U, px.V));
                }
            }
        }

        return new ServeOverlay(width, height, lines, ball, path);
    }

    /// <summary>Samples a 3D segment and keeps the runs that project in front of the camera.</summary>
    private static void AddProjected(List<OverlayLine> lines, CameraModel camera, Vec3 a, Vec3 b)
    {
        var run = new List<(double X, double Y)>();
        for (var i = 0; i <= SamplesPerLine; i++)
        {
            var p = a + (b - a) * ((double)i / SamplesPerLine);
            if (camera.TryProject(p) is { } px)
            {
                run.Add((px.U, px.V));
                continue;
            }
            if (run.Count >= 2) lines.Add(new OverlayLine(run));
            run = [];
        }
        if (run.Count >= 2) lines.Add(new OverlayLine(run));
    }
}
