using ServeLab.Core.Calibration;
using ServeLab.Core.Physics;

namespace ServeLab.Pipeline;

/// <summary>Builds the serve review overlay (court lines, ball detections, fitted path) for one tracked serve.</summary>
public static class ServeOverlayBuilder
{
    private const int SamplesPerLine = 24;
    private const int FrameSamplesPerLine = 6;

    public static ServeOverlay Build(TrackedServeWindow tw, ServeFitResult? fit)
    {
        var camera = tw.RepresentativeCamera;
        var width = camera?.ImageWidth ?? tw.Metadata.DisplayWidth;
        var height = camera?.ImageHeight ?? tw.Metadata.DisplayHeight;

        var traj = tw.FinalTrajectory;
        var ball = traj.TossPoints.Concat(traj.FlightPoints).Concat(traj.PostBouncePoints)
            .OrderBy(p => p.TimestampSeconds)
            .Select(p => new OverlayPoint(p.TimestampSeconds, p.X, p.Y))
            .ToList();

        var lines = new List<OverlayLine>();
        var path = new List<OverlayPoint>();
        var frames = new List<OverlayCourtFrame>();
        if (camera is not null)
        {
            lines = CourtLines(camera, SamplesPerLine);
            foreach (var fc in tw.FrameCameras)
            {
                if (fc.Camera is { } frameCamera)
                    frames.Add(new OverlayCourtFrame(fc.TimestampSeconds, CourtLines(frameCamera, FrameSamplesPerLine)));
            }

            if (fit is { IsValid: true, FittedPathTimes: { } times } && times.Count == fit.FittedPathWorld.Count)
            {
                // Each point through the camera of the nearest frame, so the path stays on the ball when the camera moves.
                var cams = tw.FrameCameras.Where(f => f.Camera is not null).OrderBy(f => f.TimestampSeconds).ToList();
                CameraModel CameraAt(double t)
                {
                    if (cams.Count == 0) return camera;
                    var best = cams[0];
                    foreach (var f in cams)
                        if (Math.Abs(f.TimestampSeconds - t) < Math.Abs(best.TimestampSeconds - t)) best = f;
                    return best.Camera!;
                }
                for (var i = 0; i < times.Count; i++)
                {
                    if (CameraAt(times[i]).TryProject(fit.FittedPathWorld[i]) is { } px)
                        path.Add(new OverlayPoint(times[i], px.U, px.V));
                }
            }
        }

        var cam = camera is null ? null : new OverlayCamera(camera.FocalLengthPx, camera.Position.X, camera.Position.Y, camera.Position.Z);
        return new ServeOverlay(width, height, lines, ball, path, frames, cam);
    }

    private static List<OverlayLine> CourtLines(CameraModel camera, int samples)
    {
        var lines = new List<OverlayLine>();
        foreach (var seg in CourtGeometry.GroundLines)
            AddProjected(lines, camera, new Vec3(seg.X0, seg.Y0, 0), new Vec3(seg.X1, seg.Y1, 0), samples);

        // Net: posts and the top of the net (1.07 m at the posts, 0.914 m at the centre strap).
        var post = CourtGeometry.NetPostOffsetY;
        AddProjected(lines, camera, new Vec3(CourtGeometry.XNet, -post, 0), new Vec3(CourtGeometry.XNet, -post, CourtGeometry.NetHeightPost), samples);
        AddProjected(lines, camera, new Vec3(CourtGeometry.XNet, post, 0), new Vec3(CourtGeometry.XNet, post, CourtGeometry.NetHeightPost), samples);
        AddProjected(lines, camera, new Vec3(CourtGeometry.XNet, -post, CourtGeometry.NetHeightPost), new Vec3(CourtGeometry.XNet, 0, CourtGeometry.NetHeightCentre), samples);
        AddProjected(lines, camera, new Vec3(CourtGeometry.XNet, 0, CourtGeometry.NetHeightCentre), new Vec3(CourtGeometry.XNet, post, CourtGeometry.NetHeightPost), samples);
        return lines;
    }

    /// <summary>Samples a 3D segment and keeps the runs that project in front of the camera.</summary>
    private static void AddProjected(List<OverlayLine> lines, CameraModel camera, Vec3 a, Vec3 b, int samples)
    {
        var run = new List<(double X, double Y)>();
        for (var i = 0; i <= samples; i++)
        {
            var p = a + (b - a) * ((double)i / samples);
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
