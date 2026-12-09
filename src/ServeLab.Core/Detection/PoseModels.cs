namespace ServeLab.Core.Detection;

/// <summary>
/// Standard 17 COCO keypoint indices shared by MoveNet, RTMPose, and other pose backends.
/// </summary>
public static class CocoKeypoint
{
    public const int Count = 17;
    public const int Nose = 0;
    public const int LeftEye = 1;
    public const int RightEye = 2;
    public const int LeftEar = 3;
    public const int RightEar = 4;
    public const int LeftShoulder = 5;
    public const int RightShoulder = 6;
    public const int LeftElbow = 7;
    public const int RightElbow = 8;
    public const int LeftWrist = 9;
    public const int RightWrist = 10;
    public const int LeftHip = 11;
    public const int RightHip = 12;
    public const int LeftKnee = 13;
    public const int RightKnee = 14;
    public const int LeftAnkle = 15;
    public const int RightAnkle = 16;
}

public readonly record struct PoseKeypoint(double X, double Y, double Score);

public sealed record PersonPose(
    double Score,
    double BoxX,
    double BoxY,
    double BoxWidth,
    double BoxHeight,
    IReadOnlyList<PoseKeypoint> Keypoints)
{
    public double CenterX => BoxX + BoxWidth * 0.5;
    public double CenterY => BoxY + BoxHeight * 0.5;
    public double BottomY => BoxY + BoxHeight;

    /// <summary>
    /// Highest confident wrist/elbow elevation above head/shoulder line, normalized by person height.
    /// Positive when an arm is raised above the shoulders/head (serve trophy or contact reach).
    /// </summary>
    public double ArmRaiseRatio(double minKeypointScore = 0.15)
    {
        if (Keypoints.Count < CocoKeypoint.Count || BoxHeight <= 1.0)
            return double.NaN;

        var shoulderY = BestAverageY(CocoKeypoint.LeftShoulder, CocoKeypoint.RightShoulder, minKeypointScore);
        var headY = Keypoints[CocoKeypoint.Nose].Score >= minKeypointScore
            ? Keypoints[CocoKeypoint.Nose].Y
            : shoulderY;

        var refY = double.IsNaN(shoulderY) ? BoxY + BoxHeight * 0.22 : shoulderY;
        var highestArmY = double.PositiveInfinity;

        ReadOnlySpan<int> armIndices = [CocoKeypoint.LeftWrist, CocoKeypoint.RightWrist, CocoKeypoint.LeftElbow, CocoKeypoint.RightElbow];
        foreach (var idx in armIndices)
        {
            var kp = Keypoints[idx];
            if (kp.Score >= minKeypointScore && kp.Y < highestArmY)
                highestArmY = kp.Y;
        }

        if (double.IsPositiveInfinity(highestArmY))
            return double.NaN;

        // Image Y grows downward: smaller Y means higher in the frame.
        var aboveRef = refY - highestArmY;
        if (!double.IsNaN(headY) && highestArmY < headY)
            aboveRef = Math.Max(aboveRef, (refY - headY) + (headY - highestArmY));

        return aboveRef / BoxHeight;
    }

    /// <summary>
    /// Lowest confident ankle/foot Y coordinate (or bounding box bottom fallback).
    /// </summary>
    public double FootY(double minKeypointScore = 0.15)
    {
        if (Keypoints.Count < CocoKeypoint.Count)
            return BottomY;

        var la = Keypoints[CocoKeypoint.LeftAnkle];
        var ra = Keypoints[CocoKeypoint.RightAnkle];
        if (la.Score >= minKeypointScore && ra.Score >= minKeypointScore)
            return Math.Max(la.Y, ra.Y);
        if (la.Score >= minKeypointScore) return la.Y;
        if (ra.Score >= minKeypointScore) return ra.Y;
        return BottomY;
    }

    private double BestAverageY(int aIdx, int bIdx, double minScore)
    {
        var a = Keypoints[aIdx];
        var b = Keypoints[bIdx];
        if (a.Score >= minScore && b.Score >= minScore)
            return 0.5 * (a.Y + b.Y);
        if (a.Score >= minScore) return a.Y;
        if (b.Score >= minScore) return b.Y;
        return double.NaN;
    }
}

public sealed record FramePose(
    int FrameIndex,
    double TimestampSeconds,
    int FrameWidth,
    int FrameHeight,
    IReadOnlyList<PersonPose> People);
