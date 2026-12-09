using ServeLab.Core;

namespace ServeLab.Core.Tests;

public sealed class SkeletonTests
{
    [Fact]
    public void ProductName_IsServeLab()
    {
        Assert.Equal("ServeLab", ServeLabInfo.ProductName);
    }
}
