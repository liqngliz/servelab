using System.Text.Json;
using Microsoft.Playwright;
using ServeLab.Validation;

namespace ServeLab.E2E;

[Collection(WebAppCollection.Name)]
public sealed class FragmentedMp4E2ETests(ServeLabWebFixture fixture)
{
    [Fact]
    public async Task FragmentedMp4_ReadsTheSameDurationAndFramesAsTheRegularFile()
    {
        var paths = ValidationPaths.Discover();
        var clip = Directory.GetFiles(paths.ClipsBlurredDir, "practice_01_*.mp4").Single();
        var dir = Directory.CreateTempSubdirectory("servelab-frag-");
        var fragmented = Path.Combine(dir.FullName, "fragmented.mp4");
        try
        {
            // Same frames, fragmented container with an empty moov (header duration 0), as some phones and editors write.
            var psi = new System.Diagnostics.ProcessStartInfo("ffmpeg") { UseShellExecute = false, RedirectStandardError = true };
            foreach (var a in new[] { "-v", "error", "-y", "-i", clip, "-c", "copy", "-movflags", "frag_keyframe+empty_moov+default_base_moof", fragmented })
                psi.ArgumentList.Add(a);
            using (var ff = System.Diagnostics.Process.Start(psi)!)
            {
                var err = await ff.StandardError.ReadToEndAsync();
                await ff.WaitForExitAsync();
                Assert.True(ff.ExitCode == 0, $"ffmpeg failed: {err}");
            }

            var page = await fixture.Browser.NewPageAsync();
            try
            {
                await page.GotoAsync($"{fixture.BaseUrl}/lab", new PageGotoOptions { WaitUntil = WaitUntilState.NetworkIdle });
                async Task<JsonElement> OpenAsync(string file)
                {
                    await page.Locator("#lab-video-file").SetInputFilesAsync(file);
                    var json = await page.EvaluateAsync<string>(@"async () => {
                        const m = await import('./js/mediaInterop.js');
                        const r = await m.openFile('lab-video-file');
                        return JSON.stringify(r.info);
                    }");
                    return JsonDocument.Parse(json).RootElement;
                }

                var regular = await OpenAsync(clip);
                var frag = await OpenAsync(fragmented);

                Assert.True(frag.GetProperty("supported").GetBoolean());
                Assert.Equal(regular.GetProperty("frameCount").GetInt32(), frag.GetProperty("frameCount").GetInt32());
                // Header duration vs end of the last frame: within 0.1 s (duration only picks clip or full-video mode).
                Assert.InRange(frag.GetProperty("durationSeconds").GetDouble(),
                    regular.GetProperty("durationSeconds").GetDouble() - 0.1,
                    regular.GetProperty("durationSeconds").GetDouble() + 0.1);
                Assert.True(frag.GetProperty("durationSeconds").GetDouble() > 1.0);
            }
            finally
            {
                await page.CloseAsync();
            }
        }
        finally
        {
            dir.Delete(recursive: true);
        }
    }
}
