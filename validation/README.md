# Validation clips

`manifest.csv` lists public tennis-serve videos and datasets for benchmarking the analysis pipeline (HANDOFF.md section 5, Tier 2). `tools/ServeLab.ClipFetcher` downloads them **outside the repo** and records licence and video facts next to each clip.

## Tiers

| Tier | What | Download? | Use |
|---|---|---|---|
| **A** | Stock and open clips: Pexels (17), Mixkit (4), Pixabay (1), Freesound CC0 audio (1), Wikimedia Commons (1), plus a YouTube Creative Commons search link | Yes. Free licences allow download and internal use. Never redistribute the raw clips. | Detection, court calibration, segmentation, audio gating |
| **D** | Research datasets: TrackNet ball labels, TennisCourtDetector keypoints, tennis_serve_dataset (serve **speed** labels from broadcast scoreboards), THETIS, TennisEye | Manual. Each has its own terms; read them. | Train/evaluate detectors; speed ground truth for broadcast/back view |
| **B** | Reference only (19 YouTube, 2 Reddit, plus a Reddit search link) | Only with `--accept-reference-terms`, meaning you have permission or a private/internal-use exception applies | Real rec phone footage, side-view pro practice, radar-gun readouts, broadcast serves with on-screen speed |

Things to know:

- **Stock clips:** often slow motion played back at 24–30 fps. Their timing is wrong for speed, so `slow_motion=check`, and the meta file warns about it. Use them for detection and calibration, not for speed.
- **Speed ground truth comes from:**
  - tier B radar videos;
  - broadcast compilations, reading the on-screen speed per serve;
  - the tennis_serve_dataset;
  - best of all, the owner's own radar-gun sessions (Tier 3).
- **Clips with children** (some juniors, Pixabay 259142): internal testing only, never publish frames.
- **Reddit posters are private people:** ask them first. It's also the best way to get consented rec clips with their measured speeds.

## Run the fetcher

Requirements:
- the .NET SDK;
- `ffprobe`/`ffmpeg` (FFmpeg) on PATH;
- `yt-dlp` on PATH for `yt-dlp` rows (keep it updated with `yt-dlp -U`; YouTube also needs a JavaScript runtime such as Deno or Node).

Free API keys for the stock sites go in environment variables: `PEXELS_API_KEY`, `PIXABAY_API_KEY`. Optionally set `SERVELAB_CONTACT` (an email or URL), which goes into the user agent.

```bash
cd tools/ServeLab.ClipFetcher
dotnet run -- list                                   # everything, grouped by tier
dotnet run -- fetch --dry-run                         # what tier A would do
dotnet run -- fetch                                   # tier A -> ~/servelab-data/clips
dotnet run -- fetch --tiers B --ids yt-1El6HJZXPLk --accept-reference-terms
dotnet run -- probe ~/servelab-data/clips/pexels-4902773.mp4
```

Options:
- `--out <dir>`: output folder (refused if inside a git repo);
- `--max-height 1080`: maximum resolution to download;
- `--force`: re-download;
- `--delay-ms`: pause between downloads (default 3000);
- `--yt-dlp <path>`: location of yt-dlp.

Output, per clip:
- `<id>.<ext>`: the video;
- `<id>.meta.json`: manifest row, sha256, ffprobe facts and warnings. The facts include resolution, rotation/portrait, nominal vs average fps, a **variable-frame-rate check** from real frame timestamps, codec and audio rate. Warnings cover slow motion, VFR and low quality.
- `<id>.info.json`: yt-dlp metadata, for yt-dlp rows only.

Per folder: `fetch_log.csv` and `ATTRIBUTION.md`.

`manual` rows print what to do: download from the page and save as `<id>.<ext>`. Then run `fetch` again so the meta file gets written.

## Serve benchmark labels

The local handoff folder next to the repository contains the [89 clips](../../serve-app-handoff/servelab-data/serve-benchmark/) and their [benchmark labels](../../serve-app-handoff/repo/validation/serve_benchmark_labels.csv). Each label row has a neutral `clip_id` for blind runs and times relative to the clip start. Report agreement with the overlay readings as described in [HANDOFF.md](../HANDOFF.md#tier-2b-serve-benchmark-provided-use-from-milestone-3-on).

## Labelling ground truth

Copy `serve_labels_template.csv` to the data folder and add one row per serve:
- clip id and serve number;
- contact and bounce times;
- reference speed and where it came from (radar overlay, scoreboard, radar gun);
- camera view, first/second serve, in/fault.

The validation runner joins these with the pipeline output.

## Adding clips

- Add a row to `manifest.csv`. The id may only use letters, digits, `-`, `_` and `.`.
- Use tier A only when the licence clearly allows download and reuse, for example a YouTube video whose page says "Creative Commons Attribution licence (reuse allowed)". Put the licence URL in `license_url`.
- `section` (e.g. `00:52-01:30`) makes yt-dlp download only that part.
