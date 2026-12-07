# Tier 2b validation

Use the 89 supplied tennis serve clips under `servelab-data` as the video validation dataset. The local [clip folder](../../serve-app-handoff/servelab-data/serve-benchmark/clips_blurred/) and [serve index](../../serve-app-handoff/servelab-data/serve-benchmark/serve_index.csv) are in the handoff folder next to `Source`. The index identifies each clip in its `clip` column and supplies speed, in/fault, and bounce position where available.

## Blind runs

1. Verify that every indexed filename matches one clip. Assign neutral IDs such as `serve-001` in index order and give the analysis pipeline only copies with those neutral names.
2. Keep the ID-to-filename mapping and index values out of the analysis pipeline. Mask any remaining score boxes and logos before detection.
3. Join the output to the index by neutral ID after analysis. For timing comparisons, subtract `clip_start_s` from source timestamps to get clip-relative times.
4. Report agreement with the supplied index, the number of comparable serves for each metric, tracking coverage, and analysis failures. See [HANDOFF.md](../HANDOFF.md#tier-2b--supplied-serve-clips) for the starting targets.

Keep the clips, index, and per-serve outputs outside Git. Reserve the supplied clips for internal validation.
