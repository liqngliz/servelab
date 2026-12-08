# Local validation videos

What each set validates, targets and presets: [HANDOFF.md section 5](../HANDOFF.md#5-validation).

| Set | Location (outside Git) | Answers |
|---|---|---|
| Serve clips, 89 | [clips_blurred/](../../serve-app-handoff/servelab-data/serve-benchmark/clips_blurred/) | [serve_index.csv](../../serve-app-handoff/servelab-data/serve-benchmark/serve_index.csv), `clip` column = file name |
| Full videos, 3 | [full_videos/](../../serve-app-handoff/servelab-data/serve-benchmark/full_videos/) | [serve_shot_times.csv](serve_shot_times.csv), `video` column = file name; serve rows carry `clip_id` |
| Converted copies | `../../serve-app-handoff/servelab-data/converted/<preset>/` | same as their source |

Both folders are in the handoff folder next to `Source`. Clip and video file names contain the answers (type, speed, result): never pass them to the pipeline.

## Serve clips: blind runs

1. Verify that every indexed file name matches one clip. Assign neutral IDs such as `serve-001` in index order and give the pipeline only copies with those names.
2. Keep the ID-to-file mapping and index values out of the pipeline. Mask the score box and logo before detection.
3. Join the output to the index by neutral ID after analysis. Clip-relative times: `contact_s − clip_start_s`.
4. Report agreement with the index, comparable serves per metric, tracking coverage and failures by recording group.

## Full videos: slicing and end-to-end

1. Copy each video to a neutral name (`video-1.mp4` …) and run serve detection on the whole file. Keep `serve_shot_times.csv` out of the pipeline until scoring.
2. Score detections against the `Serve` rows (contact within ±0.3 s); count matches to other rows as false positives by `shot`.
3. Run the measurement steps on the detected windows; join matched serves to `serve_index.csv` through `clip_id`: `svNNN` is data row NNN of the index (`sv001` = first row). `contact_s` in both files is on the full-video timeline.

## Production-format copies

The runner creates them with FFmpeg (installed for tests only) from either set, one folder per preset, and reuses them while the source hash and preset are unchanged. File names keep the neutral IDs.

## Owner recordings

Label new recordings in a copy of [serve_labels_template.csv](serve_labels_template.csv), kept outside Git with the videos.

Keep all videos, the index, converted copies and per-serve outputs outside Git.
