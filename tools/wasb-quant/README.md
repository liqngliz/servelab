# WASB quantization study

Scripts for HANDOFF.md section 1. Data, models, venv and results stay outside Git in `../serve-app-handoff/servelab-data/quant/` (`Q` below).

| Step | Command (from `Source`) | Output in `Q` |
|---|---|---|
| Venv | `python3.11 -m venv $Q/venv && $Q/venv/bin/pip install -r tools/wasb-quant/requirements.txt` | `venv/` |
| Triples | `SERVELAB_QUANT_DIR=$Q dotnet test tests/ServeLab.Validation -c Release --filter FullyQualifiedName~WasbQuantDataTests` | `manifest.json`, `tensors/*.f32` (1.4 GB) |
| Variants | `$Q/venv/bin/python tools/wasb-quant/quantize.py $Q` | `models/*.onnx`, `models/variants.json` |
| Browser timing + accuracy | `caffeinate -i node tools/wasb-quant/bench.cjs $Q webkit,chrome 6 3` | `results/bench-<engine>-t6.json` |
| Timing only | `BENCH_NO_ACCURACY=1 caffeinate -i node tools/wasb-quant/bench.cjs $Q webkit,chrome 1 3` | `results/bench-<engine>-t1.json` |
| Tables | `node tools/wasb-quant/compare.cjs $Q` | `results/comparison.md` |
| Single-layer kernels | `$Q/venv/bin/python tools/wasb-quant/microconv.py $Q && node tools/wasb-quant/microbench.cjs $Q webkit` | `micro/*.onnx` |

Prerequisite for the Node scripts: a build of `tests/ServeLab.E2E` (Playwright driver); Chrome installed for `chrome`.

## Data

- Calibration: 64 triples (32 full, 32 crops) from the owner recording `12-14-2026-Filtered-Rallies.mp4`, uniform timestamps, seed 7, no labels. The benchmark footage README forbids training on it, so it never calibrates.
- Evaluation: 217 triples from `d1-match`, `practice`, `rec-match` full videos. Strata from `validation/serve_shot_times.csv` (scoring only): contact, flight, bounce-approx (contact + 0.6–1.0 s), bounce-gap crop (side 0.36), rally, empty (≥ 2 s from any shot), uniform. 115 have a native detection.
- Tensors: `WasbBallCodec.FillInputTensor`, default overlay masks, 3 frames at 30 fps (mobile cap). Crops: side 0.18–0.65, centred on the FP32 full-frame detection (label-free), as pass 2.
- Reference: native ORT CPU FP32 (C# `Microsoft.ML.OnnxRuntime` 1.20.1, `ORT_ENABLE_ALL`), decoded with `WasbBallCodec.ExtractCandidates` (threshold 0.42 full / 0.30 crop).

## Scoring

Per frame slot, top candidate: agree = both empty, or both present within 2 source px and 0.05 peak confidence. Ball-present agreement counts only slots where the reference has a ball. `bench.cjs` ports `ExtractCandidates` to JS; browser FP32 matches the native reference on 100% of slots.

## Bench design

- Shipped bundle `wwwroot/lib/ort/ort.wasm.min.mjs` (onnxruntime-web 1.31.1), `graphOptimizationLevel: 'all'`, COOP/COEP (isolated, threaded).
- Timing set: 1 full + 1 crop triple per recording; 2 warm-ups, then 5 passes over the 6 triples per round; fresh page per model; model order rotated and reversed each round.
- Detector outputs never cached; model SHA-256 recorded per run.
