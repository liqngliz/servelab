# Third-party packages and models

Every external package or pretrained model adopted in this repository is listed here with its licence.

## NuGet packages

| Package | Version | Licence | Used in |
|---|---|---|---|
| `Microsoft.AspNetCore.Components.Web` | 10.0.16 | MIT | `ServeLab.Shared` |
| `Microsoft.AspNetCore.Components.WebAssembly` | 10.0.16 | MIT | `ServeLab.Web` |
| `Microsoft.AspNetCore.Components.WebAssembly.DevServer` | 10.0.16 | MIT | `ServeLab.Web` (dev server only, `PrivateAssets="all"`) |
| `Microsoft.ML.OnnxRuntime` | 1.20.1 | MIT | `ServeLab.Validation` (test-only native ONNX runner) |
| `Microsoft.NET.Test.Sdk` | 17.14.1 | MIT | `ServeLab.Core.Tests`, `ServeLab.Validation`, `ServeLab.E2E` |
| `Microsoft.Playwright` | 1.65.2 | Apache-2.0 | `ServeLab.E2E` |
| `xunit` | 2.9.3 | Apache-2.0 | `ServeLab.Core.Tests`, `ServeLab.Validation`, `ServeLab.E2E` |
| `xunit.runner.visualstudio` | 3.1.4 | Apache-2.0 | `ServeLab.Core.Tests`, `ServeLab.Validation`, `ServeLab.E2E` |

## JavaScript packages

| Package | Version | Licence | Used in |
|---|---|---|---|
| `mp4box` (`mp4box.js`) | 2.6.0 | BSD-3-Clause | `ServeLab.Web` (MP4/MOV demuxing for WebCodecs) |
| `onnxruntime-web` | 1.31.1 | MIT | `ServeLab.Web` (WebGPU + WebAssembly ONNX inference) |

## Pretrained models

| Model | Source | Licence | Notes |
|---|---|---|---|
| `WASB-SBDT` Tennis (`wasb_tennis_best.pth.tar` exported locally to `wasb_tennis.onnx`) | `github.com/nttcom/WASB-SBDT` (`MODEL_ZOO.md`) | MIT (Copyright (c) 2023 NTT Communications Corporation) | Weights kept outside Git. Trained on the NYCU/NCTU TrackNet tennis dataset; review dataset provenance before commercial distribution. |
| `MoveNet MultiPose Lightning` (`movenet_multipose_lightning.onnx`) | Google / `huggingface.co/Xenova/movenet-multipose-lightning` | Apache-2.0 | Weights kept outside Git. Wrapped behind `IPoseDetector` (17 COCO keypoints) for drop-in replacement if higher accuracy is needed. |

## Fonts

| Font | Source | Licence | Used in |
|---|---|---|---|
| `Barlow` (400, 500, 600) & `Barlow Condensed` (600, 700) WOFF2 | Fontsource / Jeremy Tribby (`github.com/jpt/barlow`) | SIL Open Font License 1.1 | `ServeLab.Shared` (self-hosted, no external CDN requests) |
