# Serve Lab open work for Opus

## 1. Make mobile CPU analysis faster

**First deliverable** — compare the current FP32 WASB ball detector with real-frame INT8 variants in the browser. Then test pipeline optimizations independently. Use existing local footage and automated comparisons. No manual labeling, retraining, new footage or GPU dependency. Keep FP32 as the shipping default during evaluation. Keep model files, videos, generated tensors and per-serve reports outside Git.

### Result 2026-12-16: INT8 rejected, offline FP32 fusion rejected

Scripts, data layout and commands: [tools/wasb-quant](tools/wasb-quant/README.md). Checkout e0b4d97 plus the uncommitted `modelRuntime.js` work; the bench loads `wwwroot/lib/ort/ort.wasm.min.mjs` (onnxruntime-web 1.31.1) directly. Mac: Apple M4 Pro, macOS 26.7.3, Playwright WebKit 27.2 (8 cores reported), Chrome 159.0.8154.59 (12). Converter: Python 3.11.5, ONNX 1.23.2, ONNX Runtime 1.32.0, NumPy 2.4.6, MinMax calibration on 64 owner-recording triples (seed 7). Evaluation: 217 benchmark triples, 3 recordings. Median ms per triple, 3 alternating rounds × 30 runs; agreement vs browser FP32 (identical to native FP32 on every slot).

| Variant | Bytes | WebKit 6 thr | Chrome 6 thr | WebKit 1 thr | Chrome 1 thr | Full / crop agree | Ball-present agree | Lost / added | Contact agree |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FP32 shipped | 5,184,728 | 208.2 | 206.8 | 1136.0 | 1115.5 | 100 / 100% | 100% | 0 / 0 | 100% |
| FP32 `quant_pre_process` | 5,198,782 | 1.02x | 1.01x | 0.99x | 1.00x | 100 / 100% | 100% | 0 / 0 | 100% |
| FP32 offline basic fusion | 5,185,637 | 1.00x | 1.00x | 0.99x | 1.00x | 100 / 100% | 100% | 0 / 0 | 100% |
| FP32 offline extended fusion | 5,181,771 | 1.00x | 1.01x | 1.00x | 1.00x | 100 / 100% | 100% | 0 / 0 | 100% |
| QDQ Conv, U8 act / S8 wt | 1,526,962 | 1.10x | 1.10x | 1.09x | 1.08x | 93.9 / 92.1% | 88.2% | 8 / 6 | 89.9% |
| QDQ Conv, U8 / U8 | 1,529,615 | 1.10x | 1.10x | 1.08x | 1.08x | 93.1 / 93.1% | 88.2% | 9 / 8 | 90.4% |
| QDQ all ops, U8 / S8 | 1,502,637 | 1.06x | 1.07x | 1.07x | 1.07x | 97.8 / 95.8% | 95.5% | 3 / 4 | 94.9% |
| QOperator all ops, U8 / S8 | 1,408,773 | 1.06x | 1.07x | 1.08x | 1.07x | 97.8 / 95.8% | 95.5% | 3 / 4 | 94.9% |
| QDQ all ops, per-tensor | 1,466,918 | 1.06x | 1.05x | 1.07x | 1.07x | 95.0 / 95.8% | 93.9% | 2 / 12 | 92.9% |

- QOperator U8/U8: ONNX Runtime 1.32 writes the same bytes as U8/S8 (dropped as duplicate).
- Load errors, invalid heatmap values: none. Practice (59 fps source) is the weakest recording for every INT8 variant (88–93%).
- Operators after ORT `all`: Conv-only QDQ keeps 33 QuantizeLinear + 44 DequantizeLinear around 7 Resize and 11 float Add; all-ops variants are integer end to end (1 Q, 1 DQ, 59 QLinearConv, 30 QLinearAdd, QLinearSigmoid). Removing the conversion boundaries cut the loss from 10% to 6–7% only.
- Cause, single-layer kernels (`microbench.cjs`, WebKit / Chrome): 64→64 3×3 Conv at 144×256, FP32 52.7 / 53.9 ms vs INT8 53.7 / 54.3 ms at 1 thread, 9.9 / 10.0 vs 10.8 / 11.2 ms at 6; the 9→64 stem at 288×512 costs 25–30% more in INT8. The wasm build's integer convolution is no faster than its FP32 SIMD path, so no graph rewrite recovers speed. Session profiling (`enableProfiling`) writes into the wasm file system and reaches no console: no per-node profile from the browser.
- Decision: reject all INT8 variants (slower in both engines at 1 and 6 threads; none reaches 95% ball-present plus contact agreement) and offline FP32 fusion (within ±2% of runtime `all`). FP32 stays. Phone runtime not measured (same wasm build on iPhone Safari; pending only if a future ORT release adds an int8 dot-product wasm path). Section C pipeline, blind and resilience checks skipped: no finalist.
### Result 2026-12-16: ball-pass reuse kept; 15 fps candidate check rejected

- Reuse ([mediaWorker.js](src/ServeLab.Web/wwwroot/js/mediaWorker.js) `alignTriples`, `wasbCache`): every requested frame runs in the triple a fixed grid over the analysed frame sequence assigns it (position / step, groups of 3), so the candidate check and the measuring stage request identical triples. Cached per triple by exact frame times, crop, masks, backend; full frames stored at 0.42 (lowest full-frame threshold), served to any request at or above it. Cache cleared on file open. `?reuse=0` on `/diagnostics/pipeline` = baseline; the report carries `wasb: { slots, passes, cachedSlots }`.
- Test: [BallPassReuseE2ETests](tests/ServeLab.E2E/BallPassReuseE2ETests.cs) (WebKit, wasm, isolated, `fps=30`), scoring [score-reuse.cjs](tools/wasb-quant/score-reuse.cjs) against `serve_shot_times.csv` (contact ± 0.3 s, label mph × 1.609).

Speed error: `Stage4EndToEndValidationTests.ReferenceComparisonSpeed` (50/50 travel/end blend, as the native validation) against the label.

| Video | Reuse | Total s | Model s | Ball passes | Measured | Within ±15% | > 30% | Median abs err | Mean signed err |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| d1-match (reuse run first) | off / on | 437 / 378 | 361 / 304 | 957 / 806 | 6 / 7 | 6 / 4 of 6 | 0 / 0 | 13.3 / 11.3% | −11.4 / −11.7% |
| practice (separate runs) | off / on | 1970 / 1271 | 1551 / 904 | 4006 / 2433 | 55 / 54 | 40 / 42 of 54 | 1 / 2 | 9.9 / 6.7% | +1.8 / −0.4% |
| rec-match (off first) | off / on | 847 / 778 | 649 / 580 | 1707 / 1494 | 10 / 11 | 7 / 7 of 10 | 1 / 1 | 13.1 / 13.7% | −13.4 / −13.6% |
| owner 1080p59 (off first) | off / on | 332 / 315 | 248 / 216 | 1120 / 747 | 18 / 16 | no labels | | | |

- All three labelled videos: 53/70 within ±15% with and without reuse. Paired impact speed per serve (on − off): practice median 0.0 km/h, median abs 4.3 (n = 53); rec-match 0.6 / 2.9 (10); d1-match 7.0 / 10.3 (6). Changing the triple boundaries moves single serves by detector noise, no bias. Pass count is deterministic (−12 to −39%); Mac wall times are single runs.
- Native reference, same day (`Stage4EndToEndValidationTests`, all three full videos): 58/70 within ±15% (82.9%), 0 above 30%, in/fault 90.3%, adjusted bounce median 0.56 m.
- 1B.4 trial, candidate check at 15 fps (`ServeDetector(pass2Fps: 15)`, native, `SERVELAB_PASS2_FPS=15` in FullVideoDetectionTests): pass-2 frames −50%, recall 91/91 → 80/91, 2 false positives. Rejected; default stays 30.
- Phone timing with reuse: pending (iPhone 17e run on the deployed build).

### Starting evidence

The first probe quantized only convolution layers. It used static QDQ (quantize/dequantize nodes), unsigned activations, per-channel weights and three synthetic calibration tensors. The Mac benchmark used the app's WebAssembly bundle, six threads, two warm-ups and nine timed runs per model. Times are median milliseconds per three frames. FP32 ran before and after both variants.

| WASB | Bytes | WebKit | Chrome |
|---|---:|---:|---:|
| FP32, first / last | 5,184,728 | 212.3 / 213.4 | 218.2 / 203.9 |
| Unsigned activations, signed weights | 1,526,621 | 231.6 | 236.8 |
| Unsigned activations and weights | 1,529,274 | 233.1 | 226.2 |

Both smaller models ran slower. The probe measured neither phone runtime nor detection accuracy. Investigate conversion overhead and operator coverage before attributing the slowdown. Real frames are needed to evaluate calibration quality.

Temporary files on the original Mac, if still present, are `/private/tmp/slquant16/{probe.py,check.cjs}`. From the directory containing `Source`, the smoke command is `node /private/tmp/slquant16/check.cjs wasb_tennis int8 uint8 wasb_tennis`. For reproduction, the converter used Python 3.11, ONNX 1.23.2, ONNX Runtime 1.32.0, NumPy 2.4.6, opset 17 and random seed 7 with uniform inputs in [−2, 2]. The FP32 SHA-256 was `18e1c531aa8aa4aaee6216027662f6f76009d0ae49cf58e98350469f07dd1186`. Make the next experiment reproducible without temporary files.

### A. Establish a controlled comparison

- [x] Record the checkout and local changes. Use the current [shared runtime](src/ServeLab.Web/wwwroot/js/modelRuntime.js) and [media worker](src/ServeLab.Web/wwwroot/js/mediaWorker.js). Keep MoveNet, frame selection, masks, camera fitting, thresholds and speed calibration fixed. Use separate local builds or a test-only model selector. Log the actual fetched model hash, backend, thread count, isolation and model call count. Isolate caches by model and preprocessing version. Bypass cached detector outputs for timings.
- [x] Automatically sample representative frame triples from permitted local recordings. Match production RGB normalization, frame order, timing, crop transforms and masks using [WasbBallCodec](src/ServeLab.Core/Detection/WasbBallCodec.cs). Cover full frames, refinement crops, contact, flight, bounce and empty scenes. Save a deterministic manifest of recording IDs, timestamps, crops and seed.
- [x] Split by source recording before sampling. Keep clips, full videos, crops and conversions of the same recording together. Reserve the blind benchmark for scoring. If independent calibration footage is unavailable, use leave-one-recording-out experiments and report each fold as exploratory. Keep reference labels out of calibration and model selection.

### B. Test one change at a time

1. Repeat the two Conv-only variants with real calibration inputs. Compare against FP32 on identical tensors. Then test broader supported quantization with QDQ and QOperator separately. Record quantized operator counts, remaining float operations, conversion boundaries, load errors and profiles where available. Check for unsupported operators, invalid heatmaps and silent fallback.
2. Compare offline graph preprocessing and fusion against the runtime's existing `all` optimization level. Measure optimized FP32 alone before combining with quantization. Stop pursuing variants that consistently lose on runtime and accuracy.
3. Profile decode, frame preparation, pose, full-frame WASB, crop retries, tracking and fitting. Count identical requests by recording, ordered timestamps, crop, masks, dimensions and model. Reuse only identical work. Check retained memory and cancellation. Before overlapping decode with inference, associate each payload with its request and settle outstanding calls on close or failure.
4. If inference still dominates, test smaller inputs only after verifying model shape support and mapping peaks back to source pixels. Evaluate predictive crops separately with full-frame reacquisition after a miss. Measure missed launches, extra detections and recovery after motion or cuts. Combine only individually verified improvements and rerun the comparison.

### C. Required tests for each finalist

| Check | Evidence required |
|---|---|
| Model parity | Compare identical real triples against browser FP32 and the native reference. Use [inference parity](tests/ServeLab.E2E/InferenceParityE2ETests.cs) tolerances separately for full frames and crops. At least 95% frame agreement within 2 px and 0.05 confidence. Report ball-present agreement, lost and added peaks separately so empty frames cannot hide failures. |
| Serve results | Run the three sample groups through the [pipeline spread check](tests/ServeLab.E2E/PipelineParityE2ETests.cs). Add a WASM case because the helper currently forces WebGPU. Compare calls, speed and bounce against the native jitter spread. Run the actual mobile upload path too, including its 30 fps cap. |
| Blind validation | Apply section 5 to both baseline and candidate. List gained and lost serves by recording, changed calls, coverage, missing speeds, impact reliability, calibrated travel, bounce speed, landing error, spin availability and set medians. Record spin drift as consistency only. Check close, moving and portrait cases separately. |
| Resilience | Verify one thread with service workers blocked, four and six where supported, no GPU bundle on mobile, dropped downloads, cancel/reopen, repeated uploads and long-video memory. Exercise FP32 recovery after candidate load failure and identify fallback runs in reports. |
| Real speed | Run Release AOT in iPhone Safari and midrange Android Chrome. Use the same short clip and continuous 5–10 serve session. Separate cold download/init from warm inference and Analyse-to-results time. Alternate baseline and candidate order for at least five paired runs per case. Report paired deltas, median, range, peak memory where available, crashes and sustained slowdown. Record device, OS, browser, FPS and actual threads. |

From `Source`, start with these checks. Serve each published `wwwroot` locally with SPA routing and set `SERVELAB_E2E_BASE_URL` to that build before running browser tests. Verify which model each runner loaded. Native tests using the original weights establish the reference only.

```sh
dotnet publish src/ServeLab.Web/ServeLab.Web.csproj -c Release -o /private/tmp/servelab-aot-baseline
dotnet test tests/ServeLab.Core.Tests -c Release
dotnet test tests/ServeLab.Validation -c Release --filter 'FullyQualifiedName~Stage4EndToEndValidationTests|FullyQualifiedName~ServeDetector_AllThreeFullVideos'
dotnet test tests/ServeLab.E2E -c Release --filter 'FullyQualifiedName~InferenceParityE2ETests|FullyQualifiedName~BrowserPipeline_SampleClips_WithinNativeRunnerSpread|FullyQualifiedName~LoadRetryE2ETests|FullyQualifiedName~SpeedTestE2ETests'
```

### D. Decision and handback

Return a comparison table per device and variant with commands, versions, model hashes, timing, coverage, accuracy and failures. Include the reproducible conversion and benchmark scripts, calibration manifest location, worst regressions and a keep/reject/pending decision. Keep a candidate only if repeated end-to-end gains exceed run-to-run variation, section 5 passes and there is no unexplained loss of coverage, accuracy or stability. A smaller download alone earns no speed credit. Mark phone validation pending if only desktop or emulated results are available. Continue independent pipeline work if quantization loses.

## 2. Fix upload state and framing

- [ ] In [ServeLabPage](src/ServeLab.Shared/Pages/ServeLabPage.razor), clear the previous measurement and restore manual controls when a replacement upload yields no usable serves. Test good upload → unusable upload → good upload, excluding every serve and Reset.
- [ ] Remove broadcast score and logo masks from ordinary uploads. Pass them explicitly for benchmark footage. Check that a ball near each masked corner survives detection in clean video.
- [x] Reproduce the court jitter discrepancy on serve-002 with three-frame and eight-frame sampling. Check for genuine camera movement versus unstable line detection. Compare close, moving and portrait footage against the same serves in the original framing.
  - 2026-12-16 ([CourtJitterDiagnosticTests](tests/ServeLab.Validation/CourtJitterDiagnosticTests.cs), [ImageShift](src/ServeLab.Core/Calibration/ImageShift.cs)): serve-002 (rec-match_02) jitter 0.49 / 0.47 / 3.05 px at steps 1 / 3 / 8; measured image shift 0.02 px (max 0.03) at every step: still camera, the jitter is line-detection noise. Per-frame solves swing focal 694–848 px; at step 1 fast tracking settles on f ≈ 848 px (residual ≈ 1.5 px, 9 lines), at step 8 it never leaves the 7-line anchor's basin. Consecutive identical solves hide the noise at steps 1 and 3.
  - Tried and reverted (native Stage4, baseline full videos 58/70 within ±15%, in/fault 90.3%, bounce 0.56 m): best solve for every frame of a still camera → 57/70, 88.7%, 4K preset 33 km/h off; image-shift jitter only (no stabilised flag, no densify) → 57/70, 90.3%, 0.62 m, 1080p30 preset 39 km/h off. The jitter-triggered dense court sampling helps because the solves are noisy. Open: make single-frame solves stable (anchor choice, full redetect cadence) before changing the jitter rule.
- [ ] Sample calibration across the entire flight on long or high-resolution clips. Use the same time-specific camera for tracking, bounce projection, fitting and replay. Check gaps and cuts, and report which detection rule rejected a missed serve.

## 3. Verify speed and spin

- [ ] For large speed errors, compare fitted contact and bounce times with visible frame brackets and usable audio. Vary timing, camera position and ball detections within their observed uncertainty. Report how much impact speed and spin change.
- 2026-12-18, racket impact vs visual impact frames (`label-audit/check_d_contact.csv`, 72 near-end clips, [ContactReconstructionValidationTests](tests/ServeLab.Validation/ContactReconstructionValidationTests.cs)). No reference heights exist; timing scored, heights reported.

  | | Impact error median / p90 / max | Last toss after impact | Speed ±15% | >30% | In/fault | Bounce adj. |
  |---|---|---|---|---|---|---|
  | Before | 14.0 / 48.5 / 148 ms | 4 (055, 063, 067, 071) | 57/70 | 0 | 67/72 | 0.603 m |
  | After | 12.7 / 32.6 / 55 ms | 0 | 59/70 (sessions of five 61/70) | 0 | 66/72 | 0.603 m |

  - Toss tail cleanup ([BallTracker.DropImplausibleTossTail](src/ServeLab.Core/Tracking/BallTracker.cs)): drops last toss points on the outgoing flight line, faster than the flight, or >90 px from the flight start; after a drop, toss points within 120 ms of the flight go too. Thresholds set on 17 tight brackets (13 genuine, 4 bad).
  - Unbracketed impact prior ([ServePhysicsFitter](src/ServeLab.Core/Physics/ServePhysicsFitter.cs)): first flight − 85 ms, sigma 0.45 → 0.05 s (sweep 0.45 / 0.08 / 0.05 / 0.035 on the same clips; tuned and scored on one set).
  - Impact pinned to the visual frame (oracle): single-window speed ±15% 66/70 vs 62/70 as tracked; remaining late impacts are unbracketed practice serves 43–55 ms late (041, 049, 055, 070, 080).
  - `ContactHeightUnreliable` ([ServeAnalysisPipeline.ContactHeightNote](src/ServeLab.Pipeline/ServeAnalysisPipeline.cs)): fit at its impact-time limit; unbracketed with no impact sound and fit >25 ms from the flight-start prior (5 of 6 impacts >40 ms off, 15 of 72 flagged); or fit height >0.50 m from the pose reach. UI shows "Contact height unreliable"; seed height median leaves them out.
  - In/fault −1: serve-063 now long (bounce 0.74 m past the service line; label In with its own bounce 0.20 m past). Far-end (report only): adjusted bounce 0.582 → 0.721 m, speed ±15% 11/17 unchanged.
  - Open: racket head not detected; pose reach has no timing (wrist peak time not kept); serve-055 still +49 ms and not flagged.
- [ ] Check whether alternative launch angles or spin axes explain the same flight. Validate absolute impact speed and rpm with independent measurements before making accuracy claims.
- [ ] Use available paired portrait and landscape footage and existing timestamps. Compare native 60 fps with frame-skipped 30 fps on the same serves. Record gaps in coverage without requesting manual labels.
  - 2026-12-16, 60 vs 30 fps done for the practice full video ([PracticeFrameRateValidationTests](tests/ServeLab.Validation/PracticeFrameRateValidationTests.cs); every second frame, original timestamps, x264 CRF 12, native runner, comparison speed against the 55 labelled serves): native 59 fps 54/55 speeds, 40 within ±15%, 2 above 30%, median abs 7.0%, mean signed −0.1%; 30 fps 55/55, 44, 1, 7.9%, +2.1%. Paired (54): 30 fps − native median +0.6 km/h, median abs 3.5, max abs 75.3. Coverage: one serve measured only at 30 fps. Spin not compared yet; portrait/landscape pairs pending.

## 4. Finish the video workflow

- [ ] Give early feedback on framing, court visibility and ball visibility before a long analysis. Flag low-confidence detections and let players add a missed hit or adjust a serve window. Reanalyse edited windows and update the session medians.
- [ ] Show per-serve uncertainty and explain missing measurements. Check that session scatter, fault estimates and recommendations reflect the selected serves and warn when the sample is too small.
- [ ] Confirm privacy wording and permission to store results before adding local history with deletion. Keep processing on device. Get approval for new packages, models, video downloads or paid services.

## 5. Validation

- [ ] Run the [blind validation procedure](validation/README.md) on clips and full recordings. Compare the browser with the native runner on H.264 1080p30, H.264 4K30, HEVC MOV, rotated, variable frame rate, low bitrate and 48 kHz mono audio. Record actual versus nominal timestamp use, command, runtime, detection counts, missing measurements and errors by recording.
- [ ] Check [release targets](tests/ServeLab.Validation/ValidationTargets.cs) on originals. Detection needs ≥95% recall and precision and ≤0.10 s median contact error. Near-end speed needs ≥80% within ±15%, zero errors above 30% and missing speeds counted as misses. In/fault agreement needs ≥90% and adjusted median bounce error ≤0.75 m. Use the approved label corrections. Report far-end results and 5–10 serve set medians separately.
- [x] Move the 250 ms assertion in [PhysicsFitAndSessionTests](tests/ServeLab.Core.Tests/PhysicsFitAndSessionTests.cs) to a benchmark. Keep numerical checks in the unit suite. Done 2026-12-16: `ServePhysicsFitter_SingleServeFit_Under250Ms` (`Category=Benchmark`, median of 5 after a warm-up); CI runs the unit suite with `Category!=Benchmark` and the benchmark as a non-blocking step.
- [ ] Before commercial distribution, review the ball model’s training data provenance in [THIRD_PARTY.md](THIRD_PARTY.md).
