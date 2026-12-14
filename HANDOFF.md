# Handoff: tennis serve analysis app (web, shared C#)

You are taking over a project that so far exists as physics research and prototypes. Build a product that lets recreational players open a phone video of their serves and get back, per serve and per session:

- ball speed,
- launch angle,
- spin (category plus a rough rpm),
- contact height,
- net clearance and where the ball landed,
- how high it bounced,
- their **launch-angle scatter**, and from it their likely fault rate,
- a recommendation for the speed and spin mix that gets them to 90%+ serves in.

Analysis happens **after recording**, not in real time, **on the user's device**: in the browser for the website, natively in the app. The video never leaves the device.

Read this whole file before writing code. When a decision listed under "Confirm with the owner" comes up, ask before building on it.

---

## 1. Tech stack (decided)

- **C# / .NET**, one solution, current LTS .NET (10).
- **Web first:** a **standalone Blazor WebAssembly SPA** (`dotnet new blazorwasm`) plus a Razor class library (RCL, `dotnet new razorclasslib`) holding all pages and components. Static files only; no analysis server. An API is added only if accounts are (section 9).
- **Mobile app: future wishlist** (section 7), only after the web version is validated. No MAUI project, no `maui-blazor-web` template and no MAUI workload (it installs into the shared .NET SDK) before then.

### Where code runs in the browser

C# does all analysis logic. A thin JavaScript layer does only the two jobs the browser exposes to JavaScript alone: hardware video decoding and GPU inference.

| Work | Runs as | Reason |
|---|---|---|
| Physics, fit, calibration, tracking filters, audio onsets, serve scoring, statistics (`ServeLab.Core`, `ServeLab.Pipeline`) | C# on WebAssembly, AOT-compiled (`RunAOTCompilation`) | CPU-heavy; AOT is faster than the default IL interpreter, at about 2× download size |
| Video decoding | JS: WebCodecs `VideoDecoder` + an MP4 demuxer (e.g. mp4box.js) | hardware decoder reachable only from JS |
| Audio decoding | JS: Web Audio `decodeAudioData` | browser decoder |
| Ball detector and pose model inference | JS: onnxruntime-web, WebGPU backend, WebAssembly backend as fallback | GPU reachable only from JS; the .NET ONNX Runtime package needs native libraries Blazor WebAssembly can't load |
| Parallel work (decode, inference) | Web Workers | .NET WebAssembly threading (`WasmEnableThreads`) is opt-in in .NET 10 with open runtime bugs: keep .NET single-threaded |

- JS implements only `IVideoSource`, `IAudioSource` and the inference inside `IBallDetector` / `IPoseDetector`. No analysis logic in JS.
- Interop: coarse calls (a batch of frames or one tensor per call), never per pixel or per detection.
- Rejected for the browser:
  - FFmpeg / ffmpeg.wasm: software decoding without FFmpeg's hand-written assembly, single core, LGPL/GPL (FFmpeg is used only by the test runner, section 5);
  - pure C# decoding or inference: CPU only, one core.
- Speed order for this workload: hardware decoder + GPU > native CPU, all cores > WebAssembly, several workers > WebAssembly, one core > C# without AOT.
- Browser baseline (check MDN compatibility data before release):

  | Browser | WebCodecs | WebGPU |
  |---|---|---|
  | Chrome / Edge | yes | 113+ |
  | Safari (macOS, iOS, iPadOS) | full from 26 | 26 |
  | Firefox desktop | 130+ | 141+ on Windows |
  | Firefox Android | no | no |

  Without WebGPU, inference falls back to the WebAssembly backend (measured ~25× slower single-threaded on desktop Chrome).
- **Minimum device requirements (updated after Milestone 1 speed test with `WASB-SBDT` FP32 ONNX):**
  - **Hard browser floor:** WebCodecs (`VideoDecoder`), Web Audio, Web Workers, WebAssembly SIMD, IndexedDB (`Chrome/Edge 113+`, `Safari 26+`, `Firefox desktop 130+`).
  - **Full sessions (10+ min videos):** WebGPU-capable device with ≥ 4 GB RAM (≥ 6 GB for 4K/long sessions): desktop/laptop with WebGPU, or mid-range 2022+ phone (e.g. iPhone 13+ / Safari 26, Android Snapdragon 7+ Gen 2 / 8 Gen 1+ / Tensor G2+ on Chrome 113+).
  - **Lower-end or non-WebGPU devices (e.g. Fairphone 4 class, Firefox desktop WASM fallback):** recommend **short clips** (individual serves or 1–2 min baskets of a few serves) or analysing on a desktop browser; show an upfront pre-flight advisory when WebGPU is absent or a long video is picked on a constrained device.
  - **Future levers to lower the hardware floor:** FP16 WebGPU export of `wasb_tennis.onnx`, and optional multi-threaded WASM (`COOP`/`COEP` headers) + INT8 quantization.
- **MAUI (wishlist):** .NET runs natively in `BlazorWebView`. Same interfaces, implemented with platform decoders (MediaCodec / AVFoundation) and the native ONNX Runtime.

Proposed layout (adjust if there is a good reason, and say why):

```
ServeLab.sln
  src/ServeLab.Core/        pure C# (net*), no UI, no platform APIs: physics, fitting, calibration math,
                            tracking filters, audio onset detection, statistics, fault model
  src/ServeLab.Pipeline/    orchestration of analysis stages over interfaces (IVideoSource, IAudioSource,
                            IServeDetector, IBallDetector, ICourtDetector, IPoseDetector); runs in the browser
  src/ServeLab.Shared/      RCL: all Razor pages/components (upload, results, session stats, Serve Lab, filming guide)
  src/ServeLab.Web/         standalone Blazor WebAssembly SPA, static files; wwwroot/js: WebCodecs, Web Audio and
                            onnxruntime-web interop, run in Web Workers
  validation/               README for the local video sets (section 5); serve_shot_times.csv; serve_labels_template.csv
  tests/ServeLab.Core.Tests/       unit tests incl. reference vectors
  tests/ServeLab.Validation/       .NET runner for both video sets, production-format conversions (FFmpeg, test-only), reports
  tests/ServeLab.E2E/              Playwright runs of the web build on both video sets
```

Platform-specific work goes behind interfaces in Core/Pipeline, with implementations registered by dependency injection in the web host.

---

## 2. What the research established (keep these results)

Reference implementations are in `reference/`:

- `serve_sim.py`: the validated 3D flight model.
- `serve_physics.js`: the same model in 2D as JavaScript; matches the Python to the printed digits.
- `serve_lab.html`: the interactive Serve Lab, built on `serve_physics.js`.
- `reference_vectors.json`: test values your C# port must reproduce.
- The precision scripts used for the targets in section 6.

### Physics model (port to `ServeLab.Core`)

- **Ball:** m = 0.0577 kg, r = 0.0335 m. Air ρ = 1.21 kg/m³. g = 9.81.
- **Forces:** gravity + drag + Magnus lift, using the Štěpánek (1988) coefficients:
  - S = r·ω⊥ / v
  - C_L = 1 / (2.022 + 0.981/S)
  - C_D = 0.508 + (22.053 + 4.196·S^-2.5)^-0.4
  - Lift acts along ω × v. Use full 3D, with spin as a vector: topspin, sidespin, and kick (a tilted axis).
- **Integration:** RK4, dt = 1 ms. Ignore spin decay in flight, but keep a parameter for it.
- **Court:** ITF dimensions.
  - Net 0.914 m at the centre strap, 1.07 m at the posts.
  - Baseline to net 11.885 m; net to service line 6.40 m.
  - In = ball centre lands inside the service line (conservative).
  - Net cleared = centre height ≥ net height + r.
- **Bounce:** vertical coefficient of restitution e, plus Coulomb friction μ at the contact point; the ball either slides or grips (I = 0.55 m r²). Approximate values: hard 0.75 / 0.6, clay 0.78 / 0.8, grass 0.70 / 0.45.
- **Racket → ball model (rough, used only for recommendations):**
  - ball speed = 1.40 · V · cos β (plus the tangential part)
  - tangential speed = 0.45 · V · sin β, with r·ω = tangential speed
  - V = racket-head speed, β = brush angle.
- **Serve window:** the range of launch angles that clears the net and lands in, found by bisection. Margin for error is that window in degrees.
- **Fault model:** launch-angle error is a bell curve with SD σ (aim scatter), so P(net) = Φ((θ_low − aim)/σ) and P(long) = 1 − Φ((θ_high − aim)/σ). Speed error can be added later (4% SD was used). Sideways misses are not modelled yet.

### Findings the product should reflect

- Rec players (about 2.35 m contact, about 120 km/h flat, spin under about 1800 rpm) fault mainly because the flat window is under 2° wide and they hit too low.
- Brushing up for topspin costs a few km/h and roughly doubles the margin. For example, at the same swing effort:
  - 151 km/h flat → 1.2° window;
  - 143 km/h at about 1300 rpm → 2.2° window.
- Standing further back does not increase the margin.
- Taller contact helps: 20 cm of contact height ≈ 5° of brush ≈ +6–7 percentage points in.

---

## 3. Analysis pipeline (agreed design decisions)

**Rule: prebuilt first, train only when validation proves it necessary.** The recognition parts use ready-trained models or classic image and signal processing. The measurements come from physics, not ML. No training is planned up front:

| Part | Use | Training? |
|---|---|---|
| Serve detection and cutting | Pose + audio onsets + edit cuts, confirmed by the ball tracker | No |
| Ball detection | Pretrained tennis-ball tracker (TrackNet weights, exported to ONNX) | Use serve-clip results (section 5) to identify detection problems and evaluate pretrained alternatives if needed. |
| Court lines and net | Classic line detection + known court geometry (or a pretrained court-keypoint model) | No |
| Player pose and serve timing | Off-the-shelf pose model under a permissive licence | No |
| Racket and bounce sounds | Signal processing (band-pass, onset detection, gating) | No |
| Speed, angle, spin, bounce | Physics fit using the simulator | No |
| Optional first guess for the fit | Small model trained only on simulator-generated serves | Optional; never trained on real videos |

Reserve the supplied `servelab-data` clips for validation.

Input: one uploaded tennis video from any phone or camera. Main case: 5–10 serves in a row of the same serve, to seed Serve Lab (section 4). Also: a basket of serves, a full match, or an edited highlight video, filmed from behind the server (step 10). No separate practice/match modes: one serve detector (step 3) handles all of them. Video quality baseline is 1080p30 (4K30 and 1080p60 are common upgrades); full 10+ min sessions target mid-range WebGPU phones or desktop, while lower-end/non-WebGPU devices are guided to short clips (section 1).

All steps run on the user's device (section 1): C# for logic, the JS layer for decoding and inference.

1. **Probe the file** (demuxer in the JS layer). Read resolution, rotation flag (portrait clips), codec, frame rate, real per-frame timestamps (cheap phones record at a variable frame rate), audio sample rate, and device model if the file includes it.
   - **Codec check:** `VideoDecoder.isConfigSupported`. HEVC (iPhone default) has gaps outside Apple platforms, e.g. Firefox on Windows. If unsupported, tell the user (other browser, or re-export as H.264) before any work.

   Adapt every later stage to what was uploaded:
   - **4K:** run the ball detector on full-resolution crops around the predicted ball position.
   - **1080p/720p:** run it on whole frames.
   - **Below 720p or 24 fps, or a ball under about 4 px:** warn the user and lower confidence.
2. **Decode** frames and audio.
   - **Web:** WebCodecs `VideoDecoder` (hardware) for video, Web Audio for audio, in Web Workers. No FFmpeg.
   - **MAUI (wishlist):** platform decoders (MediaCodec / AVFoundation). FFmpegKit was retired in January 2025.
   - **Memory:** stream frames through each stage; never hold the whole video (one 1080p RGBA frame ≈ 8 MB).
3. **Serve detection and cutting.** Find every serve and cut it into its own window before the expensive stages. Ball tracking and the fit then run only on those windows (roughly 5–10× less compute on long videos, which decides whether a phone browser can finish), and each serve gets its own result.
   - **First pass, whole video, low resolution, about 5 fps.** Combine into scored serve candidates:
     - pose: a person near or behind a baseline with the hitting arm above the head (toss/trophy position);
     - audio: racket-hit onsets, gated as in step 7;
     - edit cuts: frame-difference spikes (in highlight videos a point starts right after a cut).
   - **Confirm each candidate** at full resolution in a short window, with the ball tracker (step 5) and rough court lines at that frame:
     - a toss: the ball rises above the server's head and comes down;
     - then a fast ball leaving the server towards the net;
     - the server is behind the baseline.
   - **Reject:**
     - overheads/smashes (near the net, no toss);
     - tosses caught without a hit;
     - groundstrokes and volleys in rallies;
     - warm-up hits that don't start from behind the baseline.
   - **Serve window:** start when the server's motion begins after standing still, never before the most recent edit cut; end after the bounce or the return (about 1.3–2 s after contact).
   - **Serve number:** a fault followed soon by another serve from the same server and side = 2nd serve. Detect the serving end (near/far) and track it through end changes.
   - **Far-end servers** (small in back view, toss hard to see): rely more on audio and on a fast ball arriving towards the camera; lower confidence.
   - **Output per serve:** start, contact, end, server, end of court, 1st/2nd, confidence. Goes to the review step (section 4), then feeds steps 4–12.
   - **Code:** `IServeDetector` in `ServeLab.Pipeline`; candidate scoring in `ServeLab.Core`, unit-tested.
4. **Court calibration on every frame,** so it works **with or without stabilisation** and with small handheld movement.
   - **What to detect:** court line intersections (ground plane, known positions) plus the net-post tops (1.07 m) and the centre strap (0.914 m). Points both on the ground and above it give full camera calibration (focal length and pose) from a single frame. Straight court lines give lens distortion.
   - **How often:** full detection every N frames, cheap line-following in between.
   - **Stabilisation check:** if static court points jitter between frames, stabilisation is on. Then assume the phone partially corrected rolling shutter, and loosen that prior.
5. **Ball detection and tracking.**
   - **Detector:** a pretrained TrackNet-style heatmap detector (several consecutive frames in, ball heatmap out), exported to ONNX. Web: onnxruntime-web (WebGPU, WebAssembly fallback) in a Web Worker; MAUI (wishlist): native ONNX Runtime. Use it as-is first; fine-tune only per the rule above.
   - **Mask any burned-in overlays** before detection, including score boxes, logos, and blurred areas.
   - **Motion blur:** treat each blur streak's middle as the ball's position and its direction as the direction of travel. Do not depend on streak length, because exposure time is unknown.
   - **Tracking:** a Kalman filter or similar.
   - **Two passes** (allowed because this is offline): a rough detection first, then a precise one around where the physics predicts the ball.
6. **Player pose:** server foot position on the court, contact frame, and racket region. Use a pose model under a permissive licence (check: some popular YOLO releases are AGPL), exported to ONNX and run like the ball detector. Runs inside each serve window from step 3.
7. **Timing: frames first, sound only if it checks out.**
   - **From frames:** the last toss frame and the first frame after the hit bracket the contact moment. Fitting the post-contact path backwards narrows it further.
   - **Search the audio only inside that bracket** for the racket "pop" (band-pass plus onset detection). Accept it only if all of these hold:
     - exactly one clear spike;
     - signal-to-noise ratio above a threshold;
     - inside the frame bracket;
     - consistent with the session's other serves.
   - **Correct for speed of sound,** using the camera-to-event distance from calibration: 15 m ≈ 44 ms, more than a 30 fps frame.
   - **Correct for the sound/picture offset:** estimate it once per video from the serves where frames and sound agree best.
   - **Bounce sound:** handle the same way. Hit-to-bounce time is the biggest accuracy gain for the back view.
   - **If the checks fail:** fall back to frames only (contact time becomes a fitted parameter) and lower the confidence. Phone noise suppression and automatic gain control can blunt transients; expect failures.
8. **Rolling shutter:** model row read-out time as one extra fit parameter, starting from a per-phone-model value when known, otherwise a typical one.
9. **Physics-constrained fit, per serve.**
   - **Unknowns:** contact position (prior from pose/feet), contact height, speed, elevation, azimuth, spin vector (topspin + sidespin), contact time offset, and nuisance parameters.
   - **Data:** 2D ball positions in every frame, the bounce point (on the ground plane, so very precise), and the audio times when accepted.
   - **Method:** minimise reprojection error with Levenberg–Marquardt, a robust loss, and the RK4 model.
   - **Uncertainty:** from the Jacobian, with model uncertainty added. Lift coefficient ±10–20% dominates the spin error.
   - **Session-level calibration:** estimate the sound/picture offset, the read-out time, and optionally a lift-coefficient scale from all serves in the video together.
   - **Initial guess:** optionally a small ML model trained on simulator-generated synthetic serves, mapping 2D track → parameters. The physics fit stays the final answer: summary-feature or ML-only estimates were measured to be 2–6× worse.
10. **Camera view: from behind the server (v1).** The filming guide (section 4) asks for this setup:
    - **Position:** behind the server, about 6 m behind the baseline, slightly off-centre: no occlusion at contact, and sideways movement helps judge distance. Owner decision, 13 Dec 2026: a minimum distance instead of close placement. Every validated recording calibrates to 5.9–6.7 m behind the baseline (CalTennis N_2 and N_3 6.4 m; practice 6.1, rec-match 5.9–6.2, d1-match 6.7 m); nothing closer was tested, and the court detector treats a camera nearer than 4.5 m as suspicious. A calibrated camera nearer than 4.5 m gets a warning after analysis. The 1–4 m figures in section 6 are simulated precision, not validated.
    - **Height:** tripod at 1.2–3 m (stand, balcony or fence mount for the upper end). Owner decision, 14 Dec 2026: valid from 1.2 m. Validated footage spans 1.5–2.9 m; 1.2 m rests on the section 6 simulation (±5.5 vs ±5.3 km/h at 1.5 m, 4 m back). The quality score flags a calibrated camera below 1.2 m or above 3.8 m. Above about 3.5 m launch-angle error grows again (section 6).
    - **Orientation:** landscape preferred; portrait measured under a gate (below). Orientation is detected from the stored size and rotation (`VideoMetadata.IsPortrait`, `DisplayWidth`, `DisplayHeight`, 14 Dec 2026). Size-scaled thresholds (disputed-camera check, quality score, bounce rebound) use the display size, so a phone's sideways-stored portrait file and an upright one get the same thresholds. Portrait check of 14 Dec 2026 on practice serves 05 and 13 (impact km/h; landscape 164.9 / 155.0):

      | Portrait framing | Serve 05 | Serve 13 | Fitted focal (true ~1013 px) |
      |---|---|---|---|
      | 720-wide crop at x 220, padded to 720×1280 | none | none | no calibration |
      | 720-wide crop at x 280, padded to 720×1280 | 190.2, fault/long | 59.3, fault/short | 384 px = 0.30 × long side (solver floor) |
      | 404×720 crop | no serve found | 161.0, fault/long | 292 px |

      From 6 m back a portrait frame spans about 4.4 m at the near baseline, so the near corners and near sidelines are out of view; the near corners need about 15 m. Focal bounds scale with the long image side (`HomographySolver.FocalScalePx`, unchanged for landscape). Portrait gate (owner decision 14 Dec 2026, `ServeAnalysisPipeline.PortraitNotMeasuredReason`): a portrait serve is measured only when (1) the court calibration's focal length is at least 0.58 × the long image side (`MinPortraitFocalToLongSide`) and (2) tracked flight covers at least half the contact-to-bounce time, or a bounce is tracked (`MinPortraitFlightFraction` = 0.5, `TrackedFlightFraction`). The half-flight floor accepts the 50% row of the truncation table below. A withheld serve gets a NotMeasuredReason and stays out of session stats and the lab seed.
      Manual court calibration (14 Dec 2026, `ManualCourtCalibration`, `CourtCalibrator.razor`, `FixedCourtSequenceDetector`): after any analysis the upload offers "Calibrate it by hand". The player picks one of 19 landmarks (16 ground line points, net strap, two net-post tops; a top-view map shows where each is), taps it on a frame, and fits. Needs at least four ground points spanning width and depth, one net point, and one more point inside the others. Every point inside the span of the remaining ground points is predicted from a fit without it (leave-one-out); accepted when fit RMS ≤ 4 px and worst check ≤ 8 px per 1280 px of the long side, focal ≥ 0.45 × long side, camera behind the near baseline. The fitted court is drawn over the frame before "Use this court and analyse again"; the camera applies to every frame (one stationary view; a pan, zoom or cut makes it wrong) and is cleared when another file is picked. Browser check (`ManualCourtCalibrationE2ETests`, x 280 portrait crop of practice 05, the handoff's seven taps): automatic analysis withheld, fit 1.0-1.1 px with worst check 3.3-3.9 px, reanalysis 157.2-157.4 km/h against 164.9 km/h in landscape. On the crops above every wrong number is now withheld; no crop passes the calibration rule, so the flight rule is not yet exercised on portrait footage. A five-landmark manual calibration recovered 161.3 / 152.4 km/h on the x 280 crop (`serve-app-handoff/SERVE_LAB_HANDOFF.md`).
    - **Underarm serves** (owner decision 14 Dec 2026): contact height from 0.30 m (`PhysicsConstants.MinContactHeightM`) in the fitter bound and prior, the Serve Lab slider, the video seed and session recommendations (were 1.5-1.8 m). The pose estimator accepts a ball contact below 1.65 m only when no wrist near contact is more than 0.35 m above it. Pose contact below 1.65 m adds three upward-launch fitter seeds (`UnderarmContactHeightM`). Synthetic check: 0.9 m contact, 90 km/h, 9° up, recovered 0.92 m and 89.6 km/h with or without a bounce time; a 6° launch from 0.9 m clips the net and does not fit (3.4 px). Stage 4 unchanged in aggregate; serve-055 (net, already called long) moved 174.9 → 178.4 km/h. Serve detection has not been checked on underarm footage (no toss).
    - **Bounce must be in view.** Flight truncation check of 14 Dec 2026 (`FlightTruncationValidationTests`, 72 near-end serves, each flight cut and every visual bounce cue removed, then refit; 5 of the 72 had an accepted audio bounce, and keeping or dropping it gave identical results):

      | Flight kept | Flight points (median) | Speed ±15% | Errors >30% | In/fault | Landing median (adj) |
      |---|---|---|---|---|---|
      | All, bounce cues kept (baseline) | 20 | 57/70 | 0 | 67/72 | 0.60 m |
      | All, no bounce cues | 20 | 40/70 | 2 | 39/70 | 1.44 m |
      | 50% of contact-to-bounce time | 9 | 34/70 | 9 | 44/71 | 1.91 m |
      | To the net | 11 | 29/70 | 9 | 30/57 | 3.32 m |
      | 30% | 4 | 11/70 | 29 | 15/54 | 6.06 m |

      The fitted path to the known court plane does not replace an observed bounce: without bounce cues in/fault is near chance. "To the net" measured 57/72 against 71/72 at 50%; we do not know why. In a portrait frame from 6 m and 1.5 m the contact-to-bounce flight stays inside the WASB first pass (middle 720 of 1280 rows, about ±20°); the toss apex is at the edge.
    - **Tripod:** a steady camera. Handheld video is still analysed (step 4) with lower confidence.
    - **Optional extras:** the ball's shadow on sunny days, the ball's size in pixels, and net-tape crossing.
    - **Side-on view:** not requested, supported or validated in v1 (no test data). Its precision is in section 6 for a later version.
11. **Session statistics.**
    - Per serve: the numbers plus error bars.
    - Means and SDs by serve type (first/second, clustered by speed and spin).
    - **True launch-angle scatter:** σ_true² = σ_observed² − mean(σ_measurement²). Needs about 25–55 serves for ±0.2°; show a confidence interval.
    - Landing map, in/out, net faults.
    - Feed σ_true into the fault model and recommend a speed and spin mix, respecting the player's observed maximum spin.
12. **Quality score per upload:** built from resolution, fps, ball pixel size, tracking coverage, calibration residual, audio status and camera view.
    - **Low quality:** show spin as a category (flat / medium / heavy), not rpm.
    - **Always:** say what limited the result and how to film better.

---

## 4. Product surface (shared RCL)

- **Video flow** (the user picks a video; nothing is uploaded):
  - **filming guide** with a diagram, shown before the user picks a video. It asks for:
    - 5–10 serves in a row, all the same serve (same type, aiming at the same target), for the Serve Lab starting values (owner decision, 10 Dec 2026);
    - camera behind the server, about 6 m behind the baseline, slightly off-centre (step 10);
    - a tripod at 1.2–3 m;
    - the phone held sideways (landscape);
    - the server, the near court and the far service boxes in frame (section 3, step 10);
  - **audio is optional and crash-safe** (14 Dec 2026, Safari on iPhone: "AudioDecoder is not configured", then "A problem repeatedly occurred" after a whole-file fallback): WebCodecs audio first (reads capped at 512 samples and 2 MB of file per span); on failure, AAC-LC frames wrapped as ADTS in 20 s pieces and decoded with Web Audio, start-aligned by presentation time; whole-file Web Audio only for files ≤ 25 MB; otherwise no audio and the status says timing uses the video only. Each analysis stage leaves a localStorage breadcrumb; a crumb under 30 min old at the next analysis means the tab was killed: an audio-stage crumb sets `servelab.audioMode=off`, any other sets `servelab.cpuModels=1` (WASM models until `?backend=webgpu`). Browser checks: `AudioFallbackE2ETests` (WebCodecs 174.7 km/h, AAC pieces 174.7 km/h with 0 ms offset, no audio 148.1 km/h), `CrashRecoveryE2ETests`. Not verified on an iPhone; Safari's ADTS decode may add priming per piece, which would delay later pieces by up to ~46 ms.
  - **downloads and memory on phones** (15 Dec 2026, Safari on iPhone SE: "Load failed" = a dropped fetch):
    - boot files (index.html `loadBootResource`) and model files (worker): 3 tries, 1 s and 3 s apart; a failed boot shows "The download stopped ... reload the page";
    - an analysis that still fails with "could not be downloaded" retries once on a new worker (ORT's own WebAssembly fetch cannot be retried inside a worker);
    - phones and tablets (UA, or a Mac with touch points) analyse at most 30 fps: the worker keeps every k-th frame (k = round(fps / 30)) and reports that rate, so every stage sees a 30 fps video; status notes "analysed at 29 fps". Override: `?fps=0|30|60` or localStorage `servelab.maxFps`;
    - phones and tablets run the models on the CPU (`isPhoneOrTablet`; `?backend=webgpu` overrides): on iPhone SE the first analysis on WebGPU crashed the tab and the CPU run after it worked (15 Dec 2026). WebKit, the 77 s 1080p60 iPhone video at 29 fps: GPU 13 serves in 195 s, peak 2.84 GB; CPU 13 serves in 1394 s, peak 1.69 GB (mostly 0.9-1.3 GB);
    - multi-threaded CPU models: `coi-sw.js` (service worker) adds COOP/COEP/CORP to same-origin responses, since GitHub Pages sends none; index.html registers it and reloads once (sessionStorage `servelab.coiReload`); without it the app starts single-threaded. Worker: `numThreads = min(4, hardwareConcurrency)` when `crossOriginIsolated`, else 1. WASB on the CPU in WebKit (Mac): 1760 / 892 / 455 ms per run on 1 / 2 / 4 threads, memory 473 / 483 / 488 MB. iPhone 17e: A19, 6 cores (2 performance, 4 efficiency). Playwright routes miss requests the service worker answers: download-drop tests block service workers;
    - CPU models (`servelab.cpuModels=1`, `?backend=wasm`) load `ort.wasm.min.mjs` (15 MB WebAssembly) in place of the WebGPU bundle's 28 MB asyncify build: same speed, about 240 MB less in WebKit (WASB 1.13 s per run either way, Mac, one thread). The device check skips the GPU test in CPU mode and releases its CPU WASB copy in GPU mode;
    - WebKit WebGPU (Playwright WebKit, Mac): about 0.9 GB idle with ORT, about 1.9 GB (pose) and 2.2 GB (WASB) after a few hundred runs, both sessions about 2.4 GB. No change from ORT `storageBufferCacheMode` lazyRelease/simple (disabled breaks MoveNet's Resize), graph capture, GPU-resident input/output, session release, or forced garbage collection. On iPhone WebGPU memory may sit in the GPU process rather than the tab: not measured;
    - checks: `LoadRetryE2ETests` (dropped dotnet.native.wasm, WASB and MoveNet downloads; a model that never downloads gives 6 tries and a clear status; 59 fps clip at 29 fps measures 1 serve; an iPhone user agent loads only `ort.wasm.min.mjs` and its WebAssembly).
  - "check my clip" pre-flight: the codec decodes in this browser, device capability check (if WebGPU is unavailable or the device is slow, advise short clips of a few serves or a desktop browser before processing a long video), the camera is behind the server, the court is found, the ball is visible, the serve is fully in frame;
  - **serve review** after detection (section 3, step 3), before analysis:
    - detected serves as thumbnails on a timeline, low-confidence ones pre-flagged;
    - the user deletes a false serve, adds a missed one (click near the hit), or nudges start/end;
    - analysis runs only after review;
  - progress display with time remaining; warn that the tab must stay open and in front (mobile browsers can pause background tabs).
- **Results per serve:** the 3D/side-view replay with the fitted path, plus the numbers with error bars.
- **Session page:** scatter, fault-rate estimate, recommendation, and history across sessions.
- **Serve Lab:** port `reference/serve_lab.html` to Razor components backed by `ServeLab.Core`, so the interactive tool and the analysis share one physics engine. Features to keep:
  - landing-depth target;
  - bounce height/position;
  - receiver timing;
  - net / in / long odds from aim scatter;
  - standing-back chart;
  - pinned comparisons;
  - presets;
  - reset.

  **After an upload** of 5–10 serves of the same serve, Serve Lab opens with the user's measured values, all editable. Purpose: put the player in the right speed range (for example 80–100, 100–120 or 170–200 km/h), not an exact reading. Use medians, after dropping serves the user removed in serve review and serves whose speed is more than 30% from the median of the others:

  | Control | Starting value |
  |---|---|
  | Ball speed | median |
  | Spin | median topspin component (lab is 2D, sidespin dropped); marked rough on low-quality uploads (section 3, step 12) |
  | Contact height | median |
  | Target (landing depth inside the service line) | median over serves that cleared the net |
  | Aim scatter | σ_true (section 3, step 11); with 5–10 serves always marked uncertain (needs about 25 or more) |

  - Values per serve type (section 3, step 11), switchable.
  - Other controls: Serve Lab defaults.
  - Reset: back to the measured values.
- **Units:** km/h and mph.
- **Privacy** (users are often in Switzerland/EU, so FADP/GDPR applies, and clips may contain minors):
  - videos are analysed on the device and never uploaded; say so on the screen where the user picks the video;
  - results stored in the browser (IndexedDB) until accounts exist; the user can delete them;
  - if accounts are added: consent, short retention by default, delete on request;
  - never use videos or results for training without explicit opt-in.

---

## 5. Validation

Two local video sets, plus code-level physics tests. Both sets live outside Git in `serve-app-handoff/servelab-data/serve-benchmark/`, next to `Source`; paths and procedures: [validation/README.md](validation/README.md). Internal testing only: never commit, publish or train on the videos.

| Set | Folder | Content | Answers |
|---|---|---|---|
| Serve clips | `clips_blurred/` | 89 clips, one serve each, 2.0–3.5 s: rec-match 25, practice 55, d1-match 9 | `serve_index.csv` (next to the clips) |
| Full videos | `full_videos/` | 3 edited videos (2:15–3:50) containing the same 89 serves plus 154 other shots | `validation/serve_shot_times.csv` (in Git) |

- Format of both sets: H.264 High, 1280×720, 30 fps (rec-match, d1-match) or 59 fps (practice); AAC 44.1 kHz stereo.
- Camera: back view, matching v1 (section 3, step 10): practice low behind the server, rec-match behind the baseline at fence height, d1-match elevated. Exact camera heights are unknown.
- Overlay: the shot card and mini court (top right) are blurred; the score box (top left) and logo (bottom right) are visible: mask them.
- Answers come from another app's on-screen overlay, not radar: report agreement, not accuracy. Two speeds are flagged as doubtful in the index notes.
- Owner's own recordings (radar or raw unedited footage) are the next, harder set: ask for them, label with `validation/serve_labels_template.csv`.

### What each set validates

| Section 3 step | Serve clips | Full videos | Compared with |
|---|---|---|---|
| 1–2 Probe, decode | all 89 | all 3 | every file decodes; frame timestamps increase |
| 3 Serve detection and cutting | exactly one serve per clip | main test | `serve_shot_times.csv`: contact time, window, shot type, server end, 1st/2nd |
| 4 Court calibration | yes | yes | calibration residual (no reference values) |
| 5 Ball detection and tracking | yes | inside detected windows | tracking coverage; indirectly through speed and bounce |
| 6 Pose, 7 Timing | yes | yes | contact time (`contact_s − clip_start_s` in the index) |
| 9 Fit: speed | yes | end-to-end | `speed_kmh` |
| 9 Fit: bounce position, in/fault | yes | end-to-end | `bounce_from_net_m`, `bounce_from_centre_m`, `result` |
| 9 Fit: launch angle, spin, contact height | reported | reported | no reference values; no target |
| 11 Session statistics, 12 Quality score | per recording group | per video | consistency between the two sets |

### Serve clips: measurement

- Run blind: neutral IDs, index kept out of the pipeline until scoring (procedure in validation/README.md).
- Report how many serves were processed and how many have a usable reference for each metric; tracking coverage and failures by recording group.
- Starting targets:
  - speed, release target (owner decision, 10 Dec 2026): within ±15% of the index for at least 80% of serves with a usable reference, and no serve off by more than 30%. Purpose: place a player in a speed range (80–100, 100–120, pro 170–200 km/h);
  - speed, goal: within ±8 km/h for at least 80% (needed for the speed/spin recommendations; revisit after the radar check in the label audit);
  - serves the fit gives no speed count as misses, not as excluded; a fitted net impact is compared on its net-impact speed (owner decision, 11 Dec 2026);
  - targets cover near-end serves; far-end serves are reported without a target;
  - references: `serve_index.csv` plus the owner-approved label-audit overlay `servelab-data/label-audit/corrections.csv` (per-clip visual contact times, single-clip fixes, two missing full-video serves);
  - report, without a target yet, the Serve Lab seeding case: consecutive serves by one server from one recording in sets of 5–10, set median speed vs set median reference;
  - at least 90% in/fault agreement;
  - median bounce-position difference at most 0.75 m on serves with an indexed bounce (owner decision, 11 Dec 2026: bounce feeds landing scatter and Serve Lab seeding, not close line calls). Practice reference depths are moved 0.45 m toward the net and practice net faults set to 0.00 m (label audit: practice labels read 0.45 m too deep); report each set's median landing point against the reference, without a target.

### Full videos: slicing into serves, then end-to-end

- Detection (step 3) on each whole video. Match: detected contact within ±0.3 s of a listed serve.
- Metrics:
  - serve recall and precision;
  - contact-time error;
  - share of detected windows containing the full hit and the bounce;
  - false positives by shot type (81 backhands, 69 forehands, 3 overheads, 1 lob; their times are approximate, card time − 0.1 s);
  - server end and 1st/2nd agreement on the 34 match serves (practice has no 1st/2nd labels).
- Starting targets: recall ≥ 95%, precision ≥ 95%, median contact error ≤ 0.1 s.
- End-to-end: run steps 4–12 on the detected windows, join to `serve_index.csv` through `clip_id` (`svNNN` = data row NNN of the index; both files use the full-video timeline for `contact_s`), and compare with the serve-clip results for the same serve. Slicing must not cost accuracy: same targets as the serve clips.
- Far-end serves (16: rec-match 14, d1-match 2) reported separately.
- The videos are edited with little dead time between points, so they are easier than raw footage.

| Video | Length, format | Serves (far end) | Other shots |
|---|---|---|---|
| rec-match | 3:50, 720p30, 4.5-level match highlights | 25 (14) | 109 |
| practice | 3:40, 720p59, one player serving | 55 (0) | 0 |
| d1-match | 2:15, 720p30, D1 match highlights at night | 9 (2) | 45 |

### Production formats

Tests convert both sets into the formats phones produce, then run the same checks on the converted copies. Conversion uses FFmpeg inside the test runner only; it never ships. Converted copies go outside Git (`servelab-data/converted/<preset>/`), cached by source file hash and preset.

| Preset | Conversion | Exercises |
|---|---|---|
| `h264-1080p30` | upscale to 1920×1080, H.264, AAC 48 kHz, MP4 | low-end baseline phone (section 3) |
| `h264-4k30` | upscale to 3840×2160 | 4K crop path (step 1) |
| `hevc-1080p-mov` | HEVC (`hvc1`), MOV container | iPhone default; codec check (step 1) where the browser lacks HEVC |
| `rotated` | pixels stored rotated 90° with a rotation flag that restores the view | rotation handling (step 1) |
| `vfr` | jittered and dropped frame timestamps | real per-frame timestamps, not nominal fps (step 1) |
| `low-bitrate` | heavy compression | robustness of detection and tracking |
| `audio-48k-mono` | AAC 48 kHz mono | audio decoding and timing (step 7) |

- Keep the source frame rate: 30 fps and 59 fps already cover the 30/60 fps paths; retiming would distort the fit.
- Upscaling adds pixels, not detail. Converted copies test format handling and consistency; accuracy targets apply to the originals (720p, below the 1080p baseline of section 6).
- Pass: each copy decodes, or shows the step 1 codec message where the browser lacks the codec; the same serves are detected; each measurement agrees with the original's result within its error bars.

### How the tests run

| Level | Decoding and inference | Use |
|---|---|---|
| .NET runner (`tests/ServeLab.Validation`) | test-only FFmpeg `IVideoSource`; native ONNX Runtime | fast iteration over both sets and all presets |
| Browser end-to-end (`tests/ServeLab.E2E`) | Playwright driving the web build: WebCodecs, onnxruntime-web | the production path; both sets, all presets; results must match the .NET runner |

- Browsers: Chromium first; add WebKit and Firefox where Playwright's builds support WebCodecs.

### Core physics tests

Keep the C# reference-vector tests as a code-level check. Reproduce the serve windows, landing points, flight times, bounce peaks, and receiver heights in `reference/reference_vectors.json` to within small tolerances. Test the bounce, window solver, fault model, and calibration math.

---

## 6. Accuracy targets (best case from precision analysis; real results will be somewhat worse)

From `reference/fps30.py`, `camera_views.py` and `video_precision.py`. For a 30 fps, 1080p phone with good tracking (±2–4 px):

| View | Speed | Launch angle | Spin |
|---|---|---|---|
| Side-on (not in v1) | ±0.5–1 km/h | ±0.2–0.4° | ±120–230 rpm |
| Back, 1–4 m behind baseline, with hit-to-bounce sound time | ±1.3–4 km/h | ±0.2–0.4° | ±200–340 rpm |
| Back, frames only | ±2–7 km/h | ±0.3–0.6° | ±290–770 rpm |

Back-view camera height, from `reference/camera_heights.py` (frames only, ±3 px, brushed 100 km/h 1800 rpm serve, camera 0.8 m off-centre):

| Height | 1 m behind: speed / angle / spin | 4 m behind: speed / angle / spin |
|---|---|---|
| 1.2 m | ±2.8 km/h / ±0.41° / ±424 rpm | ±5.5 km/h / ±0.55° / ±635 rpm |
| 1.5 m | ±2.9 km/h / ±0.37° / ±390 rpm | ±5.3 km/h / ±0.46° / ±565 rpm |
| 1.7 m | ±2.9 km/h / ±0.34° / ±360 rpm | ±5.1 km/h / ±0.42° / ±516 rpm |
| 2.5 m | ±2.6 km/h / ±0.29° / ±239 rpm | ±4.2 km/h / ±0.44° / ±356 rpm |
| 3.5 m | ±2.1 km/h / ±0.38° / ±223 rpm | ±3.4 km/h / ±0.50° / ±296 rpm |
| 5.0 m | ±1.8 km/h / ±0.47° / ±265 rpm | ±3.0 km/h / ±0.58° / ±292 rpm |

A flat 120 km/h serve follows the same pattern. The model does not check whether the ball stays in frame or is hidden by the server.

Add about ±200–300 rpm of model uncertainty to spin unless the lift coefficient has been calibrated. The scatter is usable whenever per-serve angle error is well below about 1°.

---

## 7. Milestones

1. **Web solution skeleton, validation TDD harness, browser speed test, Core physics port, and Serve Lab** (no MAUI):
   - **Solution skeleton + pipeline contracts:** all 7 projects from section 1 (`ServeLab.Core`, `ServeLab.Pipeline`, `ServeLab.Shared`, `ServeLab.Web`, `ServeLab.Core.Tests`, `ServeLab.Validation`, `ServeLab.E2E`), pipeline interfaces (`IVideoSource`, `IAudioSource`, `IServeDetector`, `IBallDetector`, `ICourtDetector`, `IPoseDetector`) and a stub pipeline, with `RunAOTCompilation=true` in Release for `ServeLab.Web`.
   - **Validation and benchmark harness ahead of the pipeline (`ServeLab.Validation`, TDD):** moved forward from milestone 2 so video-splitting and per-serve measurement targets from section 5 are fixed in code before CV/ML work begins: blind dataset verification, neutral-ID staging outside Git, FFmpeg 7-preset converter cached outside Git (`servelab-data/converted/<preset>/`), full-video serve-splitting and clip-measurement scorers with section 5 target thresholds, scorer self-tests, and a red-baseline run against the stub pipeline.
   - **Browser speed test:** decode a 1080p30 clip (reusing the `h264-1080p30` preset) with WebCodecs and run the approved ball detector (`nttcom/WASB-SBDT` MIT, exported to `wasb_tennis.onnx`) through onnxruntime-web, with WebGPU and WebAssembly backends. Desktop Chrome baseline measured on Apple M4 Pro (Chrome 158): decode `1.19 ms/frame`, WebGPU `14.74 ms/frame` (`32–61 s` estimated for 10-min video after serve detection), 1-thread WASM `372.90 ms/frame` (`11–22 min` estimated), AOT C# simulation `0.626 ms/serve`, window bisection `13.860 ms/window`. Real phone runs are deferred; minimum requirements updated in section 1 (mid-range WebGPU phone for full sessions, short clips recommended for lower-end/non-WebGPU devices).
   - **Core physics port:** port `reference/serve_sim.py` into `ServeLab.Core`, pass all 7 `reference/reference_vectors.json` cases, and time one full serve simulation and one window bisection in AOT-compiled C# (full physics fit timed in milestone 3).
   - **Serve Lab:** port `reference/serve_lab.html` into `ServeLab.Shared` hosted in `ServeLab.Web` backed by `ServeLab.Core`, verified against `reference/serve_lab.html` via `ServeLab.E2E`.
2. **Validation runner integration:** wire the test-only FFmpeg `IVideoSource` and native ONNX Runtime runners into `ServeLab.Validation` across both video sets and all 7 production-format presets (harness, neutral IDs, converter, and scorers already built in milestone 1).
3. **Video analysis pipeline:**
   - probe/decode;
   - serve detection and cutting, plus the serve review timeline in the web UI;
   - court calibration;
   - pretrained ball detector (ONNX, onnxruntime-web);
   - pose;
   - audio gating;
   - the fit (and AOT timing of one full physics fit).

   Status (11 Dec 2026): done and merged to main. Near-end release targets met on clips and full videos: speed within ±15% 57/70 and 58/70, none over 30%, in/fault 67/72 and 65/72, median bounce 0.60 m and 0.56 m; detection TP 72, FP 2, FN 0. One full physics fit in Release AOT (Chrome, Apple M4 Pro): 37.8 ms/fit (495 ms in the Debug interpreter). CalTennis (CC BY-NC 4.0, internal validation and demo only, outside Git): 30 fps copy vs 60 fps on 24 paired serves, median per-serve speed difference 2–3%, set median shift under 2 km/h.

   Run the full-video detection test first, as soon as detection produces serve windows. Run the serve clips, then the full videos end-to-end, as soon as the pipeline produces speeds and bounce points. Use the results to identify where tracking or the fit needs improvement.
4. **Web video flow,** results, session stats, quality score, privacy basics; extend `ServeLab.E2E` (Playwright, created in milestone 1) to run both video sets and all presets end-to-end in the browser.
### Future wishlist (only after the web version is validated)

Validated = milestone 4 done and the section 5 targets met on both video sets and all presets, including the owner's phone runs.

- **Mobile app:** .NET MAUI Blazor Hybrid (`BlazorWebView`) hosting the same RCL, analysing on the device with platform decoders (MediaCodec / AVFoundation) and the native ONNX Runtime behind the same interfaces. The owner originally asked for "Xamarin with Blazor WebView"; Xamarin reached end of support in May 2024 and .NET MAUI is its successor.
  - Ask the owner first: target platforms (Android first?).
  - Validate on a real device with the serve clips before release.

---

## 8. Working rules

- Keep `ServeLab.Core` free of UI and platform dependencies, deterministic, and fully unit-tested.
- Physics changes must keep the reference vectors passing, or update them with a written reason.
- C# for all analysis logic; JavaScript only for decoding and model inference, behind the section 1 interfaces.
- Check the licence of every model and package before adopting it (AGPL/GPL vs commercial use); list them in `THIRD_PARTY.md`.
- Base reported video results on the section 5 sets and name the reference (`serve_index.csv`, `serve_shot_times.csv`).
- Ask the owner before:
  - moving any processing off the device;
  - adding paid services;
  - collecting or storing user data;
  - any step needing video downloads.

## 9. Confirm with the owner early

Decided: analysis runs on the device (browser or app); the web host is a standalone Blazor WebAssembly SPA on static hosting (section 1).

1. **If the speed test (milestone 1) is too slow on phones:** smaller or lower-resolution models, a desktop-only web version, or a server worker as fallback.
2. **Accounts and storage:** history beyond one browser requires sign-in and an API.
