# Handoff: tennis serve analysis app (web + mobile, shared C#)

You are taking over a project that so far exists as physics research and prototypes. Build a product that lets recreational players upload a phone video of their serves and get back, per serve and per session:

- ball speed,
- launch angle,
- spin (category plus a rough rpm),
- contact height,
- net clearance and where the ball landed,
- how high it bounced,
- their **launch-angle scatter**, and from it their likely fault rate,
- a recommendation for the speed and spin mix that gets them to 90%+ serves in.

Analysis happens **after recording**, not in real time.

Read this whole file before writing code. When a decision listed under "Confirm with the owner" comes up, ask before building on it.

---

## 1. Tech stack (decided)

- **C# / .NET**, one solution, with the code shared between:
  - a **web SPA** (Blazor), and
  - a **mobile/desktop app**: **.NET MAUI Blazor Hybrid** (`BlazorWebView`).
- The owner originally asked for "Xamarin with Blazor WebView". Xamarin reached end of support in May 2024, and BlazorWebView is the .NET MAUI successor of that idea. Use .NET MAUI, and tell the owner in one line in your first message.
- Start from Microsoft's template, `dotnet new maui-blazor-web` (".NET MAUI Blazor Hybrid and Web App"). It creates a MAUI app, a Blazor Web App and a shared Razor class library (RCL). Use the current LTS .NET.

Proposed layout (adjust if there is a good reason, and say why):

```
ServeLab.sln
  src/ServeLab.Core/        pure C# (net*), no UI, no platform APIs: physics, fitting, calibration math,
                            tracking filters, audio onset detection, statistics, fault model
  src/ServeLab.Pipeline/    orchestration of analysis stages over interfaces (IVideoSource, IAudioSource,
                            IBallDetector, ICourtDetector, IPoseDetector); runs on server and, later, on device
  src/ServeLab.Shared/      RCL: all Razor pages/components (upload, results, session stats, Serve Lab, filming guide)
  src/ServeLab.Web/         Blazor Web App (SPA) + ASP.NET Core API + background analysis worker
  src/ServeLab.Maui/        MAUI Blazor Hybrid app hosting the same RCL
  tools/                    Python allowed here ONLY for model training/export (ONNX) and synthetic-data generation
  tools/ServeLab.ClipFetcher/  ALREADY PROVIDED (net10.0, builds, tested): downloads validation clips from
                            validation/manifest.csv to a folder outside the repo, with licence gating
                            and ffprobe metadata (resolution, rotation, fps, variable-frame-rate check)
  validation/               ALREADY PROVIDED: manifest.csv (53 sources: 25 tier A, 21 tier B, 7 tier D),
                            serve_labels_template.csv, README.md
  tests/ServeLab.Core.Tests/       unit tests incl. reference vectors
  tests/ServeLab.Validation/       synthetic + real-clip benchmark runner, produces a report
```

Add `tools/ServeLab.ClipFetcher` to the solution and add the data folder (`servelab-data/`) and `*.mp4`, `*.mov`, `*.webm` to `.gitignore`.

Platform-specific work goes behind interfaces in Core/Pipeline, with implementations registered by dependency injection in Web and MAUI. That's the pattern the template already demonstrates.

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
| Ball detection | Pretrained tennis-ball tracker (TrackNet weights, exported to ONNX) | Only if the serve benchmark or the owner's clips show it misses balls on phone footage. Then fine-tune on a few hundred labelled frames from licensed clips or the owner's recordings. |
| Court lines and net | Classic line detection + known court geometry (or a pretrained court-keypoint model) | No |
| Player pose and serve timing | Off-the-shelf pose model under a permissive licence | No |
| Racket and bounce sounds | Signal processing (band-pass, onset detection, gating) | No |
| Speed, angle, spin, bounce | Physics fit using the simulator | No |
| Optional first guess for the fit | Small model trained only on simulator-generated serves | Optional; never trained on real videos |

Never train or fine-tune on the serve benchmark clips (section 5). They are for measuring only.

Input: one uploaded video with many serves, from any phone. The low-end baseline is a 30 fps, 1080p phone (Fairphone 4 class); 4K30 and 1080p60 are common upgrades.

1. **Probe the file.** Read resolution, rotation flag (portrait clips), codec, frame rate, real per-frame timestamps (cheap phones record at a variable frame rate), audio sample rate, and device model if the file includes it. Adapt every later stage to what was uploaded:
   - **4K:** run the ball detector on full-resolution crops around the predicted ball position.
   - **1080p/720p:** run it on whole frames.
   - **Below 720p or 24 fps, or a ball under about 4 px:** warn the user and lower confidence.
2. **Decode** frames and audio.
   - **Server:** FFmpeg via a maintained .NET binding (e.g. FFmpeg.AutoGen or FFMediaToolkit). Check the LGPL/GPL implications.
   - **MAUI on-device:** later. FFmpegKit was retired in January 2025, so use platform decoders (MediaCodec / AVFoundation) or a maintained binding.
3. **Court calibration on every frame,** so it works **with or without stabilisation** and with small handheld movement.
   - **What to detect:** court line intersections (ground plane, known positions) plus the net-post tops (1.07 m) and the centre strap (0.914 m). Points both on the ground and above it give full camera calibration (focal length and pose) from a single frame. Straight court lines give lens distortion.
   - **How often:** full detection every N frames, cheap line-following in between.
   - **Stabilisation check:** if static court points jitter between frames, stabilisation is on. Then assume the phone partially corrected rolling shutter, and loosen that prior.
4. **Ball detection and tracking.**
   - **Detector:** a pretrained TrackNet-style heatmap detector (several consecutive frames in, ball heatmap out), exported to ONNX and run with ONNX Runtime. Use it as-is first; fine-tune only per the rule above.
   - **Mask burned-in overlays** before detection: score boxes, logos and blurred blocks (the benchmark clips have all three).
   - **Motion blur:** treat each blur streak's middle as the ball's position and its direction as the direction of travel. Do not depend on streak length, because exposure time is unknown.
   - **Tracking:** a Kalman filter or similar.
   - **Two passes** (allowed because this is offline): a rough detection first, then a precise one around where the physics predicts the ball.
5. **Player pose:** server foot position on the court, contact frame, and racket region. Use a pose model under a permissive licence (check: some popular YOLO releases are AGPL). Split the video into individual serves.
6. **Timing: frames first, sound only if it checks out.**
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
7. **Rolling shutter:** model row read-out time as one extra fit parameter, starting from a per-phone-model value when known, otherwise a typical one.
8. **Physics-constrained fit, per serve.**
   - **Unknowns:** contact position (prior from pose/feet), contact height, speed, elevation, azimuth, spin vector (topspin + sidespin), contact time offset, and nuisance parameters.
   - **Data:** 2D ball positions in every frame, the bounce point (on the ground plane, so very precise), and the audio times when accepted.
   - **Method:** minimise reprojection error with Levenberg–Marquardt, a robust loss, and the RK4 model.
   - **Uncertainty:** from the Jacobian, with model uncertainty added. Lift coefficient ±10–20% dominates the spin error.
   - **Session-level calibration:** estimate the sound/picture offset, the read-out time, and optionally a lift-coefficient scale from all serves in the video together.
   - **Initial guess:** optionally a small ML model trained on simulator-generated synthetic serves, mapping 2D track → parameters. The physics fit stays the final answer: summary-feature or ML-only estimates were measured to be 2–6× worse.
9. **Both camera views are supported.**
   - **Side-on (preferred):** tripod at the side fence, roughly level with the net.
   - **Back view (common):** behind the server, about 1.2–1.5 m high.
     - Accept 1–4 m behind the baseline; closer is better.
     - Slightly off-centre is better: no occlusion at contact, and sideways movement helps judge distance.
     - Optional extras: the ball's shadow on sunny days, the ball's size in pixels, and net-tape crossing.
10. **Session statistics.**
    - Per serve: the numbers plus error bars.
    - Means and SDs by serve type (first/second, clustered by speed and spin).
    - **True launch-angle scatter:** σ_true² = σ_observed² − mean(σ_measurement²). Needs about 25–55 serves for ±0.2°; show a confidence interval.
    - Landing map, in/out, net faults.
    - Feed σ_true into the fault model and recommend a speed and spin mix, respecting the player's observed maximum spin.
11. **Quality score per upload:** built from resolution, fps, ball pixel size, tracking coverage, calibration residual, audio status and camera view.
    - **Low quality:** show spin as a category (flat / medium / heavy), not rpm.
    - **Always:** say what limited the result and how to film better.

---

## 4. Product surface (shared RCL)

- **Upload flow:**
  - filming guide with diagrams of the side and back setups;
  - "check my clip" pre-flight: the court is found, the ball is visible, the serve is fully in frame;
  - progress display.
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

  Prefill the aim scatter from the user's measured σ.
- **Units:** km/h and mph.
- **Privacy** (users are often in Switzerland/EU, so FADP/GDPR applies, and clips may contain minors):
  - consent at upload;
  - short retention by default;
  - delete on request;
  - never use uploads for training without explicit opt-in.

---

## 5. Validation (build this early, it drives everything)

### Tier 0: unit tests
- The C# physics must reproduce `reference/reference_vectors.json` (windows, landing point, times, bounce peak, receiver height) to within small tolerances.
- Test the bounce, the window solver, the fault model and calibration math, with property tests where useful.

### Tier 1: synthetic videos with known answers
Write a generator (C# preferred; Python in `tools/` is acceptable) that renders serves from the simulator. It needs to cover:
- **Cameras and scene:** side and back views, a realistic court and net, ball sprite with motion blur, and a player stand-in with occlusion.
- **Formats:** 720p / 1080p / 4K at 30 and 60 fps.
- **Phone artefacts:**
  - H.264 compression;
  - sensor noise;
  - stabilisation jitter/warp;
  - rolling shutter;
  - variable frame timing;
  - sound/picture offset;
  - speed-of-sound delay;
  - audio with racket and bounce clicks plus crowd/wind noise and dropouts.

Report recovered-vs-true errors and compare them with the targets in section 6. This is the regression suite.

### Tier 2: real clips found online
**A first manifest already exists:** `validation/manifest.csv`, with the `clipfetch` tool to download it (see `validation/README.md`). It has three tiers:
- **A, licensed stock/CC/CC0:** download freely for internal use.
- **D, research datasets:** manual download, each under its own terms. `tennis_serve_dataset` has broadcast serve speeds.
- **B, reference only:** YouTube/Reddit, downloaded only with `--accept-reference-terms`.

Your job is to extend it: more Creative Commons clips, more radar-gun rec videos and broadcast clips with on-screen speeds. For each serve you use, fill `serve_labels_template.csv` with contact and bounce times plus the reference speed. Use the meta files' warnings: never use slow-motion stock clips for speed or timing, and handle variable-frame-rate files by their timestamps.

Original instructions for the manifest. Columns:
- URL, source, camera view, fps/resolution;
- serve timestamps;
- reference values and how they were measured;
- licence/permission notes.

Look for:
- **Pro clips with official measurements:** official tour, tournament and broadcaster YouTube channels showing on-screen radar serve speed, ideally Hawk-Eye spin or ball-tracking graphics. Note that the broadcast camera is high behind the baseline with a long lens, which is a different geometry: good for testing the back view.
- **Rec clips:** Reddit (e.g. r/10s "serve form check" posts) and YouTube serve-analysis videos filmed on phones from the side or back. They seldom have ground truth beyond an occasional radar gun reading. Use them to test robustness: calibration success, detection rate, segmentation, quality-score sanity.
- **Open datasets** with clear licences: e.g. the TrackNet tennis dataset for ball-detector training and evaluation.

Rules:
- Respect each site's terms and copyright. Do not scrape or bulk-download where that's prohibited. Record links and reference values, and ask the owner to obtain the clips they're allowed to use.
- Never commit videos to the repo.
- Use clips of private individuals only for internal testing; never publish them or derived images.

### Tier 2b: serve benchmark (provided, use from milestone 3 on)
The owner supplied three videos; 89 serves were cut out and labelled from the videos' on-screen overlay:
- **Where:** The local `serve-app-handoff` folder next to the repository holds the [clips, index and notes](../serve-app-handoff/servelab-data/serve-benchmark/) and the [benchmark labels](../serve-app-handoff/repo/validation/serve_benchmark_labels.csv).
- **Content:**
  - `rec-match`: 25 serves, 4.5-level match, 720p30, camera behind the baseline at fence height;
  - `practice`: 55 serves, one player, 720p59, camera low behind the server;
  - `d1-match`: 9 serves, college match at night, 720p30.
- **Labels per serve:**
  - serve type (Flat/Slice/Kick) and speed (mph, km/h);
  - in/fault, with fault type (net/long/wide) or placement (T/body/wide);
  - bounce position from the overlay's mini court (metres from net and centre line, about ±0.15 m);
  - server, server end (near = camera end), 1st/2nd serve;
  - contact time and an approximate bounce time (when the bounce dot appeared) within each clip.
- **Overlay:** the speed card and mini court are blurred in every frame, so the answers can't be read off the picture. The score box (top left) and the logo (bottom right) are still visible: mask them.
- **Run it blind:** the file names contain the answers. The runner copies each clip to its neutral `clip_id` (e.g. `sv042.mp4`), runs the pipeline, then joins on `clip_id`.
- **This is agreement with the overlay readings, not ground truth.** The source app has its own errors; two speeds are flagged as doubtful in the notes. Report agreement, not accuracy. Starting targets:
  - speed: 80% within ±8 km/h of the overlay reading;
  - in/fault: ≥ 90% agreement;
  - bounce position: median ≤ 0.5 m.
- **What it can't validate:**
  - spin rpm and launch angle (no reference values);
  - the start of the serve motion (rec-match edits begin about 0.9 s before contact).
- **Rules:** copyrighted YouTube material. Internal testing only; never commit, publish or train on it.

### Tier 3: controlled ground truth (ask the owner to record)
- **Setup:** the owner's own sessions with a radar gun (speed ground truth), filmed from side and back at the same time on a low-end phone, a good phone, and different fps settings.
- **Optional extras:** a 240 fps clip, or comparison with a commercial app, for spin sanity.
- Provide a short recording protocol.

The validation runner produces a report (markdown/HTML) with per-tier errors versus targets, broken down by camera view, fps and resolution.

---

## 6. Accuracy targets (best case from precision analysis; real results will be somewhat worse)

From `reference/fps30.py`, `camera_views.py` and `video_precision.py`. For a 30 fps, 1080p phone with good tracking (±2–4 px):

| View | Speed | Launch angle | Spin |
|---|---|---|---|
| Side-on | ±0.5–1 km/h | ±0.2–0.4° | ±120–230 rpm |
| Back, 1–4 m behind baseline, with hit-to-bounce sound time | ±1.3–4 km/h | ±0.2–0.4° | ±200–340 rpm |
| Back, frames only | ±2–7 km/h | ±0.3–0.6° | ±290–770 rpm |

Add about ±200–300 rpm of model uncertainty to spin unless the lift coefficient has been calibrated. The scatter is usable whenever per-serve angle error is well below about 1°.

---

## 7. Milestones

1. **Solution skeleton** from the template, plus Core physics port, passing the reference-vector tests. Then the Serve Lab running in both the web and MAUI hosts.
2. **Synthetic video generator** and validation runner (Tier 1) with a stub pipeline using ground-truth 2D positions, to prove the fit and calibration math reach the section 6 targets.
3. **Real pipeline on the server:**
   - probe/decode;
   - court calibration;
   - ball detector (ONNX);
   - pose and segmentation;
   - audio gating;
   - the fit.

   Run Tier 1 with real detection, then the serve benchmark (Tier 2b) as soon as the pipeline produces speeds and bounce points. Decide from those numbers whether the ball detector needs fine-tuning.
4. **Web upload flow,** results, session stats, quality score, privacy basics.
5. **Tier 2 benchmark,** building on the provided manifest and `clipfetch`, and the Tier 3 protocol for the owner.
6. **MAUI app** using the same RCL and the API (on-device processing is a later option).

---

## 8. Working rules

- Keep `ServeLab.Core` free of UI and platform dependencies, deterministic, and fully unit-tested.
- Physics changes must keep the reference vectors passing, or update them with a written reason.
- Check the licence of every model and package before adopting it (AGPL/GPL vs commercial use); list them in `THIRD_PARTY.md`.
- Prefer measured results over assumptions: when you claim an accuracy, it comes from the validation runner.
- Ask the owner before:
  - choosing where processing runs;
  - adding paid services;
  - collecting or storing user data;
  - any step needing video downloads.

## 9. Confirm with the owner early

1. **Where analysis runs.** The recommendation is a server-side worker for v1, because low-end phones and browsers are too slow for multi-frame ball detection. The alternatives are on-device in MAUI, or in the browser (WebCodecs + onnxruntime-web).
2. **Hosting and budget:** a GPU or CPU worker.
3. **Web render mode:** WebAssembly SPA as requested, or Server/Auto.
4. **Accounts and storage:** session history requires sign-in.
5. **Target platforms for the MAUI app:** Android first?
