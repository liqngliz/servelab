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
  tools/ServeLab.ClipFetcher/  existing utility with ffprobe metadata for local files
  validation/               instructions for using the supplied Tier 2b clips
  tests/ServeLab.Core.Tests/       unit tests incl. reference vectors
  tests/ServeLab.Validation/       Tier 2b runner and report for the supplied serve clips
```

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
| Ball detection | Pretrained tennis-ball tracker (TrackNet weights, exported to ONNX) | Use Tier 2b results to identify detection problems and evaluate pretrained alternatives if needed. |
| Court lines and net | Classic line detection + known court geometry (or a pretrained court-keypoint model) | No |
| Player pose and serve timing | Off-the-shelf pose model under a permissive licence | No |
| Racket and bounce sounds | Signal processing (band-pass, onset detection, gating) | No |
| Speed, angle, spin, bounce | Physics fit using the simulator | No |
| Optional first guess for the fit | Small model trained only on simulator-generated serves | Optional; never trained on real videos |

Reserve the supplied `servelab-data` clips for validation.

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
   - **Mask any burned-in overlays** before detection, including score boxes, logos, and blurred areas.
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

  **After an upload,** Serve Lab opens with the user's measured values, all editable:

  | Control | Starting value |
  |---|---|
  | Ball speed | mean |
  | Spin | mean topspin component (lab is 2D, sidespin dropped); marked rough on low-quality uploads (section 3, step 11) |
  | Contact height | mean |
  | Target (landing depth inside the service line) | mean over serves that cleared the net |
  | Aim scatter | σ_true (section 3, step 10); marked uncertain under 25 serves |

  - Values per serve type (section 3, step 10), switchable.
  - Other controls: Serve Lab defaults.
  - Reset: back to the measured values.
- **Units:** km/h and mph.
- **Privacy** (users are often in Switzerland/EU, so FADP/GDPR applies, and clips may contain minors):
  - consent at upload;
  - short retention by default;
  - delete on request;
  - never use uploads for training without explicit opt-in.

---

## 5. Validation

### Tier 2b — supplied serve clips

Use the 89 serve clips in the local `servelab-data` folder as the sole video validation dataset. See [validation/README.md](validation/README.md) for the clip and index locations and the blind-run procedure. Keep the clips, index, and per-serve results outside Git and reserve the dataset for internal validation.

Use the reference values in the supplied `serve_index.csv` for comparisons. State how many serves the pipeline processed and how many have a usable reference for each metric. Initial agreement targets are:

- Speed within ±8 km/h of the indexed value for at least 80% of comparable serves.
- At least 90% in/fault agreement with the index.
- Median bounce-position difference of at most 0.5 m on serves with an indexed bounce location.

Also report tracking coverage and analysis failures by recording group. Describe comparisons as agreement with the supplied index. Launch angle and spin RPM have no reference values in the index.

### Core physics tests

Keep the C# reference-vector tests as a code-level check. Reproduce the serve windows, landing points, flight times, bounce peaks, and receiver heights in `reference/reference_vectors.json` to within small tolerances. Test the bounce, window solver, fault model, and calibration math.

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
2. **Tier 2b runner** for the supplied `servelab-data` clips, with neutral IDs and a report that compares pipeline results with the supplied index.
3. **Video analysis pipeline:**
   - probe/decode;
   - court calibration;
   - pretrained ball detector (ONNX);
   - pose and segmentation;
   - audio gating;
   - the fit.

   Run Tier 2b as soon as the pipeline produces speeds and bounce points. Use the results to identify where tracking or the fit needs improvement.
4. **Web upload flow,** results, session stats, quality score, privacy basics.
5. **MAUI app** using the same RCL and the API (on-device processing is a later option).

---

## 8. Working rules

- Keep `ServeLab.Core` free of UI and platform dependencies, deterministic, and fully unit-tested.
- Physics changes must keep the reference vectors passing, or update them with a written reason.
- Check the licence of every model and package before adopting it (AGPL/GPL vs commercial use); list them in `THIRD_PARTY.md`.
- Base reported video results on Tier 2b measurements and identify the supplied index as the comparison reference.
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
