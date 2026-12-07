"""Back view vs side view on a 30 fps, 1080p phone.
Ball positions are projected into a pinhole camera (75 deg horizontal FOV, 1920x1080);
detection noise is in pixels. Fit params: speed, launch angle, spin, contact height,
contact distance from baseline (prior ±0.2 m from pose/feet), contact time within the frame gap.
Cramer-Rao bounds = best case."""
import numpy as np, serve_sim as s
DT = 2e-4; W, Hpx = 1920, 1080; F = (W / 2) / np.tan(np.radians(37.5))

def cam(pos, look):
    pos, look = np.array(pos, float), np.array(look, float)
    fwd = look - pos; fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1]); right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    return pos, np.stack([right, down, fwd])

def project(c, P):
    pos, Rm = c; q = (P - pos) @ Rm.T
    return np.stack([F * q[:, 0] / q[:, 2] + W / 2, F * q[:, 1] / q[:, 2] + Hpx / 2], 1)

def track(p, c, fps=30):
    v, th, rpm, H, x0, t0 = p
    r = s.simulate(np.array([[x0, 0.4, H]]), s.launch_velocity([v], th, -1.3), s.spin_vector([rpm]), record_path=True, dt=DT)
    path = r["path"][:, 0, :]; t = np.arange(t0 + 1 / fps, r["t_land"][0], 1 / fps)
    i = np.clip((t / DT).astype(int), 0, len(path) - 2); f = (t / DT - i)[:, None]
    pts = path[i] * (1 - f) + path[i + 1] * f
    land = np.array([[r["x_land"][0], r["y_land"][0], 0.0]])
    return np.concatenate([project(c, pts).ravel(), project(c, land).ravel()]), len(t)

def bound(p, c, sig_px, audio):
    steps = [0.05, 0.02, 20.0, 0.01, 0.01, 0.001]
    b, n = track(p, c); J = []
    for k, h in enumerate(steps):
        q = list(p); q[k] += h; y, _ = track(q, c); m = min(len(y), len(b)) - 2
        col = np.zeros(len(b)); col[:m] = (y[:m] - b[:m]) / h; col[-2:] = (y[-2:] - b[-2:]) / h; J.append(col)
    J = np.array(J).T
    Fm = J.T @ J / sig_px**2
    Fm[3, 3] += 1 / 0.05**2      # contact height prior ±5 cm (pose + net-post scale)
    Fm[4, 4] += 1 / 0.20**2      # contact position along court ±20 cm
    Fm[5, 5] += 1 / (0.002 if audio else 1.0)**2
    return np.sqrt(np.diag(np.linalg.inv(Fm))), n

views = {
    "BACK  (4 m behind baseline, 1.3 m high)": cam([-4.0, 0.8, 1.3], [12.0, 0.0, 0.6]),
    "BACK  (1 m behind baseline, 1.3 m high)": cam([-1.0, 0.8, 1.3], [12.0, 0.0, 0.4]),
    "SIDE  (side fence level with net, 1.3 m)": cam([9.0, -13.0, 1.3], [9.0, 0.0, 1.0]),
}
serves = {"brushed 1st 100 km/h 1800 rpm": [100/3.6, 3.0, 1800, 2.35, 0.3, 0.012],
          "flat 120 km/h": [120/3.6, -2.3, 0, 2.35, 0.3, 0.012]}
for sname, p in serves.items():
    print(sname)
    for vname, c in views.items():
        for sig in [2, 4]:
            for audio in [False, True]:
                sd, n = bound(p, c, sig, audio)
                print(f"  {vname} ±{sig}px {'audio' if audio else 'frames':6s}: speed ±{sd[0]*3.6:4.1f} km/h, angle ±{sd[1]:.2f}°, spin ±{sd[2]:4.0f} rpm, contact ht ±{sd[3]*100:.0f} cm")
# what size is the ball in each view at the net?
for vname, c in views.items():
    pos = np.array([[s.X_NET, 0.2, 1.3]]); d = np.linalg.norm(pos - c[0])
    print(f"{vname}: ball at net is {F * 0.067 / d:.1f} px wide at 1080p")

print("\nBack view + hit-to-bounce time from sound (±2 ms, after distance and sync correction)")
def tland(p):
    v, th, rpm, H, x0, t0 = p
    r = s.simulate(np.array([[x0, 0.4, H]]), s.launch_velocity([v], th, -1.3), s.spin_vector([rpm]), dt=DT)
    return r["t_land"][0]
def bound2(p, c, sig_px, sig_t):
    steps = [0.05, 0.02, 20.0, 0.01, 0.01, 0.001]
    b, n = track(p, c); J = []; Jt = []
    for k, h in enumerate(steps):
        q = list(p); q[k] += h; y, _ = track(q, c); m = min(len(y), len(b)) - 2
        col = np.zeros(len(b)); col[:m] = (y[:m] - b[:m]) / h; col[-2:] = (y[-2:] - b[-2:]) / h; J.append(col)
        Jt.append((tland(q) - tland(p)) / h - (1 if k == 5 else 0))   # bounce time relative to contact
    J = np.array(J).T; Jt = np.array(Jt)[None, :]
    Fm = J.T @ J / sig_px**2 + Jt.T @ Jt / sig_t**2
    Fm[3, 3] += 1 / 0.05**2; Fm[4, 4] += 1 / 0.20**2; Fm[5, 5] += 1 / 0.002**2
    return np.sqrt(np.diag(np.linalg.inv(Fm)))
for sname, p in serves.items():
    for vname in list(views)[:2]:
        for sig in [2, 4]:
            sd = bound2(p, views[vname], sig, 0.002)
            print(f"  {sname:30s} {vname} ±{sig}px: speed ±{sd[0]*3.6:4.1f} km/h, angle ±{sd[1]:.2f}°, spin ±{sd[2]:4.0f} rpm")
