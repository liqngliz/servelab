"""30 fps phone: what can a path fit still measure?
Params: v, theta, rpm, H, t0 (where contact falls between two frames: unknown unless audio gives it)."""
import numpy as np, serve_sim as s
DT = 2e-4
def run(p):
    v, th, rpm, H = p[:4]
    return s.simulate(np.array([[0, 0, H]]), s.launch_velocity([v], th), s.spin_vector([rpm]), record_path=True, dt=DT)
def track(p, fps=30):
    r = run(p); path = r["path"][:, 0, :]; t_end = r["t_land"][0]
    t = np.arange(p[4] + 1 / fps, t_end, 1 / fps)            # first frame after contact
    i = np.clip((t / DT).astype(int), 0, len(path) - 2); f = (t / DT - i)[:, None]
    pts = path[i] * (1 - f) + path[i + 1] * f
    return pts[:, [0, 2]].ravel(), len(t)
def bound(p, sig, prior_t0=None, prior_H=0.03, fps=30):
    steps = [0.05, 0.02, 20.0, 0.01, 0.001]
    b, n = track(p, fps); J = []
    for k, h in enumerate(steps):
        q = list(p); q[k] += h; y, _ = track(q, fps); m = min(len(y), len(b))
        c = np.zeros(len(b)); c[:m] = (y[:m] - b[:m]) / h; J.append(c)
    J = np.array(J).T
    F = J.T @ J / sig**2
    F[3, 3] += 1 / prior_H**2
    F[4, 4] += 1 / (prior_t0 if prior_t0 else 1.0)**2            # 1 s = effectively unknown
    return np.sqrt(np.diag(np.linalg.inv(F))), n
cases = {"brushed 1st 100 km/h 1800 rpm": [100/3.6, 3.0, 1800, 2.35, 0.012],
         "2nd serve 85 km/h 1200 rpm": [85/3.6, 5.0, 1200, 2.35, 0.012],
         "flat 120 km/h": [120/3.6, -2.3, 0, 2.35, 0.012]}
res = {}
for name, p in cases.items():
    print(name)
    for sig in [0.05, 0.10, 0.15]:
        for t0, lab in [(None, "no audio"), (0.001, "audio")]:
            sd, n = bound(p, sig, t0)
            res[(name, sig, lab)] = sd
            print(f"  ±{sig*100:2.0f} cm, {lab:8s} ({n} pts): speed ±{sd[0]*3.6:4.1f} km/h, angle ±{sd[1]:.2f}°, spin ±{sd[2]:4.0f} rpm")
# serves needed to measure launch-angle scatter to ±0.2 deg
print("\nServes needed to know your true launch-angle scatter within ±0.2°")
for true in [1.0, 1.5]:
    for meas in [0.3, 0.6, 0.9]:
        vo = true**2 + meas**2; target = 2 * true * 0.2
        n = 1 + 2 * (vo / target) ** 2
        print(f"  true ±{true}°, measurement ±{meas}°: about {int(np.ceil(n))} serves")
