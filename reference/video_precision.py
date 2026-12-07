"""How precisely can a video-tracked serve pin down speed, launch angle and spin?
Fit model: contact x0, contact height H, speed v, launch angle th, topspin rpm.
Observations: ball (x, z) positions from contact to bounce, every 1/fps s, with noise sigma.
Covariance = sigma^2 (J^T J)^-1  (Cramer-Rao bound; real fits will be somewhat worse)."""
import numpy as np, serve_sim as s

def track(p, fps):
    x0, H, v, th, rpm = p
    r = s.simulate(np.array([[x0, 0, H]]), s.launch_velocity([v], th), s.spin_vector([rpm]), record_path=True, dt=1e-3)
    path = r["path"][:, 0, :]
    n = int(r["t_land"][0] * 1000)
    idx = np.arange(0, n, max(1, int(round(1000 / fps))))
    return path[idx][:, [0, 2]].ravel(), len(idx)

def precision(p, fps, sigma):
    base, n = track(p, fps)
    steps = [0.01, 0.01, 0.05, 0.02, 20.0]
    J = []
    for i, h in enumerate(steps):
        q = list(p); q[i] += h
        y, _ = track(q, fps)
        m = min(len(y), len(base))
        col = np.zeros(len(base)); col[:m] = (y[:m] - base[:m]) / h
        J.append(col)
    J = np.array(J).T
    cov = sigma**2 * np.linalg.inv(J.T @ J)
    return np.sqrt(np.diag(cov)), n

cases = {"your brushed 1st (100 km/h, 1800 rpm)": [0, 2.35, 100/3.6, 3.0, 1800],
         "your flat (120 km/h)": [0, 2.35, 120/3.6, -2.3, 0]}
for name, p in cases.items():
    print(name)
    for fps in [30, 60, 120, 240]:
        for sig in [0.03, 0.10]:
            sd, n = precision(p, fps, sig)
            print(f"  {fps:3d} fps, ±{sig*100:.0f} cm per point ({n} points): speed ±{sd[2]*3.6:.1f} km/h, "
                  f"angle ±{sd[3]:.2f}°, spin ±{sd[4]:.0f} rpm, contact height ±{sd[1]*100:.1f} cm")
# how big is the spin effect: 1800 vs 1500 rpm, same launch
a, _ = track([0, 2.35, 100/3.6, 3.0, 1800], 1000); b, _ = track([0, 2.35, 100/3.6, 3.0, 1500], 1000)
m = min(len(a), len(b)); d = np.abs(a[:m].reshape(-1, 2) - b[:m].reshape(-1, 2)).max(0)
print(f"1800 vs 1500 rpm, same launch: paths differ by up to {d[1]*100:.0f} cm in height before the bounce")
