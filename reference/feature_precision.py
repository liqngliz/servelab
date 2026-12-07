"""Which measurements pin down speed / launch angle / spin best?
Params: v, theta, rpm, H.  Compare
  A) features only: time to bounce, landing spot, net-crossing height (+ contact height from pose)
  B) A + early speed from first frames
  C) racket-brush estimate alone (racket model)
  D) full tracked path (every frame)
  E) D + racket prior
Cramer-Rao bounds from Jacobians (best case: correct model, calibrated camera)."""
import numpy as np, serve_sim as s

p0 = np.array([100/3.6, 3.0, 1800.0, 2.35])      # your brushed first serve
steps = np.array([0.05, 0.02, 20.0, 0.01])

def run(p, path=False):
    v, th, rpm, H = p
    return s.simulate(np.array([[0, 0, H]]), s.launch_velocity([v], th), s.spin_vector([rpm]), record_path=path, dt=2e-4)

def feats(p):
    r = run(p)
    return np.array([r["t_land"][0], r["x_land"][0], r["z_net"][0], r["t_net"][0]])

def track(p, fps=120, n=None):
    r = run(p, True); path = r["path"][:, 0, :]
    k = int(round(1 / fps / 2e-4)); idx = np.arange(0, int(r["t_land"][0] / 2e-4), k)
    if n: idx = idx[:n]
    return path[idx][:, [0, 2]].ravel()

def jac(f, n_out=None):
    b = f(p0); J = []
    for i, h in enumerate(steps):
        q = p0.copy(); q[i] += h; y = f(q); m = min(len(y), len(b))
        c = np.zeros(len(b)); c[:m] = (y[:m] - b[:m]) / h; J.append(c)
    return np.array(J).T

def bound(rows):        # rows: list of (J, sigma)
    F = sum(J.T @ J / sig**2 for J, sig in rows)
    return np.sqrt(np.diag(np.linalg.inv(F)))

Jf = jac(feats)
Jt = jac(track)
Jt0 = jac(lambda p: track(p, n=6))                     # first 6 frames (50 ms)
I = np.eye(4)
H_prior = (I[[3]], 0.03)                               # contact height from pose / net post scale, ±3 cm
v_prior = (I[[0]], 1.0/3.6)                            # ... not used directly
# racket model: rpm from brush angle measured ±10 deg and grip factor ±25 %  -> about ±600 rpm
rk = (I[[2]], 600.0)

def show(name, sd):
    print(f"{name:58s} speed ±{sd[0]*3.6:4.1f} km/h | angle ±{sd[1]:.2f}° | spin ±{sd[2]:4.0f} rpm")

# feature noises: bounce time ±4 ms (120 fps) or ±1 ms (audio), landing ±5 cm, net height ±3 cm, net time ±4 ms
for tl, lab in [(0.004, "frame timing"), (0.001, "audio timing")]:
    sig = np.array([tl, 0.05, 0.03, 0.004])
    rows = [(Jf / sig[:, None], 1.0), H_prior]
    show(f"A features: bounce time, landing, net height ({lab})", bound(rows))
    show(f"B A + speed from first 50 ms of track", bound(rows + [(Jt0, 0.05)]))
    show(f"  B + racket brush estimate", bound(rows + [(Jt0, 0.05), rk]))
show("C racket brush estimate alone (spin only)", np.array([np.nan, np.nan, 600.0]))
for e in [0.03, 0.10]:
    show(f"D full path fit, 120 fps, ±{e*100:.0f} cm per point", bound([(Jt, e), H_prior]))
    show(f"E D + racket brush estimate", bound([(Jt, e), H_prior, rk]))
