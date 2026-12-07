"""
fault_rate.py — in / net / long probabilities for a rec server, calibrated to:
    100% effort = 120 km/h flat, and at 100% flat ~80% of serves go into the net.

Racket speed = effort x V100. Brush angle splits it into speed + spin (serve_sim.racket_to_ball).
Each serve: launch angle = aim + bias + N(0, sigma_theta);  speed x N(1, 4%), spin scales too.
Lateral (sideways) errors are not modelled. Player height 1.75 m, contact 1.4 x height
(change H below).
"""
import json, numpy as np, serve_sim as s
KMH = 1/3.6
import sys
H = float(sys.argv[1]) if len(sys.argv) > 1 else 2.35      # contact height [m] (user: 1.78 m tall, contact 2.35 m)
V100 = 120 * KMH / 1.40                 # racket speed giving 120 km/h flat (ratio 1.40)
SIG_V = 0.04
dth = 0.05
th_grid = np.arange(-15, 25 + 1e-9, dth)
f_grid = np.linspace(0.80, 1.20, 41)

def maps(v, rpm):
    TH, F = np.meshgrid(th_grid, f_grid, indexing="ij")
    TH, F = TH.ravel(), F.ravel(); n = len(TH)
    r = s.simulate(np.tile([0, 0, H], (n, 1)), s.launch_velocity(v * F, TH),
                   s.spin_vector(rpm * F), dt=2e-3)
    net = np.nan_to_num(r["z_net"], nan=-1) < s.NET_H_CENTRE + s.R
    lng = ~net & (np.nan_to_num(r["x_land"], nan=99) > s.X_SERVICE_LINE)
    sh = (len(th_grid), len(f_grid))
    wv = np.exp(-0.5 * ((f_grid - 1) / SIG_V) ** 2); wv /= wv.sum()
    return (net.reshape(sh) @ wv), (lng.reshape(sh) @ wv)   # P(net|theta), P(long|theta)

def smear(col, st):
    k = np.arange(-int(5 * st / dth), int(5 * st / dth) + 1) * dth
    w = np.exp(-0.5 * (k / st) ** 2); w /= w.sum()
    m = len(k) // 2
    return np.convolve(np.pad(col, m, mode="edge"), w, mode="valid")

def probs(pn, pl, st, aim=None):
    """aim=None: best aim. Returns p_in, p_net, p_long, aim."""
    n, l = smear(pn, st), smear(pl, st)
    i = np.argmax(1 - n - l) if aim is None else int(np.argmin(abs(th_grid - aim)))
    return 1 - n[i] - l[i], n[i], l[i], th_grid[i]

if __name__ == "__main__":
    # ---- calibration on the 100% flat serve
    v, rpm = s.racket_to_ball(V100, 0)
    pn, pl = maps(v, rpm)
    lo = th_grid[(1 - pn - pl) > 0.5].min(); hi = th_grid[(1 - pn - pl) > 0.5].max()
    print(f"100% flat = {v/KMH:.0f} km/h: launch window {lo:+.1f}..{hi:+.1f} deg (contact {H:.2f} m)")
    print("Calibration: which (scatter, bias) give ~20% in with ~80% net?")
    cal = []
    for st in [0.75, 1.0, 1.5, 2.0]:
        p_opt = probs(pn, pl, st)
        i0 = int(np.argmin(abs(th_grid - p_opt[3])))
        for i in range(i0, 0, -1):                 # aim lower and lower
            pi, pnet, plong, aim = probs(pn, pl, st, th_grid[i])
            if pi <= 0.20:
                break
        cal.append(dict(sigma=st, bias=float(aim - p_opt[3]), p_opt=float(p_opt[0])))
        print(f"  scatter ±{st:.2f}°: hitting {aim - p_opt[3]:+.1f}° too low -> in {pi*100:.0f}% net {pnet*100:.0f}% long {plong*100:.0f}%"
              f" | same scatter, aimed right: in {p_opt[0]*100:.0f}% (aim {p_opt[3]:+.1f}°)")
    # ---- table: efforts x brush, for a few scatters, best aim (bias removed)
    efforts = [0.6, 0.7, 0.8, 0.9, 1.0]; brushes = [0, 10, 20, 30, 40]
    sigs = [1.0, 1.5, 2.0]
    res = dict(calibration=cal, table=[])
    print("\nIn-rate with best aim (no bias); scatter shrinks if you swing slower — read across")
    for e in efforts:
        for b in brushes:
            v, rpm = s.racket_to_ball(V100 * e, b)
            pn, pl = maps(v, rpm)
            row = dict(effort=e, brush=b, kmh=float(v / KMH), rpm=float(rpm))
            txt = []
            for st in sigs:
                pi, pnet, plong, aim = probs(pn, pl, st)
                row[f"in_{st}"] = float(pi); row[f"aim_{st}"] = float(aim)
                txt.append(f"±{st}°: {pi*100:3.0f}% (aim {aim:+.1f}°)")
            res["table"].append(row)
            print(f"{e*100:3.0f}% brush {b:2d}: {v/KMH:4.0f} km/h {rpm:5.0f} rpm | " + " | ".join(txt))
    json.dump(res, open("results_fault.json", "w"), indent=1)
