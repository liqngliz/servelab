"""
serve_sim.py — tennis serve flight simulator
============================================

3-D ball flight with gravity, aerodynamic drag and Magnus (spin) lift,
plus a simple friction/rolling bounce model. All trajectories are
integrated together (vectorised RK4), so scanning thousands of launch
angles is fast.

Coordinates (origin on the ground at the centre of the server's baseline)
    x : down the court, towards the receiver          [m]
    y : sideways, +y = server's LEFT                   [m]
    z : up                                             [m]

Spin vector omega [rad/s] (right-hand rule):
    +y  -> topspin     (Magnus force pushes ball DOWN)
    -y  -> backspin    (Magnus force pushes ball UP)
    +z  -> sidespin, ball curves to the server's LEFT  (right-hander's slice)
    -z  -> sidespin, ball curves to the server's RIGHT (right-hander's kick)

Aerodynamic coefficients: Stepanek (1988) fit for spinning tennis balls,
    S   = r*omega_perp / v                      (spin parameter)
    C_L = 1 / (2.022 + 0.981 / S)
    C_D = 0.508 + (22.053 + 4.196 * S**-2.5) ** -0.4
These are the coefficients most often used in tennis-trajectory papers.

Run `python serve_sim.py` for a small demo.
"""

from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------
# Constants (ITF ball and court, sea-level air)
# --------------------------------------------------------------------------
G = 9.81                    # m/s^2
RHO = 1.21                  # kg/m^3, air at ~20 C, sea level
M = 0.0577                  # kg, ball mass (ITF 56.0-59.4 g)
R = 0.0335                  # m, ball radius (ITF 6.54-6.86 cm diameter)
AREA = np.pi * R**2
K_AERO = 0.5 * RHO * AREA / M   # so that a = K_AERO * C * v^2
I_FACTOR = 0.55             # moment of inertia I = I_FACTOR * m r^2 (hollow ball)

X_NET = 11.885              # baseline -> net
X_SERVICE_LINE = X_NET + 6.40   # baseline -> far service line (outside edge)
X_FAR_BASELINE = 2 * X_NET
NET_H_CENTRE = 0.914        # net height at centre strap (T serves cross here)
NET_H_POST = 1.07

# bounce (medium hard court)
E_BOUNCE = 0.75             # vertical coefficient of restitution
MU_COURT = 0.60             # sliding friction coefficient

RPM = 2 * np.pi / 60        # rpm -> rad/s


# --------------------------------------------------------------------------
# Aerodynamics
# --------------------------------------------------------------------------
def aero_coeffs(v, w_perp):
    """Drag and lift coefficients (Stepanek 1988) from speed and the spin
    component perpendicular to the velocity."""
    S = np.where(v > 0, R * w_perp / np.maximum(v, 1e-9), 0.0)
    S = np.maximum(S, 1e-9)
    cl = 1.0 / (2.022 + 0.981 / S)
    cd = 0.508 + (22.053 + 4.196 * S ** -2.5) ** -0.4
    return cd, cl


def acceleration(vel, omega):
    """Acceleration for arrays vel (N,3) and omega (N,3)."""
    v = np.linalg.norm(vel, axis=1)
    vhat = vel / np.maximum(v, 1e-9)[:, None]
    wxv = np.cross(omega, vhat)                 # |wxv| = omega_perp
    w_perp = np.linalg.norm(wxv, axis=1)
    lift_dir = wxv / np.maximum(w_perp, 1e-12)[:, None]
    cd, cl = aero_coeffs(v, w_perp)
    a = (-K_AERO * cd * v)[:, None] * vel \
        + (K_AERO * cl * v**2)[:, None] * lift_dir
    a[:, 2] -= G
    return a


# --------------------------------------------------------------------------
# Spin / launch helpers
# --------------------------------------------------------------------------
def spin_vector(rpm, tilt_deg=0.0, n=None):
    """Spin vector for a ball heading along +x.

    rpm      : spin rate (scalar or array)
    tilt_deg : 0   = pure topspin
               +90 = pure sidespin, curving to server's left (slice, R-hander)
               -90 = pure sidespin, curving to server's right
               e.g. -30 to -45 ~ right-hander's kick serve (topspin + curve right)
               180 = pure backspin
    """
    rpm = np.asarray(rpm, float)
    t = np.radians(np.asarray(tilt_deg, float))
    w = rpm * RPM
    out = np.stack([np.zeros_like(w * t), w * np.cos(t), w * np.sin(t)], axis=-1)
    if n is not None and out.ndim == 1:
        out = np.tile(out, (n, 1))
    return out


def racket_to_ball(v_racket, brush_deg, ratio=1.40, grip=0.45):
    """Very simple impact model: how racket-head speed is split between ball
    speed and spin as the racket 'brushes' the ball at an angle.

    v_racket  : racket-head speed at impact [m/s]
    brush_deg : angle between racket path and string-bed normal
                (0 = perfectly flat hit, 40-50 = heavy kick)
    ratio     : ball speed / racket speed for a head-on hit (~1.3-1.5 for serves)
    grip      : fraction of the tangential racket speed the ball keeps
                as tangential speed (it rolls off the strings: r*omega = v_t)

    Returns (ball_speed [m/s], spin [rpm]). Calibrated so that ~40 m/s
    racket speed gives ~200 km/h flat, ~175 km/h with ~2500 rpm, and
    ~150-160 km/h with ~3500 rpm — the ranges measured on tour.
    """
    b = np.radians(brush_deg)
    vn = ratio * v_racket * np.cos(b)
    vt = grip * v_racket * np.sin(b)
    return np.hypot(vn, vt), (vt / R) / RPM


def launch_velocity(speed, elev_deg, azim_deg=0.0):
    """Velocity vectors from speed, elevation (+ = upward) and azimuth (+ = left)."""
    speed = np.asarray(speed, float)
    e = np.radians(elev_deg)
    a = np.radians(azim_deg)
    return np.stack(np.broadcast_arrays(speed * np.cos(e) * np.cos(a),
                                        speed * np.cos(e) * np.sin(a),
                                        speed * np.sin(e)), axis=-1)


def contact_height(body_height, factor=1.5):
    """Typical serve contact height ~1.5 x body height (arm + racket + reach)."""
    return factor * body_height


# --------------------------------------------------------------------------
# Bounce
# --------------------------------------------------------------------------
def bounce(vel, omega, e=E_BOUNCE, mu=MU_COURT, i_factor=I_FACTOR):
    """Rigid-ball bounce: restitution vertically, friction impulse at the
    contact point that either slides (Coulomb) or stops slipping (grip)."""
    vel = vel.copy()
    omega = omega.copy()
    vz_in = vel[:, 2].copy()
    # contact point velocity: v + omega x (-R z)
    rc = np.array([0.0, 0.0, -R])
    slip = vel + np.cross(omega, rc)
    slip[:, 2] = 0.0
    s = np.linalg.norm(slip, axis=1)
    shat = slip / np.maximum(s, 1e-12)[:, None]
    j_slide = mu * (1 + e) * M * np.abs(vz_in)
    j_grip = M * s / (1 + 1 / i_factor)
    j = np.minimum(j_slide, j_grip)
    J = -j[:, None] * shat                      # friction impulse (horizontal)
    vel += J / M
    vel[:, 2] = -e * vz_in
    omega += np.cross(rc, J) / (i_factor * M * R**2)
    return vel, omega


# --------------------------------------------------------------------------
# Core integrator
# --------------------------------------------------------------------------
def simulate(pos0, vel0, omega0, dt=1e-3, t_max=2.0,
             x_net=None, x_receiver=None, do_bounce=True,
             record_path=False, spin_decay_tau=np.inf):
    """Integrate N trajectories at once.

    pos0, vel0, omega0 : arrays (N,3)
    x_net      : x of the net plane (default: X_NET relative to baseline)
    x_receiver : x of the receiver's hitting plane (only used after bounce)

    Returns dict of arrays (length N):
        z_net, t_net, v_net         height / time / speed when crossing the net plane
        x_land, y_land, t_land      first bounce point and time
        v_land, angle_land          speed and descent angle (deg) at first bounce
        v_after, angle_after, rpm_after  speed / rebound angle / spin after bounce
        z_rec, t_rec, v_rec         height / time / speed at receiver plane (if given)
        path                        list of (N,3) positions (if record_path)
    """
    x_net = X_NET if x_net is None else x_net
    pos = np.array(pos0, float)
    vel = np.array(vel0, float)
    omg = np.array(omega0, float)
    N = len(pos)
    nan = lambda: np.full(N, np.nan)
    res = {k: nan() for k in
           ["z_net", "t_net", "v_net", "x_land", "y_land", "t_land", "v_land",
            "angle_land", "v_after", "angle_after", "rpm_after",
            "z_rec", "t_rec", "v_rec", "x_peak2", "z_peak2"]}
    res["z_peak2"][:] = -np.inf
    bounced = np.zeros(N, bool)
    done = np.zeros(N, bool)
    path = [pos.copy()] if record_path else None
    decay = np.exp(-dt / spin_decay_tau)

    def deriv(p, v):
        return v, acceleration(v, omg)

    t = 0.0
    while t < t_max and not done.all():
        # RK4 step (spin held constant during step)
        k1p, k1v = deriv(pos, vel)
        k2p, k2v = deriv(pos + 0.5 * dt * k1p, vel + 0.5 * dt * k1v)
        k3p, k3v = deriv(pos + 0.5 * dt * k2p, vel + 0.5 * dt * k2v)
        k4p, k4v = deriv(pos + dt * k3p, vel + dt * k3v)
        npos = pos + dt / 6 * (k1p + 2 * k2p + 2 * k3p + k4p)
        nvel = vel + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        nt = t + dt
        act = ~done

        # net crossing (before the bounce)
        cross = act & ~bounced & (pos[:, 0] < x_net) & (npos[:, 0] >= x_net)
        if cross.any():
            f = (x_net - pos[cross, 0]) / (npos[cross, 0] - pos[cross, 0])
            res["z_net"][cross] = pos[cross, 2] + f * (npos[cross, 2] - pos[cross, 2])
            res["t_net"][cross] = t + f * dt
            res["v_net"][cross] = np.linalg.norm(vel[cross] + f[:, None] * (nvel[cross] - vel[cross]), axis=1)

        # first bounce
        hit = act & ~bounced & (npos[:, 2] <= R)
        if hit.any():
            f = (pos[hit, 2] - R) / (pos[hit, 2] - npos[hit, 2])
            p_hit = pos[hit] + f[:, None] * (npos[hit] - pos[hit])
            v_hit = vel[hit] + f[:, None] * (nvel[hit] - vel[hit])
            res["x_land"][hit] = p_hit[:, 0]
            res["y_land"][hit] = p_hit[:, 1]
            res["t_land"][hit] = t + f * dt
            res["v_land"][hit] = np.linalg.norm(v_hit, axis=1)
            res["angle_land"][hit] = np.degrees(np.arctan2(-v_hit[:, 2], np.hypot(v_hit[:, 0], v_hit[:, 1])))
            if do_bounce and x_receiver is not None:
                v_out, w_out = bounce(v_hit, omg[hit])
                res["v_after"][hit] = np.linalg.norm(v_out, axis=1)
                res["angle_after"][hit] = np.degrees(np.arctan2(v_out[:, 2], np.hypot(v_out[:, 0], v_out[:, 1])))
                res["rpm_after"][hit] = np.linalg.norm(w_out, axis=1) / RPM
                p_hit[:, 2] = R + 1e-6
                npos[hit] = p_hit       # restart from contact point (tiny time error ~dt)
                nvel[hit] = v_out
                omg[hit] = w_out
                bounced[hit] = True
            else:
                done[hit] = True

        # after bounce: track peak and receiver plane
        if x_receiver is not None:
            ab = act & bounced
            higher = ab & (npos[:, 2] > res["z_peak2"])
            res["z_peak2"][higher] = npos[higher, 2]
            res["x_peak2"][higher] = npos[higher, 0]
            rec = ab & (pos[:, 0] < x_receiver) & (npos[:, 0] >= x_receiver)
            if rec.any():
                f = (x_receiver - pos[rec, 0]) / (npos[rec, 0] - pos[rec, 0])
                res["z_rec"][rec] = pos[rec, 2] + f * (npos[rec, 2] - pos[rec, 2])
                res["t_rec"][rec] = t + f * dt
                res["v_rec"][rec] = np.linalg.norm(vel[rec] + f[:, None] * (nvel[rec] - vel[rec]), axis=1)
                done[rec] = True
            # second bounce before reaching receiver -> stop
            done |= ab & (npos[:, 2] < R) & (npos[:, 0] < x_receiver) & (nvel[:, 2] < 0)

        pos = np.where(done[:, None], pos, npos)
        vel = np.where(done[:, None], vel, nvel)
        omg *= decay
        t = nt
        if record_path:
            path.append(pos.copy())

    if record_path:
        res["path"] = np.array(path)          # (steps, N, 3)
    res["z_peak2"][~np.isfinite(res["z_peak2"])] = np.nan
    return res


# --------------------------------------------------------------------------
# Serve "window": range of launch angles that land in
# --------------------------------------------------------------------------
def serve_window(contact_h, speed, rpm=0.0, tilt_deg=0.0, behind=0.0,
                 net_margin=0.0, depth_margin=0.0, net_h=NET_H_CENTRE,
                 iters=22, dt=1e-3):
    """For each case (arrays broadcast together) find the range of launch
    elevation angles for which the serve clears the net and lands in the box.

    contact_h    : contact height [m]
    speed        : launch speed [m/s]
    rpm, tilt_deg: spin (see spin_vector)
    behind       : distance the server stands behind the baseline [m]
    net_margin   : required clearance of the ball's BOTTOM above the net tape [m]
    depth_margin : required distance inside the service line [m]

    Returns (theta_low, theta_high) in degrees (+ = upward); the serve is
    possible if theta_high > theta_low; window = theta_high - theta_low.
    """
    H, v, rpm, tilt, d, nm, dm = np.broadcast_arrays(
        *[np.asarray(a, float) for a in (contact_h, speed, rpm, tilt_deg, behind, net_margin, depth_margin)])
    shape = H.shape
    H, v, rpm, tilt, d, nm, dm = [a.ravel() for a in (H, v, rpm, tilt, d, nm, dm)]
    n = len(H)
    x0 = -d
    z_need = net_h + R + nm            # ball centre height needed at net
    x_lim = X_SERVICE_LINE - dm

    def run(theta):
        pos = np.stack([x0, np.zeros(n), H], axis=1)
        vel = launch_velocity(v, theta)
        om = spin_vector(rpm, tilt)
        out = simulate(pos, vel, om, dt=dt)
        return out["z_net"], out["x_land"]

    # bracket: [-25, +15] degrees
    lo_a, hi_a = np.full(n, -25.0), np.full(n, 15.0)     # for net constraint
    lo_b, hi_b = np.full(n, -25.0), np.full(n, 15.0)     # for depth constraint
    for _ in range(iters):
        ma = 0.5 * (lo_a + hi_a)
        mb = 0.5 * (lo_b + hi_b)
        z_net, _ = run(ma)
        _, x_land = run(mb)
        ok_net = np.nan_to_num(z_net, nan=-1) >= z_need     # NaN: bounced before net
        hi_a = np.where(ok_net, ma, hi_a)
        lo_a = np.where(ok_net, lo_a, ma)
        ok_depth = np.nan_to_num(x_land, nan=1e9) <= x_lim
        lo_b = np.where(ok_depth, mb, lo_b)
        hi_b = np.where(ok_depth, hi_b, mb)
    return hi_a.reshape(shape), lo_b.reshape(shape)


def max_speed(contact_h, rpm=0.0, tilt_deg=0.0, behind=0.0, min_window=0.0,
              net_margin=0.0, depth_margin=0.0, v_grid=None):
    """Highest launch speed for which the angular window is >= min_window (deg).
    Cases broadcast; speeds are scanned on v_grid and interpolated."""
    if v_grid is None:
        v_grid = np.arange(20.0, 95.01, 1.0)
    H, rpm, tilt, d, mw = np.broadcast_arrays(
        *[np.asarray(a, float) for a in (contact_h, rpm, tilt_deg, behind, min_window)])
    shape = H.shape
    H, rpm, tilt, d, mw = [a.ravel() for a in (H, rpm, tilt, d, mw)]
    nc, nv = len(H), len(v_grid)
    rep = lambda a: np.repeat(a, nv)
    V = np.tile(v_grid, nc)
    lo, hi = serve_window(rep(H), V, rep(rpm), rep(tilt), rep(d),
                          net_margin, depth_margin)
    W = (hi - lo).reshape(nc, nv) - mw[:, None]
    out = np.full(nc, np.nan)
    for i in range(nc):
        w = W[i]
        good = np.where(w >= 0)[0]
        if len(good) == 0:
            continue
        j = good[-1]
        if j == nv - 1:
            out[i] = np.inf        # still fine at the top of the grid
        else:
            out[i] = v_grid[j] + (v_grid[j + 1] - v_grid[j]) * w[j] / (w[j] - w[j + 1])
    return out.reshape(shape)


def kmh(v):
    return np.asarray(v) * 3.6


if __name__ == "__main__":
    # demo: a 1.85 m player (contact ~2.78 m) serving 200 km/h flat down the T
    H = contact_height(1.85)
    v = 200 / 3.6
    lo, hi = serve_window(H, v)
    print(f"contact {H:.2f} m, 200 km/h flat: launch window {float(lo):+.2f} .. {float(hi):+.2f} deg "
          f"({float(hi - lo):.2f} deg wide)")
    theta = 0.5 * (lo + hi)
    out = simulate(np.array([[0, 0, H]]), launch_velocity([v], theta),
                   spin_vector([0.0]), x_receiver=X_FAR_BASELINE + 2.0)
    print(f"middle of window: net clearance {float(out['z_net'][0]) - R - NET_H_CENTRE:.2f} m, "
          f"lands {float(out['x_land'][0]) - X_NET:.2f} m past net, "
          f"time to bounce {float(out['t_land'][0]):.3f} s, "
          f"time to receiver {float(out['t_rec'][0]):.3f} s")
