"""Back-view camera height sweep, same model and assumptions as camera_views.py
(30 fps, 1080p, 75 deg FOV, camera 0.8 m off-centre, frames only, ±3 px detection noise).
Cramer-Rao bounds = best case. Does not model the ball leaving the frame or being hidden by the server."""
import contextlib, io, os, sys
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
src = open(os.path.join(here, "camera_views.py")).read()
ns = {}
with contextlib.redirect_stdout(io.StringIO()):
    exec(src[:src.index("views = {")], ns)
cam, bound = ns["cam"], ns["bound"]
serves = {"brushed 100 km/h 1800 rpm": [100/3.6, 3.0, 1800, 2.35, 0.3, 0.012],
          "flat 120 km/h": [120/3.6, -2.3, 0, 2.35, 0.3, 0.012]}
for back, look_z in [(1.0, 0.4), (4.0, 0.6)]:
    print(f"\nCamera {back:g} m behind the baseline")
    for h in [1.2, 1.3, 1.5, 1.7, 2.5, 3.5, 5.0]:
        c = cam([-back, 0.8, h], [12.0, 0.0, look_z])
        cells = []
        for name, p in serves.items():
            sd, _ = bound(p, c, 3, False)
            cells.append(f"{name}: speed ±{sd[0]*3.6:4.1f} km/h, angle ±{sd[1]:.2f}°, spin ±{sd[2]:4.0f} rpm")
        print(f"  {h:3.1f} m high | " + " | ".join(cells))
