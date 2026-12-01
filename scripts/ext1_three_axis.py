"""Extension 1 -- three orthogonal Helmholtz pairs: steer anywhere, map authority."""
import _bootstrap  # noqa: F401
from _bootstrap import FIGDIR
import numpy as np
import matplotlib.pyplot as plt
from emlab import extensions as E, plotting as P
from emlab.magnetostatics import working_volume_points

M0 = E.authority_matrix((0, 0, 0))
print("field per axis at full current (mT):", np.round(np.diag(M0) * 1e3, 1),
      "  radii (m):", E.AXIS_RADII)
dirs = E.fibonacci_sphere(300)
bmax = np.array([E.max_field_along(u, M0) for u in dirs])
print(f"centre: max field along x/y/z = {np.diag(M0)*1e3} mT; along a cube diagonal "
      f"{E.max_field_along((1,1,1), M0)*1e3:.1f} mT")
print(f"centre: guaranteed field in EVERY direction = {bmax.min()*1e3:.1f} mT, best {bmax.max()*1e3:.1f} mT")

target = (1.0, 2.0, 2.0)
cur = E.steer_to(target, 0.040)
print(f"steer to (1,2,2) at 40 mT -> currents (A) {np.round(cur,1)}, limit 200")
psi, th_ = E.tip_angle_for_direction(target, 0.040)
print(f"  command {np.degrees(psi):.1f} deg from the shaft axis, tip reaches {np.degrees(th_):.1f} deg")

pts = working_volume_points(0.05, 5)
g = np.array([E.guaranteed_field(E.authority_matrix(p), E.fibonacci_sphere(120)) for p in pts])
print(f"working volume +-50 mm: guaranteed field {g.min()*1e3:.1f} to {g.max()*1e3:.1f} mT "
      f"({(g.max()-g.min())/g.mean()*100:.1f} % spread)")

# direction error when the currents are set once, for the centre
errs = []
for u in dirs[::6]:
    c = E.steer_to(u, 0.040)
    for p in pts:
        b = E.field_for_currents(c, p)
        errs.append(np.degrees(np.arccos(np.clip(b @ u / np.linalg.norm(b), -1, 1))))
print(f"pointing error over the volume with centre-set currents: max {max(errs):.2f} deg, mean {np.mean(errs):.2f} deg")

fig = plt.figure(figsize=(11.5, 4.0))
ax = fig.add_subplot(1, 3, 1, projection="polar")
az = np.arctan2(dirs[:, 1], dirs[:, 0]); pol = np.arccos(dirs[:, 2])
sc = ax.scatter(az, np.degrees(pol), c=bmax * 1e3, cmap="viridis", s=22)
ax.set_title("(a)  max field by direction\n(polar angle radial, mT)", fontsize=10, loc="left")
fig.colorbar(sc, ax=ax, pad=0.12, shrink=0.8)
ax = fig.add_subplot(1, 3, 2)
x = np.linspace(-0.05, 0.05, 11)
G = np.array([[E.guaranteed_field(E.authority_matrix((a, 0, b)), E.fibonacci_sphere(60)) for a in x] for b in x])
im = ax.imshow(G * 1e3, extent=[-50, 50, -50, 50], origin="lower", cmap="viridis")
P.style(ax, "x (mm)", "z (mm)", "(b)  guaranteed field, y = 0 (mT)")
fig.colorbar(im, ax=ax, shrink=0.8)
ax = fig.add_subplot(1, 3, 3)
ax.hist(errs, bins=30, color=P.BLUE)
P.style(ax, "pointing error (deg)", "count", "(c)  currents set at centre")
fig.tight_layout()
P.save(fig, FIGDIR / "ext1_three_axis.png")
