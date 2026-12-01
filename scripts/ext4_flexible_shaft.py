"""Extension 4 -- flexible-beam shaft: tip trajectory, not only the final angle."""
import _bootstrap  # noqa: F401
from _bootstrap import FIGDIR
import numpy as np
import matplotlib.pyplot as plt
from emlab import extensions as E, plotting as P

L_SH = 0.050
uniform = [(L_SH, 1.0e-3 * L_SH)]                       # EI chosen so EI/L = k = 1 mN m/rad
two = [(0.030, 1.0e-3 * L_SH * 1.0), (0.020, 0.3e-3 * L_SH)]   # same length, soft distal 20 mm
cmd = np.radians(60)
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
for sec, nm, col in ((uniform, "uniform shaft", P.BLUE), (two, "stiff + soft tip section", P.ORANGE)):
    th_, M, k = E.beam_equilibrium(sec, cmd, 0.0796)
    s, x, z, t = E.beam_shape(sec, M)
    print(f"{nm:26s}: k_eq {k*1e3:.3f} mN m/rad, tip angle {np.degrees(th_):.1f} deg, "
          f"tip offset x {x[-1]*1e3:.1f} mm, z {z[-1]*1e3:.1f} mm")
    axes[0].plot(x * 1e3, z * 1e3, lw=2.4, color=col, label=nm)
axes[0].plot([0, 0], [0, L_SH * 1e3], ":", color=P.MUTED)
axes[0].set_aspect("equal"); axes[0].legend(frameon=False, fontsize=8, loc="lower left")
P.style(axes[0], "x (mm)", "z (mm)", "(a)  shaft shape at 80 mT")
bs = np.linspace(0.005, 0.16, 40)
for sec, nm, col in ((uniform, "uniform", P.BLUE), (two, "stiff + soft", P.ORANGE)):
    tr = []
    for b in bs:
        th_, M, k = E.beam_equilibrium(sec, cmd, b)
        tr.append(E.beam_shape(sec, M)[1][-1] * 1e3)
    axes[1].plot(bs * 1e3, tr, lw=2.2, color=col, label=nm)
axes[1].legend(frameon=False, fontsize=9)
P.style(axes[1], "field (mT)", "tip lateral offset (mm)", "(b)  tip trajectory as B is raised")
for sec, nm, col in ((uniform, "uniform", P.BLUE), (two, "stiff + soft", P.ORANGE)):
    tr = []
    for b in bs:
        th_, M, k = E.beam_equilibrium(sec, cmd, b)
        tr.append(np.degrees(th_))
    axes[2].plot(bs * 1e3, tr, lw=2.2, color=col, label=nm)
axes[2].axhline(60, color=P.MUTED, ls="--")
axes[2].legend(frameon=False, fontsize=9)
P.style(axes[2], "field (mT)", "tip angle (deg)", "(c)  the angle alone")
fig.tight_layout()
P.save(fig, FIGDIR / "ext4_flexible_shaft.png")
