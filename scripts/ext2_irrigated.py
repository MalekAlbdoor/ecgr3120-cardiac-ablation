"""Extension 2 -- irrigated electrode: bioheat beside the conduction problem."""
import _bootstrap  # noqa: F401
from _bootstrap import FIGDIR
import numpy as np
import matplotlib.pyplot as plt
from emlab import extensions as E, plotting as P
from emlab.geometry import AblationSettings

s = AblationSettings()
res = {}
for name, irr in (("plain", False), ("irrigated", True)):
    grid, theta, masks = E.bioheat(s, irrigated=irr)
    res[name] = (grid, theta, masks)
    vmax = E.max_safe_voltage(grid, theta, masks)
    at = E.thermal_summary(grid, theta, masks, s.voltage)
    lim = E.thermal_summary(grid, theta, masks, vmax)
    print(f"{name:9s} at {s.voltage:.0f} V: peak {at['peak']:.0f} C at {at['peak_depth']*1e3:.2f} mm depth, "
          f"lesion(>50 C) {at['lesion_volume']*1e9:.0f} mm3 | steam limit at {vmax:.1f} V "
          f"-> lesion {lim['lesion_volume']*1e9:.0f} mm3")

fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
for ax, name in zip(axes[:2], ("plain", "irrigated")):
    grid, theta, masks = res[name]
    T = E.thermal_summary(grid, theta, masks, 15.0)["T"]
    Tm = np.where(masks["tissue"], T, np.nan)
    ext = [0, grid["r"][-1] * 1e3, grid["z"][0] * 1e3, 0]
    n = int(np.searchsorted(grid["z"], 0.0))
    im = ax.imshow(Tm[:, :n].T, extent=[0, grid["r"][-1]*1e3, grid["z"][0]*1e3, grid["z"][n-1]*1e3],
                   origin="lower", cmap="inferno", vmin=37, vmax=100)
    ax.contour(grid["r"]*1e3, grid["z"][:n]*1e3, np.nan_to_num(Tm[:, :n], nan=37).T, [50], colors="w", linewidths=1.2)
    ax.set_xlim(0, 12); ax.set_ylim(-12, 0)
    P.style(ax, "r (mm)", "z (mm)", f"({'a' if name=='plain' else 'b'})  {name}, 15 V; white = 50 C")
    fig.colorbar(im, ax=ax, label="T (C)", shrink=0.85)
v = np.linspace(2, 32, 60)
for name, col in (("plain", P.ORANGE), ("irrigated", P.BLUE)):
    grid, theta, masks = res[name]
    axes[2].plot(v, [E.thermal_summary(grid, theta, masks, x)["lesion_volume"]*1e9 for x in v], color=col, lw=2.2, label=name)
    axes[2].axvline(E.max_safe_voltage(grid, theta, masks), color=col, ls="--", lw=1.2)
axes[2].set_ylim(0, 1500); axes[2].legend(frameon=False)
P.style(axes[2], "drive amplitude (V)", "lesion volume > 50 C  (mm$^3$)", "(c)  dashed = 100 C limit")
fig.tight_layout()
P.save(fig, FIGDIR / "ext2_irrigated.png")
