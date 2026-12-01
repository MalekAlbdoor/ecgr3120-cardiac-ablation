"""Extension 3 -- inductance of a navigation coil and the voltage to slew the field."""
import _bootstrap  # noqa: F401
from _bootstrap import FIGDIR
import numpy as np
import matplotlib.pyplot as plt
from emlab import extensions as E, thermal as th, plotting as P
from emlab.geometry import CoilPair

c = CoilPair()
L = E.coil_inductance(c); Lest = E.coil_inductance_estimate(c)
Lp, M12 = E.pair_inductance(c)
R = th.coil_resistance(c)
print(f"one coil, turn-by-turn Neumann sum : {L*1e3:.2f} mH")
print(f"thin-ring cross-check (GMD)        : {Lest*1e3:.2f} mH  ({(Lest/L-1)*100:+.1f} %)")
print(f"mutual between the two coils       : {M12*1e3:.2f} mH")
print(f"pair in series (2L + 2M)           : {Lp*1e3:.2f} mH")
print(f"L/R time constant of the pair      : {Lp/(2*R):.2f} s")
print(f"stored energy at 200 A             : {0.5*Lp*c.current**2/1e3:.2f} kJ")
for name, i0, i1 in (("0 -> 200 A (0 -> 80 mT)", 0, 200), ("-200 -> +200 A (reverse)", -200, 200)):
    v, vl, vr = E.slew_voltage(c, i0, i1, 0.100)
    print(f"slew {name} in 100 ms : {v:.0f} V  (L di/dt {vl:.0f} V + IR {vr:.1f} V)")

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
axes[0].plot(*zip(*[(ts * 1e3, E.slew_voltage(c, 0, 200, ts)[0]) for ts in np.linspace(0.02, 0.5, 60)]),
             lw=2.2, color=P.BLUE, label="0 to 200 A")
axes[0].plot(*zip(*[(ts * 1e3, E.slew_voltage(c, -200, 200, ts)[0]) for ts in np.linspace(0.02, 0.5, 60)]),
             lw=2.2, color=P.ORANGE, label="reverse, -200 to +200 A")
axes[0].plot(100, E.slew_voltage(c, 0, 200, 0.1)[0], "o", color=P.NAVY)
axes[0].plot(100, E.slew_voltage(c, -200, 200, 0.1)[0], "o", color=P.NAVY)
axes[0].set_ylim(0, 800)
axes[0].legend(frameon=False, fontsize=9)
P.style(axes[0], "slew time (ms)", "peak supply voltage (V)", "(a)  voltage to move the field")
ts = np.linspace(0, 0.1, 100)
v_ramp = Lp * 2000 + 2 * R * 2000 * ts
axes[1].plot(ts * 1e3, v_ramp, lw=2.2, color=P.BLUE, label="supply voltage")
axes[1].plot(ts * 1e3, np.full_like(ts, Lp * 2000), "--", color=P.MUTED, label="L di/dt part")
axes[1].legend(frameon=False, fontsize=9)
P.style(axes[1], "time (ms)", "voltage (V)", "(b)  0 to 80 mT ramp in 100 ms")
P.save(fig, FIGDIR / "ext3_inductance.png")
