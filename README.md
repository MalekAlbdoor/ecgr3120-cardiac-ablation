# Magnetically Steered Cardiac Ablation

ECGR 3120 Electromagnetic Fields and Waves, Fall 2026, UNC Charlotte.
Team: Malek Albdoor, Nithya Prabakaran

An end-to-end Python model of a remote-navigation catheter system: coil field
(Biot–Savart), torque on the tip magnet, coil heat and force, and RF current in
tissue (finite-volume Laplace solver), chained into a design sweep.

Report (PDF): https://github.com/MalekAlbdoor/ecgr3120-cardiac-ablation/blob/main/report/ECGR3120_Project_Report.pdf

Video demonstration: https://youtu.be/6mxptw1X1tk

## Run it

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

pytest -q                        # 29 acceptance tests, all pass
python check.py                  # per-milestone status in plain English
```

Each milestone script prints the numbers used in the report and writes its
figure to `figures/`:

```bash
python scripts/m1_navigation_field.py   # Helmholtz field, uniformity, segment convergence
python scripts/m2_steering.py           # force/torque on the tip, commanded vs achieved angle
python scripts/m3_coil_budget.py        # resistance, dissipation, coil attraction, cooling
python scripts/m4_tissue.py             # impedance, power split, lesion, grid refinement
python scripts/m5_system.py             # full chain swept over angle and field (a few seconds)
```

## Layout

| Path | Contents |
| --- | --- |
| `emlab/magnetostatics.py` | Milestone 1: Biot–Savart, coil-pair field, closed forms, uniformity |
| `emlab/steering.py` | Milestone 2: equivalent current loop, force, torque, equilibrium tilt |
| `emlab/thermal.py` | Milestone 3: winding resistance, dissipation, coil force, temperature rise |
| `emlab/conduction.py` | Milestone 4: conductivity map, face conductances, solve, power, impedance, lesion |
| `emlab/constants.py`, `geometry.py`, `plotting.py`, `warmup.py` | Provided by the starter kit |
| `scripts/` | Milestone drivers (`m0_warmup.py` is the kit's ungraded warm-up) |
| `tests/` | The 29 acceptance tests from the starter kit |
| `figures/` | Figures produced by the scripts |
| `report/` | The final project report (PDF) |

## Bonus extensions (branch `extensions`)

Four extensions from the handout, in `emlab/extensions.py` with a driver script each
and 8 extra tests in `tests/test_extensions.py`:

```bash
python scripts/ext1_three_axis.py       # three orthogonal Helmholtz pairs: any direction, authority map
python scripts/ext2_irrigated.py        # irrigated electrode, bioheat equation, 100 C limit
python scripts/ext3_inductance.py       # coil inductance and supply voltage to slew the field in 100 ms
python scripts/ext4_flexible_shaft.py   # flexible-beam shaft: tip trajectory
```
