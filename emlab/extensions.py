"""Bonus extensions (the four options in the handout).

Authors: Malek Albdoor, Nithya Prabakaran -- ECGR 3120, Fall 2026

  1. Three-axis coil set: steer to any direction, map authority over the volume.
  2. Irrigated electrode: bioheat equation beside the conduction problem.
  3. Coil inductance and the supply voltage needed to slew the field in 100 ms.
  4. Flexible-beam shaft: recover the tip trajectory, not only its final angle.

Everything here sits on top of the milestone code; nothing in it replaces it.
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.special import ellipe, ellipk

from . import constants as C
from .geometry import AblationSettings, CoilPair, Catheter
from .magnetostatics import coil_pair_field
from .steering import equilibrium_tilt
from . import conduction as cd
from . import thermal as th


# ===========================================================================
#  Extension 3 -- inductance and slew voltage
# ===========================================================================

def _mutual_coaxial(r1, r2, d):
    """Maxwell's formula: mutual inductance of two coaxial circles, H."""
    k2 = 4.0 * r1 * r2 / ((r1 + r2) ** 2 + d ** 2)
    k = np.sqrt(k2)
    return C.MU0 * np.sqrt(r1 * r2) * ((2.0 / k - k) * ellipk(k2) - (2.0 / k) * ellipe(k2))


def _turn_positions(coil: CoilPair):
    """Radius and axial offset of each of the N turns, bundle packed as a grid
    of square cells, one conductor per cell."""
    pitch = np.sqrt(coil.wire_area)
    n_r = int(np.ceil(np.sqrt(coil.turns)))
    n_z = int(np.ceil(coil.turns / n_r))
    ir, iz = np.meshgrid(np.arange(n_r), np.arange(n_z), indexing="ij")
    rad = coil.radius + (ir.ravel() - 0.5 * (n_r - 1)) * pitch
    off = (iz.ravel() - 0.5 * (n_z - 1)) * pitch
    return rad[:coil.turns], off[:coil.turns]


def coil_inductance(coil: CoilPair = None):
    """Self inductance of ONE navigation coil, H.

    Every turn is a filamentary circle.  L = sum of each turn's own inductance
    plus the mutual inductance of every pair of turns:

        L_self(turn) = mu0 R [ ln(8R/rho) - 2 + 1/4 ]      (round wire, radius rho)
        M(i, j)      = Maxwell's elliptic-integral formula for coaxial circles
    """
    coil = coil or CoilPair()
    R, z = _turn_positions(coil)
    rho = np.sqrt(coil.wire_area / np.pi)
    own = C.MU0 * R * (np.log(8.0 * R / rho) - 2.0 + 0.25)
    Ri, Rj = np.meshgrid(R, R, indexing="ij")
    d = z[:, None] - z[None, :]
    with np.errstate(all="ignore"):
        M = _mutual_coaxial(Ri, Rj, d)
    np.fill_diagonal(M, 0.0)
    return float(np.sum(own) + np.sum(M))


def coil_inductance_estimate(coil: CoilPair = None):
    """Independent thin-ring estimate  L = mu0 N^2 a [ln(8a/GMD) - 2], with the
    geometric mean distance of the rectangular bundle cross-section
    GMD = 0.2235 (b + c).  Used only as a cross-check."""
    coil = coil or CoilPair()
    pitch = np.sqrt(coil.wire_area)
    n_r = int(np.ceil(np.sqrt(coil.turns)))
    n_z = int(np.ceil(coil.turns / n_r))
    gmd = 0.2235 * (n_r * pitch + n_z * pitch)
    return C.MU0 * coil.turns ** 2 * coil.radius * (np.log(8.0 * coil.radius / gmd) - 2.0)


def pair_inductance(coil: CoilPair = None):
    """Both coils in series, currents in the same sense: L_total = 2L + 2M12."""
    coil = coil or CoilPair()
    R, z = _turn_positions(coil)
    Ri, Rj = np.meshgrid(R, R, indexing="ij")
    d = coil.separation + z[None, :] - z[:, None]
    m12 = float(np.sum(_mutual_coaxial(Ri, Rj, d)))
    return 2.0 * coil_inductance(coil) + 2.0 * m12, m12


def slew_voltage(coil: CoilPair = None, i_start=0.0, i_end=None, t_slew=0.100):
    """Supply voltage for the pair (series) to ramp the current linearly from
    i_start to i_end in t_slew.  Returns (peak V, inductive part, resistive part).

        v(t) = L di/dt + R i      peak at the end of an upward ramp
    """
    coil = coil or CoilPair()
    i_end = coil.current if i_end is None else i_end
    l_tot, _ = pair_inductance(coil)
    r_tot = 2.0 * th.coil_resistance(coil)
    didt = (i_end - i_start) / t_slew
    v_ind = l_tot * didt
    v_res = r_tot * max(abs(i_start), abs(i_end))
    return v_ind + v_res, v_ind, v_res


# ===========================================================================
#  Extension 1 -- three-axis coil set
# ===========================================================================

#: radius of each pair; nested so the three pairs can physically coexist
AXIS_RADII = {"z": 0.35, "y": 0.40, "x": 0.45}
_PERM = {"x": [1, 2, 0], "y": [2, 0, 1], "z": [0, 1, 2]}


def axis_pair(axis, current=C.COIL_CURRENT):
    a = AXIS_RADII[axis]
    return CoilPair(radius=a, separation=a, current=current)


def axis_field(points, axis, current=C.COIL_CURRENT, n_seg=240):
    """Field (M, 3) of the Helmholtz pair whose axis is ``axis``."""
    pts = np.atleast_2d(points)
    perm = _PERM[axis]
    local = pts[:, perm]
    b_local = coil_pair_field(local, axis_pair(axis, current), n_seg=n_seg)
    b = np.empty_like(b_local)
    b[:, perm] = b_local
    return b


def authority_matrix(point, n_seg=240):
    """3x3 matrix at ``point``: column j is the field (T) of axis pair j at
    full current.  B = M @ c with each c_j in [-1, 1] (fraction of rated current)."""
    p = np.asarray(point, dtype=float)[None, :]
    return np.stack([axis_field(p, ax, n_seg=n_seg)[0] for ax in "xyz"], axis=1)


def max_field_along(direction, M):
    """Largest |B| the three pairs can make along ``direction`` at a point
    whose authority matrix is M, T.  Solve c = t M^-1 u and require |c_j| <= 1."""
    u = np.asarray(direction, dtype=float)
    u = u / np.linalg.norm(u)
    return 1.0 / np.max(np.abs(np.linalg.solve(M, u)))


def fibonacci_sphere(n=240):
    i = np.arange(n) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    th_ = np.pi * (1.0 + 5.0 ** 0.5) * i
    return np.stack([np.cos(th_) * np.sin(phi), np.sin(th_) * np.sin(phi), np.cos(phi)], axis=1)


def guaranteed_field(M, dirs=None):
    """Smallest max-field over all directions: the field magnitude you can
    promise in EVERY direction at this point, T."""
    dirs = fibonacci_sphere() if dirs is None else dirs
    return min(max_field_along(u, M) for u in dirs)


def steer_to(direction, b_target, point=(0.0, 0.0, 0.0), n_seg=240):
    """Currents (A) that make field b_target (T) along ``direction`` at the centre."""
    u = np.asarray(direction, dtype=float)
    u = u / np.linalg.norm(u)
    M = authority_matrix(point, n_seg)
    c = np.linalg.solve(M, b_target * u)
    return c * C.COIL_CURRENT


def field_for_currents(currents, point, n_seg=240):
    """Field vector at ``point`` for per-axis currents (A)."""
    p = np.asarray(point, dtype=float)[None, :]
    return sum(axis_field(p, ax, current=i, n_seg=n_seg)[0]
               for ax, i in zip("xyz", currents))


def tip_angle_for_direction(direction, b_mag, catheter: Catheter = None):
    """Tip tilt from the shaft axis (+z) when the field of magnitude b_mag points
    along ``direction``: same torque balance as milestone 2 with the polar angle
    of the direction as the command.  Azimuth follows the field."""
    u = np.asarray(direction, dtype=float)
    u = u / np.linalg.norm(u)
    psi = float(np.arccos(np.clip(u[2], -1, 1)))
    return psi, equilibrium_tilt(psi, b_mag, catheter)


# ===========================================================================
#  Extension 2 -- irrigated electrode, bioheat equation
# ===========================================================================

K_TISSUE = 0.56          # W/(m K)  myocardium thermal conductivity (literature)
RHO_C_BLOOD = 3.6e6      # J/(m^3 K)
PERFUSION = 0.005        # 1/s  myocardial perfusion rate  (ASSUMED, range 0.001-0.01)
T_BLOOD = 37.0           # C
T_LESION = 50.0          # C  irreversible-damage isotherm used as the lesion
T_STEAM = 100.0          # C  steam-pop limit


def _assemble_heat(grid, g_r, g_z, fixed, fixed_values, diag_extra, rhs):
    nr, nz = grid["nr"], grid["nz"]
    idx = np.arange(nr * nz).reshape(nr, nz)
    rows, cols, vals = [], [], []
    diag = np.array(diag_extra, dtype=float).ravel().copy()

    def add_face(a, b, g):
        a, b, gg = a.ravel(), b.ravel(), g.ravel()
        rows.extend([a, b]); cols.extend([b, a]); vals.extend([-gg, -gg])
        np.add.at(diag, a, gg); np.add.at(diag, b, gg)

    add_face(idx[:-1, :], idx[1:, :], g_r)
    add_face(idx[:, :-1], idx[:, 1:], g_z)
    A = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(nr * nz, nr * nz)).tocsr() + sp.diags(diag)
    f = fixed.ravel()
    b = rhs.ravel() - A[:, f] @ fixed_values.ravel()[f]
    x = np.zeros(nr * nz)
    x[f] = fixed_values.ravel()[f]
    x[~f] = spla.spsolve(A[~f][:, ~f].tocsc(), b[~f])
    return x.reshape(nr, nz)


def bioheat(settings: AblationSettings = None, irrigated=True, perfusion=PERFUSION):
    """Steady Pennes bioheat on the milestone-4 grid, returned for UNIT drive.

        div(k grad T) - w (T - T_b) + q = 0 ,   q = sigma |E|^2  (from milestone 4)

    Blood (z > 0) is held at T_b (it is flowing).  The far shell is at T_b.
    irrigated=True holds the electrode surface at T_b (the saline-cooled tip);
    irrigated=False makes the electrode an adiabatic body (worst case).

    The problem is linear and q scales as V^2, so the result is returned as the
    temperature rise per volt-squared; multiply by V^2 for any drive.
    Returns (grid, theta [K/V^2], masks).
    """
    s = settings or AblationSettings()
    sol = cd.solve(s)
    grid, sigma, v = sol["grid"], sol["sigma"], sol["v"]
    q = cd.power_density(v, sigma, grid, s) / s.voltage ** 2          # W/m^3 per V^2
    electrode = cd.electrode_mask(grid, s)
    tissue = (grid["Z"] < 0.0) & ~electrode
    k_map = np.full(sigma.shape, K_TISSUE)
    g_r, g_z = cd.face_conductances(k_map, grid)
    # an adiabatic electrode: kill every face that touches it
    if not irrigated:
        g_r = g_r.copy(); g_z = g_z.copy()
        g_r[electrode[:-1, :] | electrode[1:, :]] = 0.0
        g_z[electrode[:, :-1] | electrode[:, 1:]] = 0.0
    fixed = cd.far_boundary_mask(grid, s) | (grid["Z"] >= 0.0) & ~electrode
    if irrigated:
        fixed = fixed | electrode
    else:
        fixed = fixed | electrode          # isolated nodes, value irrelevant
    w = perfusion * RHO_C_BLOOD
    diag = np.where(tissue, w * grid["volume"], 0.0)
    rhs = np.where(tissue, (q + 0.0) * grid["volume"], 0.0)
    # work with rise above blood: dT; perfusion term w*dT, fixed nodes dT=0
    dT = _assemble_heat(grid, g_r, g_z, fixed, np.zeros_like(sigma), diag, rhs)
    return grid, dT, {"tissue": tissue, "electrode": electrode}


def thermal_summary(grid, theta, masks, voltage):
    """Peak temperature, lesion volume (> 50 C) and the depth of the hot spot."""
    dT = theta * voltage ** 2
    T = T_BLOOD + dT
    tissue = masks["tissue"]
    Tt = np.where(tissue, T, -np.inf)
    i, j = np.unravel_index(np.argmax(Tt), Tt.shape)
    lesion = tissue & (T > T_LESION)
    return {"peak": float(Tt.max()),
            "peak_depth": float(-grid["Z"][i, j]),
            "peak_r": float(grid["R"][i, j]),
            "lesion_volume": float(np.sum(grid["volume"][lesion])),
            "T": T}


def max_safe_voltage(grid, theta, masks):
    """Drive at which the peak tissue temperature reaches the steam limit, V."""
    th_max = float(np.max(np.where(masks["tissue"], theta, 0.0)))
    return float(np.sqrt((T_STEAM - T_BLOOD) / th_max))


# ===========================================================================
#  Extension 4 -- flexible-beam shaft
# ===========================================================================

def beam_curvature_compliance(length, ei):
    """Total compliance  integral ds/EI(s) for a shaft given as a list of
    (section length, EI) pairs.  ``length`` is ignored if ei is a list."""
    return sum(l / e for l, e in ei)


def beam_shape(sections, moment, n=200):
    """Centre line of a cantilever loaded only by a tip moment (uniform field,
    so no tip force).  sections = [(length, EI), ...] from the fixed end.
    Curvature is kappa(s) = M/EI(s); the shape follows exactly (large
    deflection, no small-angle approximation).  Returns s, x, z, theta."""
    s = [0.0]; theta = [0.0]
    for length, ei in sections:
        ss = np.linspace(0.0, length, n)[1:]
        theta.extend(theta[-1] + moment * ss / ei)
        s.extend(s[-1] + ss)
    s = np.array(s); theta = np.array(theta)
    ds = np.diff(s)
    xm = np.sin(0.5 * (theta[1:] + theta[:-1])) * ds
    zm = np.cos(0.5 * (theta[1:] + theta[:-1])) * ds
    return s, np.concatenate([[0], np.cumsum(xm)]), np.concatenate([[0], np.cumsum(zm)]), theta


def beam_equilibrium(sections, commanded, b_magnitude, magnet=None):
    """Tip angle and moment for a flexible shaft.  A tip moment M bends the
    shaft by theta_tip = M * compliance, so the shaft is a torsional spring of
    stiffness 1/compliance in the torque balance, solved as in milestone 2.
    Returns theta_tip, M, equivalent stiffness k_eq."""
    from .geometry import TipMagnet
    magnet = magnet or TipMagnet()
    k_eq = 1.0 / beam_curvature_compliance(None, sections)
    theta = equilibrium_tilt(commanded, b_magnitude, Catheter(magnet, k_eq))
    return theta, k_eq * theta, k_eq
