"""Checks for the bonus extensions (emlab/extensions.py)."""
import numpy as np
import pytest
from emlab import extensions as E
from emlab.geometry import CoilPair, AblationSettings


def test_inductance_matches_thin_ring_estimate():
    c = CoilPair()
    assert E.coil_inductance(c) == pytest.approx(E.coil_inductance_estimate(c), rel=0.05)


def test_inductance_grows_a_little_slower_than_turns_squared():
    a = E.coil_inductance(CoilPair(turns=100))
    b = E.coil_inductance(CoilPair(turns=200))
    # N^2, reduced because a bigger bundle has a larger GMD (smaller log term)
    assert 3.0 < b / a < 4.0


def test_slew_voltage_is_L_didt_plus_IR():
    c = CoilPair()
    v, vl, vr = E.slew_voltage(c, 0, 200, 0.1)
    assert v == pytest.approx(vl + vr)
    assert vl == pytest.approx(E.pair_inductance(c)[0] * 2000.0)


def test_axis_fields_at_centre():
    for ax, a in E.AXIS_RADII.items():
        b = E.axis_field(np.zeros((1, 3)), ax)[0]
        want = (4 / 5) ** 1.5 * 4e-7 * np.pi * 155 * 200 / a
        i = "xyz".index(ax)
        assert b[i] == pytest.approx(want, rel=1e-3)
        assert np.abs(np.delete(b, i)).max() < 1e-9


def test_steering_hits_requested_vector():
    cur = E.steer_to((1, 2, 2), 0.040)
    b = E.field_for_currents(cur, (0, 0, 0))
    assert b == pytest.approx(0.040 * np.array([1, 2, 2]) / 3, abs=1e-6)
    assert np.abs(cur).max() <= 200


def test_cube_diagonal_beats_axis():
    M = E.authority_matrix((0, 0, 0))
    assert E.max_field_along((1, 1, 1), M) > 1.5 * E.max_field_along((1, 0, 0), M)


def test_irrigation_moves_hot_spot_deeper_and_raises_limit():
    s = AblationSettings(cells_per_tip_radius=8)
    g, th0, m0 = E.bioheat(s, irrigated=False)
    g, th1, m1 = E.bioheat(s, irrigated=True)
    assert E.max_safe_voltage(g, th1, m1) > E.max_safe_voltage(g, th0, m0)
    assert E.thermal_summary(g, th1, m1, 15)["peak_depth"] > E.thermal_summary(g, th0, m0, 15)["peak_depth"]


def test_beam_matches_torsional_spring_angle_and_gives_trajectory():
    from emlab.steering import equilibrium_tilt
    sec = [(0.05, 5e-5)]
    th, M, k = E.beam_equilibrium(sec, np.radians(60), 0.0796)
    assert th == pytest.approx(equilibrium_tilt(np.radians(60), 0.0796), rel=1e-6)
    s, x, z, t = E.beam_shape(sec, M)
    assert t[-1] == pytest.approx(th, rel=1e-6)
    assert s[-1] == pytest.approx(np.hypot(x[-1], z[-1]) * th / (2 * np.sin(th / 2)), rel=1e-3)  # circular arc
