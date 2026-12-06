"""Self-tests for gold_foil.py. Run:  python test_gold_foil.py"""
import os
import tempfile

import numpy as np

from gold_foil import (
    HALF_LIFE_AU198_S, FoilMeasurement, PowerHistory, Q, analyze_foil,
    expected_peak_counts, monitor_efficiency, sigma_eff_monochromatic,
    sigma_eff_thermal, weighted_mean,
)

LAM = np.log(2) / HALF_LIFE_AU198_S
H = 3600.0


def test_constant_matches_big_equation():
    h = PowerHistory.constant(6 * H)
    assert np.isclose(h.decay_weighted(LAM), 1 - np.exp(-LAM * 6 * H), rtol=1e-12)


def test_steps_vs_numeric():
    h = PowerHistory.from_steps([(0, 2 * H, 1.0), (3 * H, 5 * H, 0.4), (5 * H, 8 * H, 1.2)])
    T = h.t_eoi
    tt = np.linspace(0, T, 2_000_001)
    p = np.zeros_like(tt)
    for a, b, lev in [(0, 2 * H, 1.0), (3 * H, 5 * H, 0.4), (5 * H, 8 * H, 1.2)]:
        p[(tt >= a) & (tt < b)] = lev
    num = LAM * np.trapezoid(p * np.exp(-LAM * (T - tt)), tt)
    assert np.isclose(h.decay_weighted(LAM), num, rtol=1e-4)


def test_linear_vs_numeric():
    h = PowerHistory([0, 2 * H, 5 * H, 9 * H], [0.0, 1.0, 0.5, 1.5], "linear")
    tt = np.linspace(0, h.t_eoi, 2_000_001)
    p = np.interp(tt, h.t, h.level)
    num = LAM * np.trapezoid(p * np.exp(-LAM * (h.t_eoi - tt)), tt)
    assert np.isclose(h.decay_weighted(LAM), num, rtol=1e-6)


def test_csv_roundtrip():
    h = PowerHistory.from_steps([(0, 2 * H, 1.0), (3 * H, 5 * H, 0.4)])
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "hist.csv")
        h.to_csv(path)
        h2 = PowerHistory.from_csv(path, mode="step")
    assert np.isclose(h.decay_weighted(LAM), h2.decay_weighted(LAM), rtol=1e-12)


def _foil(C, dC, **kw):
    return FoilMeasurement(
        C=Q(C, dC), t_live=3600.0, t_real=3700.0, t_trans=Q(1800.0, 5.0),
        eps=Q(0.02, 0.0006), mass_g=Q(0.0100, 0.00001), **kw)


def test_closure_exact():
    hist = PowerHistory.from_steps([(0, 4 * H, 1.0), (4 * H, 6 * H, 0.5)])
    sig = sigma_eff_thermal()
    phi_true = 3.0e7
    foil = _foil(1.0, 0.0)
    C = expected_peak_counts(phi_true, sig.v, 0.0100, 0.02, hist, 1800.0, 3600.0, 3700.0)
    foil = _foil(C, np.sqrt(C))
    res = analyze_foil(foil, hist, sig)
    assert np.isclose(res.flux_ref.v, phi_true, rtol=1e-9), res.flux_ref
    assert np.isclose(res.flux_mean.v, phi_true * hist.mean_level(), rtol=1e-9)


def test_pull_distribution():
    """Poisson toys: the pull on the flux should be ~N(0,1) (counting + eps errors)."""
    rng = np.random.default_rng(1)
    hist = PowerHistory.constant(5 * H)
    sig = sigma_eff_monochromatic(4.0)
    phi_true, eps_true = 5.0e6, 0.02
    C0 = expected_peak_counts(phi_true, sig.v, 0.0100, eps_true, hist, 1800.0, 3600.0, 3700.0)
    pulls = []
    for _ in range(3000):
        C = rng.poisson(C0)
        eps_meas = rng.normal(eps_true, 0.0006)       # efficiency known to 3%
        f = FoilMeasurement(
            C=Q(C, np.sqrt(C)), t_live=3600.0, t_real=3700.0, t_trans=Q(1800.0, 0.0),
            eps=Q(eps_meas, 0.0006), mass_g=Q(0.0100, 0.0),
            i_gamma=Q(0.9562, 0.0), half_life_s=Q(HALF_LIFE_AU198_S, 0.0))
        r = analyze_foil(f, hist, Q(sig.v, 0.0))
        pulls.append((r.flux_ref.v - phi_true) / r.flux_ref.s)
    pulls = np.array(pulls)
    print(f"  pull mean={pulls.mean():+.3f}  std={pulls.std():.3f}  (expect ~0, ~1)")
    assert abs(pulls.mean()) < 0.1 and abs(pulls.std() - 1) < 0.1


def test_monitor_efficiency_roundtrip():
    hist = PowerHistory.constant(4 * H)
    phi, A, eps_true = 2.0e7, 5.0, 3.0e-4
    n = eps_true * phi * hist.integral() * A
    e = monitor_efficiency(Q(n, np.sqrt(n)), Q(phi, 0.03 * phi), hist, Q(A, 0.0))
    assert np.isclose(e.v, eps_true, rtol=1e-9)
    assert np.isclose(e.rel, np.hypot(1 / np.sqrt(n), 0.03), rtol=1e-3)


def test_weighted_mean():
    m, chi = weighted_mean([Q(10.0, 1.0), Q(11.0, 1.0)])
    assert np.isclose(m.v, 10.5) and np.isclose(chi, 0.5)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
    # worked example with budget
    hist = PowerHistory.from_steps([(0, 4 * H, 1.0), (4 * H, 6 * H, 0.5)])
    sig = sigma_eff_thermal()
    C = expected_peak_counts(3e7, sig.v, 0.0100, 0.02, hist, 1800, 3600, 3700)
    print(analyze_foil(_foil(C, np.sqrt(C)), hist, sig, history_rel_unc=0.01).summary())
