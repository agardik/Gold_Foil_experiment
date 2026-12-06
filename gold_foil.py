"""
gold_foil.py -- absolute neutron flux from Au-198 foil activation.

Chain (see Raffle 1959; CROCUS protocol Eq. 5-8; Arnqvist Eq. 18-19):

    C (411.8 keV net peak area)
      -> A_avg   = C / (eps * I_gamma * t_live)           mean activity during counting
      -> A_start = A_avg * lam*t_real / (1 - exp(-lam*t_real))   activity at start of counting
      -> A_EOI   = A_start * exp(+lam*t_trans)             activity at end of irradiation
      -> Phi_ref = A_EOI / (N * sigma_eff * corr * Sigma)  flux at reference power level (p = 1)

with Sigma = lam * int p(t) exp(-lam (t_EOI - t)) dt  (irradiation/decay factor from the power history).
For constant p=1 this reduces to (1 - exp(-lam t_irr)), the usual "big equation" factor.

Units: seconds, cm^2, n/cm^2/s, Bq, grams, Angstrom.
Error propagation: independent errors, added in quadrature (numerical partial derivatives).

CONSTANTS BELOW ARE DEFAULTS -- verify against ENSDF/DDEP and IRDFF-II before real use.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np

# ----------------------------------------------------------------------------
# Constants (VERIFY against evaluated data before using on real data)
# ----------------------------------------------------------------------------
N_AVOGADRO = 6.02214076e23
MOLAR_MASS_AU = 196.96657            # g/mol, Au-197 (100% natural abundance)
HALF_LIFE_AU198_S = 2.6941 * 86400.0
I_GAMMA_411 = 0.9562                 # 411.8 keV emission probability
SIGMA0_AU = 98.65e-24                # cm^2, (n,gamma) at 2200 m/s (0.0253 eV)
LAMBDA0_A = 1.798                    # Angstrom, wavelength of 2200 m/s neutrons
G_WESTCOTT_AU_20C = 1.005            # approximate; ~1 for cold neutrons


# ----------------------------------------------------------------------------
# Value with uncertainty
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Q:
    """A value with a 1-sigma uncertainty (absolute)."""
    v: float
    s: float = 0.0

    @property
    def rel(self) -> float:
        return self.s / abs(self.v) if self.v != 0 else float("nan")

    def __repr__(self) -> str:
        return f"{self.v:.6g} ± {self.s:.3g} ({100*self.rel:.2f}%)"


def propagate(
    f: Callable[..., float], params: Dict[str, Q]
) -> Tuple[float, float, Dict[str, float]]:
    """
    Quadrature error propagation for independent inputs.

    f is called as f(**{name: value}). Partial derivatives are taken numerically
    (central difference with a step of 1e-4 sigma). Returns
    (value, sigma, {name: absolute contribution to sigma}).
    """
    vals = {k: q.v for k, q in params.items()}
    y0 = f(**vals)
    contrib: Dict[str, float] = {}
    for k, q in params.items():
        if q.s == 0.0:
            contrib[k] = 0.0
            continue
        h = 1e-4 * q.s
        up = dict(vals); up[k] = q.v + h
        dn = dict(vals); dn[k] = q.v - h
        dfdx = (f(**up) - f(**dn)) / (2.0 * h)
        contrib[k] = abs(dfdx) * q.s
    sigma = float(np.sqrt(sum(c * c for c in contrib.values())))
    return y0, sigma, contrib


# ----------------------------------------------------------------------------
# Power / flux history (swap analytic step for a CSV file)
# ----------------------------------------------------------------------------
class PowerHistory:
    """
    Relative flux shape p(t), in seconds, defined on breakpoints t[0..n].
    The LAST time t[-1] is the end of irradiation (EOI).

    mode="step"   : p is constant = level[i] on [t[i], t[i+1]]   (len(level) == n)
    mode="linear" : p is linearly interpolated between samples    (len(level) == n+1)

    Levels are in arbitrary units; flux results refer to p = 1 ("reference level"),
    e.g. normalise to nominal beam power or to the mean monitor rate.
    """

    def __init__(self, t: Sequence[float], level: Sequence[float], mode: str = "step"):
        self.t = np.asarray(t, dtype=float)
        self.level = np.asarray(level, dtype=float)
        self.mode = mode
        if np.any(np.diff(self.t) <= 0):
            raise ValueError("times must be strictly increasing")
        n = len(self.t)
        if mode == "step" and len(self.level) != n - 1:
            raise ValueError("step mode needs len(level) == len(t) - 1")
        if mode == "linear" and len(self.level) != n:
            raise ValueError("linear mode needs len(level) == len(t)")
        if mode not in ("step", "linear"):
            raise ValueError("mode must be 'step' or 'linear'")

    # -- constructors -------------------------------------------------------
    @classmethod
    def constant(cls, duration_s: float, level: float = 1.0) -> "PowerHistory":
        return cls([0.0, duration_s], [level], "step")

    @classmethod
    def from_steps(cls, steps: Sequence[Tuple[float, float, float]]) -> "PowerHistory":
        """
        Analytic step history from [(t_start, t_stop, level), ...].
        Gaps between steps are filled with level 0. EOI = last t_stop.
        """
        steps = sorted(steps)
        t = [steps[0][0]]
        lev = []
        for a, b, p in steps:
            if a > t[-1]:
                lev.append(0.0)
                t.append(a)
            lev.append(p)
            t.append(b)
        return cls(t, lev, "step")

    @classmethod
    def from_csv(cls, path: str, mode: str = "step", time_scale: float = 1.0,
                 level_scale: float = 1.0) -> "PowerHistory":
        """
        CSV with two columns: time, level (header optional, '#' comments ok).
        step mode  : row i gives the level held from time_i until time_{i+1};
                     the level in the LAST row is ignored (its time is the EOI).
        linear mode: rows are samples; interpolated linearly; last time = EOI.
        time_scale converts the file's time unit to seconds (e.g. 3600 for hours).
        """
        ts, ps = [], []
        with open(path, newline="") as fh:
            for row in csv.reader(fh):
                if not row or row[0].strip().startswith("#"):
                    continue
                try:
                    ts.append(float(row[0]) * time_scale)
                    ps.append(float(row[1]) * level_scale)
                except ValueError:
                    continue  # header line
        t = np.array(ts)
        p = np.array(ps)
        if mode == "step":
            return cls(t, p[:-1], "step")
        return cls(t, p, "linear")

    def to_csv(self, path: str) -> None:
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["# time_s", "level"])
            if self.mode == "step":
                for ti, pi in zip(self.t[:-1], self.level):
                    w.writerow([ti, pi])
                w.writerow([self.t[-1], 0.0])
            else:
                for ti, pi in zip(self.t, self.level):
                    w.writerow([ti, pi])

    # -- integrals ----------------------------------------------------------
    @property
    def t_eoi(self) -> float:
        return float(self.t[-1])

    @property
    def duration(self) -> float:
        return float(self.t[-1] - self.t[0])

    def integral(self) -> float:
        """int p dt  (level * seconds)."""
        if self.mode == "step":
            return float(np.sum(self.level * np.diff(self.t)))
        return float(np.trapezoid(self.level, self.t))

    def mean_level(self) -> float:
        return self.integral() / self.duration

    def decay_weighted(self, lam: float) -> float:
        """
        Sigma = lam * int p(t) exp(-lam (t_EOI - t)) dt   (analytic, per segment).
        This is the irradiation+decay factor: A_EOI = N sigma Phi_ref * Sigma.
        For constant p = 1 it equals 1 - exp(-lam T).
        """
        T = self.t_eoi
        total = 0.0
        for i in range(len(self.t) - 1):
            a, b = self.t[i], self.t[i + 1]
            L = b - a
            if self.mode == "step":
                p = self.level[i]
                total += p * (np.exp(-lam * (T - b)) - np.exp(-lam * (T - a))) / lam
            else:
                p0 = self.level[i]
                m = (self.level[i + 1] - p0) / L
                e = np.expm1(lam * L)  # e^{lam L} - 1
                total += np.exp(-lam * (T - a)) * (
                    p0 * e / lam + m * (L * np.exp(lam * L) / lam - e / lam**2)
                )
        return float(lam * total)


# ----------------------------------------------------------------------------
# Effective cross section
# ----------------------------------------------------------------------------
def sigma_eff_thermal(g: float = G_WESTCOTT_AU_20C, rel_unc_sigma0: float = 0.003,
                      rel_unc_g: float = 0.003) -> Q:
    """Maxwellian thermal beam: sigma_eff = g * sigma0."""
    v = g * SIGMA0_AU
    return Q(v, v * np.hypot(rel_unc_sigma0, rel_unc_g))


def sigma_eff_monochromatic(lam_A: float, rel_unc: float = 0.003) -> Q:
    """1/v law: sigma(lam) = sigma0 * lam / 1.798 A  (resonance contribution ignored)."""
    v = SIGMA0_AU * lam_A / LAMBDA0_A
    return Q(v, v * rel_unc)


def sigma_eff_from_spectrum(lam_A: np.ndarray, s_lam: np.ndarray,
                            rel_unc_sigma: float = 0.003,
                            rel_unc_shape: float = 0.0) -> Q:
    """
    sigma_eff = int s(lam) sigma(lam) dlam / int s(lam) dlam, 1/v law.
    s_lam: any relative spectral shape (e.g. TOF-monitor lambda spectrum, background-subtracted).
    rel_unc_shape: put in your own estimate of the effect of the spectrum-shape uncertainty.
    """
    lam_A = np.asarray(lam_A, float)
    s_lam = np.asarray(s_lam, float)
    num = np.trapezoid(s_lam * SIGMA0_AU * lam_A / LAMBDA0_A, lam_A)
    den = np.trapezoid(s_lam, lam_A)
    v = num / den
    return Q(v, v * np.hypot(rel_unc_sigma, rel_unc_shape))


# ----------------------------------------------------------------------------
# Foil measurement and analysis
# ----------------------------------------------------------------------------
@dataclass
class FoilMeasurement:
    """One foil, one HPGe count. Times in seconds."""
    C: Q                        # net peak area at 411.8 keV (already background-subtracted)
    t_live: float               # HPGe live time (dead-time correction)
    t_real: float               # HPGe real (clock) time of the count
    t_trans: Q                  # EOI -> start of counting
    eps: Q                      # absolute full-energy-peak efficiency at 411.8 keV (this geometry)
    mass_g: Q                   # foil mass (gold)
    corr: Q = field(default_factory=lambda: Q(1.0, 0.0))
    # multiplicative correction applied to sigma_eff: self-shielding G, epithermal, etc.
    # (G < 1 means the foil activates less than the unperturbed flux would imply -> flux is raised)
    i_gamma: Q = field(default_factory=lambda: Q(I_GAMMA_411, 0.0006))
    half_life_s: Q = field(default_factory=lambda: Q(HALF_LIFE_AU198_S, 0.0003 * 86400))
    molar_mass: float = MOLAR_MASS_AU
    abundance: float = 1.0
    label: str = ""


@dataclass
class FoilResult:
    label: str
    N_atoms: Q
    A_avg: Q                 # mean activity during counting [Bq]
    A_start: Q               # at start of counting
    A_eoi: Q                 # at end of irradiation
    A_sat_ref: Q             # saturation activity at p=1  (= N sigma Phi_ref)
    flux_ref: Q              # n/cm^2/s at reference level p=1
    flux_mean: Q             # time-averaged flux over the irradiation
    budget: Dict[str, float] # fractional contribution to flux_ref variance (sum = 1)

    def summary(self) -> str:
        lines = [f"== {self.label or 'foil'} ==",
                 f"  N_atoms   : {self.N_atoms}",
                 f"  A_avg     : {self.A_avg} Bq",
                 f"  A_EOI     : {self.A_eoi} Bq",
                 f"  A_sat(p=1): {self.A_sat_ref} Bq",
                 f"  flux(p=1) : {self.flux_ref} n/cm2/s",
                 f"  flux(mean): {self.flux_mean} n/cm2/s",
                 "  variance budget (fraction of flux_ref variance):"]
        for k, v in sorted(self.budget.items(), key=lambda kv: -kv[1]):
            if v > 1e-6:
                lines.append(f"    {k:12s} {100*v:6.2f}%")
        return "\n".join(lines)


def _activities(C, t_live, t_real, t_trans, eps, i_gamma, half_life):
    lam = np.log(2.0) / half_life
    A_avg = C / (eps * i_gamma * t_live)
    A_start = A_avg * lam * t_real / (-np.expm1(-lam * t_real))
    A_eoi = A_start * np.exp(lam * t_trans)
    return A_avg, A_start, A_eoi


def analyze_foil(
    foil: FoilMeasurement,
    history: PowerHistory,
    sigma_eff: Q,
    history_rel_unc: float = 0.0,
) -> FoilResult:
    """
    Absolute flux from one foil. history_rel_unc is a relative uncertainty on the
    power-history weighting (e.g. how well the power log tracks the true flux).
    """
    params = {
        "C": foil.C, "eps": foil.eps, "i_gamma": foil.i_gamma,
        "t_trans": foil.t_trans, "half_life": foil.half_life_s,
        "mass": foil.mass_g, "sigma_eff": sigma_eff, "corr": foil.corr,
        "hist": Q(1.0, history_rel_unc),
    }

    def A_eoi_f(C, eps, i_gamma, t_trans, half_life, **_):
        return _activities(C, foil.t_live, foil.t_real, t_trans, eps, i_gamma, half_life)[2]

    def flux_f(C, eps, i_gamma, t_trans, half_life, mass, sigma_eff, corr, hist):
        lam = np.log(2.0) / half_life
        N = mass * N_AVOGADRO / foil.molar_mass * foil.abundance
        a_eoi = _activities(C, foil.t_live, foil.t_real, t_trans, eps, i_gamma, half_life)[2]
        sig = history.decay_weighted(lam) * hist
        return a_eoi / (N * sigma_eff * corr * sig)

    flux, d_flux, contrib = propagate(flux_f, params)
    budget = {k: (c / d_flux) ** 2 if d_flux > 0 else 0.0 for k, c in contrib.items()}

    # companion quantities (each propagated with its own relevant inputs)
    N_v, N_s, _ = propagate(
        lambda mass: mass * N_AVOGADRO / foil.molar_mass * foil.abundance,
        {"mass": foil.mass_g})

    def make(idx):
        sub = {k: params[k] for k in ("C", "eps", "i_gamma", "t_trans", "half_life")}
        def f(C, eps, i_gamma, t_trans, half_life):
            return _activities(C, foil.t_live, foil.t_real, t_trans, eps, i_gamma, half_life)[idx]
        v, s, _ = propagate(f, sub)
        return Q(v, s)

    A_avg, A_start, A_eoi = make(0), make(1), make(2)
    lam_nom = np.log(2.0) / foil.half_life_s.v
    sigma_irr = history.decay_weighted(lam_nom)
    A_sat = Q(A_eoi.v / sigma_irr, A_eoi.s / sigma_irr)
    flux_q = Q(flux, d_flux)
    k = history.mean_level()
    return FoilResult(foil.label, Q(N_v, N_s), A_avg, A_start, A_eoi, A_sat,
                      flux_q, Q(flux * k, d_flux * k), budget)


# ----------------------------------------------------------------------------
# Combine foils, monitor efficiency
# ----------------------------------------------------------------------------
def weighted_mean(results: Sequence[Q], common_rel_unc: float = 0.0) -> Tuple[Q, float]:
    """
    Weighted mean of several flux determinations.
    NOTE: inputs' uncertainties are treated as independent. If foils share HPGe
    efficiency / sigma_Au, pass in the *independent* parts and add common_rel_unc
    (in quadrature) afterwards. Returns (mean, chi2/ndf).
    """
    v = np.array([r.v for r in results])
    s = np.array([r.s for r in results])
    w = 1.0 / s**2
    m = np.sum(w * v) / np.sum(w)
    sm = np.sqrt(1.0 / np.sum(w))
    chi2ndf = float(np.sum(w * (v - m) ** 2) / max(len(v) - 1, 1))
    sm_tot = float(np.hypot(sm, common_rel_unc * m))
    return Q(float(m), sm_tot), chi2ndf


def monitor_efficiency(
    n_counts: Q,
    flux_ref: Q,
    history: PowerHistory,
    area_cm2: Q,
    wavelength_fraction: Q = Q(1.0, 0.0),
    foil_transmission: Q = Q(1.0, 0.0),
    deadtime_corr: Q = Q(1.0, 0.0),
) -> Q:
    """
    Absolute monitor efficiency over the same irradiation window:

        N = eps * Phi_ref * int p dt * A * f_lambda * T_foil / DT_corr_factor

    n_counts           : monitor counts (background-subtracted) in the window / TOF bin
    wavelength_fraction: fraction of the total flux in that TOF/lambda bin (1 for integral)
    foil_transmission  : transmission of the foil if it sat in front of the monitor
    deadtime_corr      : multiplicative dead-time correction applied to the counts
    """
    ip = history.integral()

    def f(n, phi, A, frac, T, dt):
        return n * dt / (phi * ip * A * frac * T)

    v, s, _ = propagate(f, {"n": n_counts, "phi": flux_ref, "A": area_cm2,
                            "frac": wavelength_fraction, "T": foil_transmission,
                            "dt": deadtime_corr})
    return Q(v, s)


# ----------------------------------------------------------------------------
# Forward model (for closure tests / Geant4 comparison)
# ----------------------------------------------------------------------------
def expected_peak_counts(
    flux_ref: float, sigma_eff: float, mass_g: float, eps: float,
    history: PowerHistory, t_trans: float, t_live: float, t_real: float,
    corr: float = 1.0, i_gamma: float = I_GAMMA_411,
    half_life_s: float = HALF_LIFE_AU198_S, molar_mass: float = MOLAR_MASS_AU,
) -> float:
    """Inverse of analyze_foil: expected net counts in the 411.8 keV peak."""
    lam = np.log(2.0) / half_life_s
    N = mass_g * N_AVOGADRO / molar_mass
    a_eoi = N * sigma_eff * corr * flux_ref * history.decay_weighted(lam)
    a_start = a_eoi * np.exp(-lam * t_trans)
    a_avg = a_start * (-np.expm1(-lam * t_real)) / (lam * t_real)
    return a_avg * eps * i_gamma * t_live
