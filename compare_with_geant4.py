"""
compare_with_geant4.py -- one-command closure test of gold_foil.py against the Geant4 foil simulation.

The simulation is a "synthetic experiment" with a KNOWN flux. This script
  1. runs gold_foil_spectrum.C on the simulation ROOT file to get the net 411.8 keV
     peak area C an HPGe would record for your scenario,
  2. computes the foil corrections automatically
        G_n     neutron self-shielding of the foil, (1-exp(-x))/x, x = N_areal*sigma
        T_gamma 411.8 keV gamma escape fraction of the foil (photo + Compton removal;
                coherent scattering keeps the full energy so it is not counted as loss)
        corr  = G_n * T_gamma
  3. feeds C into gold_foil.analyze_foil() twice -- with corr = 1 and with the
     computed corr -- and prints both next to the true flux.

Usage
    python compare_with_geant4.py GoldFoil_gdml_test.root --flux 1e7 --repo /path/to/Gold_Foil_experiment

    all scenario options (defaults in brackets):
      --flux        TRUE neutron flux on the foil, n/cm2/s (required for a .root input)
      --t-irr-h     irradiation time, hours [5]
      --t-wait-h    EOI -> start of counting, hours [0.5]
      --t-count-h   counting time, hours [1]
      --eff         absolute full-energy-peak efficiency of the detector [0.02]
      --n-sim       neutrons simulated in the ROOT file, 0 = estimate from the file [0]
      --radius-mm / --thickness-mm / --density   foil geometry; MUST match the simulation
                    (the beam radius in the simulation must equal the foil radius)
      --energy-eV   neutron energy of the simulation [0.025]
      --out-prefix  prefix of the files written by the ROOT script [comparison]

    Instead of a .root file you may pass a <prefix>_summary.csv written earlier by
    gold_foil_spectrum.C; the scenario is then read from it.

Requires: ROOT (command `root`, or the python module), numpy; xraylib (pip install xraylib)
for T_gamma, or give --gamma-transmission.
"""
import argparse
import csv
import math
import os
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


# ----------------------------------------------------------------------------
def read_summary(path):
    d = {}
    with open(path) as fh:
        for row in csv.reader(fh):
            if len(row) == 2 and row[0] != "quantity":
                d[row[0]] = row[1]
    return d


def gamma_transmission(mu_cm, t_cm):
    """Unscattered escape probability: isotropic emission, uniform in a slab, both faces."""
    x = mu_cm * t_cm
    c = np.linspace(1e-6, 1.0, 200001)
    return float(np.trapezoid((c / x) * (1.0 - np.exp(-x / c)), c))


def foil_corrections(gf, density, thickness_mm, energy_eV, gamma_transmission_override=None):
    """
    Returns (G_n, T_gamma, sigma_eff as gold_foil.Q, text describing mu).
    G_n     = (1 - exp(-x)) / x,  x = N_areal * sigma(E)   (neutron self-shielding, normal incidence)
    T_gamma = 411.8 keV escape fraction of an ideal 4pi detector (photo + Compton removal)
    """
    t_cm = thickness_mm / 10.0
    sigma = gf.sigma_eff_monochromatic(0.28601 / math.sqrt(energy_eV))
    n_areal = density * t_cm * gf.N_AVOGADRO / gf.MOLAR_MASS_AU
    x = n_areal * sigma.v
    G_n = -math.expm1(-x) / x
    T_g, mu_txt = gamma_transmission_override, "user supplied"
    if T_g is None:
        try:
            import xraylib as xl
        except ImportError:
            sys.exit("xraylib not installed (pip install xraylib), or pass --gamma-transmission")
        mu = density * (xl.CS_Photo(79, 411.8) + xl.CS_Compt(79, 411.8))
        T_g = gamma_transmission(mu, t_cm)
        mu_txt = f"mu = {mu:.3f} /cm (xraylib, photo+Compton)"
    return G_n, T_g, sigma, mu_txt


def run_root_macro(macro, root_file, t_irr_h, t_wait_h, t_count_h, n_neutrons, eff,
                   n_sim, half_life_h, prefix):
    call = (f'{macro}("{root_file}", {t_irr_h!r}, {t_wait_h!r}, {t_count_h!r}, '
            f'{n_neutrons!r}, {eff!r}, {n_sim!r}, {half_life_h!r}, 411.8, 0.5, 0, 1200, 1, "{prefix}")')
    exe = shutil.which("root")
    if exe:
        cmd = [exe, "-l", "-b", "-q", call]
    else:  # fall back to the ROOT python module
        code = ("import ROOT; ROOT.gROOT.SetBatch(True); "
                f"ROOT.gROOT.ProcessLine({('.x ' + call)!r})")
        cmd = [sys.executable, "-c", code]
    res = subprocess.run(cmd, capture_output=True, text=True)
    summary = f"{prefix}_summary.csv"
    if res.returncode != 0 or not os.path.exists(summary):
        sys.exit("ROOT script failed:\n" + res.stdout[-2000:] + res.stderr[-2000:])
    return summary


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="simulation .root file, or a <prefix>_summary.csv")
    ap.add_argument("--repo", default=".", help="folder containing gold_foil.py")
    ap.add_argument("--macro", default=os.path.join(HERE, "gold_foil_spectrum.C"))
    ap.add_argument("--flux", type=float, help="TRUE flux, n/cm2/s (needed for a .root input)")
    ap.add_argument("--t-irr-h", type=float, default=5.0)
    ap.add_argument("--t-wait-h", type=float, default=0.5)
    ap.add_argument("--t-count-h", type=float, default=1.0)
    ap.add_argument("--eff", type=float, default=0.02)
    ap.add_argument("--n-sim", type=float, default=0.0)
    ap.add_argument("--radius-mm", type=float, default=6.35)
    ap.add_argument("--thickness-mm", type=float, default=0.1)
    ap.add_argument("--density", type=float, default=19.32, help="g/cm3 (Geant4 G4_Au)")
    ap.add_argument("--energy-eV", type=float, default=0.025)
    ap.add_argument("--gamma-transmission", type=float, default=None)
    ap.add_argument("--out-prefix", default="comparison")
    a = ap.parse_args()

    sys.path.insert(0, os.path.abspath(a.repo))
    try:
        import gold_foil as gf
    except ImportError:
        sys.exit(f"Cannot import gold_foil.py from {os.path.abspath(a.repo)} (use --repo)")
    from gold_foil import FoilMeasurement, PowerHistory, Q, analyze_foil, sigma_eff_monochromatic

    # ---- geometry ----
    r_cm, t_cm = a.radius_mm / 10.0, a.thickness_mm / 10.0
    area = math.pi * r_cm ** 2
    mass = a.density * area * t_cm

    # ---- step 1: peak counts from the simulation ----
    if a.input.endswith(".root"):
        if a.flux is None:
            sys.exit("--flux (true neutron flux in n/cm2/s) is required with a .root input")
        n_neut = a.flux * area * a.t_irr_h * 3600.0
        summary = run_root_macro(a.macro, os.path.abspath(a.input), a.t_irr_h, a.t_wait_h,
                                 a.t_count_h, n_neut, a.eff, a.n_sim,
                                 gf.HALF_LIFE_AU198_S / 3600.0, a.out_prefix)
    else:
        summary = a.input
    s = read_summary(summary)
    t_irr, t_wait, t_cnt = (float(s[k]) * 3600.0 for k in ("t_irr_h", "t_wait_h", "t_count_h"))
    eps = float(s["efficiency"])
    C, C_mc = float(s["line_expected_counts"]), float(s["line_mc_error"])
    phi_true = float(s["neutrons_on_foil"]) / (area * t_irr)
    if t_irr <= 0:
        sys.exit("t_irr must be > 0 for a flux comparison")
    if abs(float(s["halfLife_h"]) * 3600 - gf.HALF_LIFE_AU198_S) / gf.HALF_LIFE_AU198_S > 1e-4:
        print("WARNING: half-life used for the counts differs from gold_foil.py; "
              "rerun the ROOT script with halfLife_h = %.4f" % (gf.HALF_LIFE_AU198_S / 3600))

    # ---- step 2: corrections, automatically ----
    G_n, T_g, sigma, mu_txt = foil_corrections(gf, a.density, a.thickness_mm, a.energy_eV,
                                               a.gamma_transmission)
    corr = G_n * T_g

    # ---- step 3: run the analysis both ways ----
    history = PowerHistory.constant(t_irr)

    def run(c):
        foil = FoilMeasurement(
            C=Q(C, math.sqrt(C)), t_live=t_cnt, t_real=t_cnt, t_trans=Q(t_wait, 0.0),
            eps=Q(eps, 0.0), mass_g=Q(mass, 0.0), corr=Q(c, 0.0),
            i_gamma=Q(gf.I_GAMMA_411, 0.0), half_life_s=Q(gf.HALF_LIFE_AU198_S, 0.0))
        return analyze_foil(foil, history, Q(sigma.v, 0.0)).flux_ref

    f0, f1 = run(1.0), run(corr)
    mc = C_mc / C

    # ---- report ----
    print(f"\nFoil      : r = {a.radius_mm} mm, t = {a.thickness_mm} mm, rho = {a.density} g/cm3 "
          f"-> {mass:.5f} g, {area:.4f} cm2")
    print(f"Scenario  : {t_irr/3600:g} h irradiation, {t_wait/3600:g} h wait, {t_cnt/3600:g} h count, "
          f"efficiency {eps:g}")
    print(f"Peak area : C = {C:.6g}  (simulation error {100*mc:.2f}%)")
    print(f"Corrections: G_n = {G_n:.4f} (neutron self-shielding, sigma = {sigma.v*1e24:.2f} b)")
    print(f"             T_gamma = {T_g:.4f} (411.8 keV escape; {mu_txt})")
    print(f"             corr = G_n * T_gamma = {corr:.4f}\n")
    print(f"{'':28s}{'corr':>8s}{'flux [n/cm2/s]':>20s}{'reco/true':>12s}")
    print(f"{'true flux':28s}{'':>8s}{phi_true:>20.5g}{1.0:>12.4f}")
    print(f"{'analysis, no correction':28s}{1.0:>8.4f}{f0.v:>20.5g}{f0.v/phi_true:>12.4f}")
    print(f"{'analysis, with correction':28s}{corr:>8.4f}{f1.v:>20.5g}{f1.v/phi_true:>12.4f}")
    dev = (f1.v / phi_true - 1.0) / mc
    print(f"\nResidual with correction: {100*(f1.v/phi_true-1):+.2f}%  ({dev:+.1f} sigma of the simulation error)"
          f"  -> {'PASS' if abs(dev) < 3 else 'CHECK (> 3 sigma)'}")
    print(f"For your real analysis use:  corr = Q({corr:.4f}, <your uncertainty>)")


if __name__ == "__main__":
    main()
