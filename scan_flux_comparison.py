"""
scan_flux_comparison.py -- true vs reconstructed flux over many fluxes and timing settings.

For every (flux, irradiation/wait/count times) point the simulated 411.8 keV yield gives the
peak area C an HPGe would record. C is then drawn from a Poisson distribution (one
"experiment" per point), fed to gold_foil.analyze_foil() with and without the automatic
foil correction, and the reconstructed flux is plotted against the true flux.

The simulation is run through ROOT only once (to count the simulated line gammas); the
scan itself is pure python and takes a second.

Usage (put this file next to compare_with_geant4.py and gold_foil_spectrum.C):
    python scan_flux_comparison.py GoldFoil_gdml_test.root --repo /path/to/Gold_Foil_experiment --n-sim 1e6

Options (defaults in brackets):
  --scenarios   ';'-separated "t_irr_h,t_wait_h,t_count_h" triples
                ["1,0.5,1;5,0.5,1;5,24,4;24,2,8"]
  --flux-min / --flux-max / --n-flux   flux grid, n/cm2/s, log-spaced [1e4, 1e9, 11]
  --eff         detector efficiency [0.02]
  --toys        Poisson experiments per point [1]
  --min-counts  skip points with fewer expected peak counts [100]
  --seed        random seed [1]
  --radius-mm / --thickness-mm / --density / --energy-eV   foil and beam; must match the simulation
  --out-prefix  output files: <prefix>.csv and <prefix>.png [scan]

Instead of a .root file you can pass a <prefix>_summary.csv written by gold_foil_spectrum.C.

What to look for
  * corrected points on the dashed line (ratio 1) within the grey band: the analysis chain is
    consistent with the simulated physics for ALL timing settings.
  * uncorrected points sit at a constant offset (= G_n * T_gamma): the size of the foil effect.
  * a trend of the ratio with t_wait, t_count or t_irr would point at the decay algebra.
  * the grey band is the statistical error of the simulation itself (common to all points).
"""
import argparse
import csv
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from compare_with_geant4 import foil_corrections, read_summary, run_root_macro  # noqa: E402


def parse_scenarios(text):
    out = []
    for item in text.split(";"):
        item = item.strip()
        if not item:
            continue
        ti, tw, tc = (float(v) for v in item.split(","))
        if ti <= 0 or tw < 0 or tc <= 0:
            sys.exit(f"bad scenario '{item}': need t_irr>0, t_wait>=0, t_count>0")
        out.append((ti, tw, tc))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="simulation .root file, or a <prefix>_summary.csv")
    ap.add_argument("--repo", default=".", help="folder containing gold_foil.py")
    ap.add_argument("--macro", default=os.path.join(HERE, "gold_foil_spectrum.C"))
    ap.add_argument("--scenarios", default="1,0.5,1;5,0.5,1;5,24,4;24,2,8")
    ap.add_argument("--flux-min", type=float, default=1e4)
    ap.add_argument("--flux-max", type=float, default=1e9)
    ap.add_argument("--n-flux", type=int, default=11)
    ap.add_argument("--eff", type=float, default=0.02)
    ap.add_argument("--toys", type=int, default=1)
    ap.add_argument("--min-counts", type=float, default=100.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n-sim", type=float, default=0.0)
    ap.add_argument("--radius-mm", type=float, default=6.35)
    ap.add_argument("--thickness-mm", type=float, default=0.1)
    ap.add_argument("--density", type=float, default=19.32)
    ap.add_argument("--energy-eV", type=float, default=0.025)
    ap.add_argument("--gamma-transmission", type=float, default=None)
    ap.add_argument("--out-prefix", default="scan")
    a = ap.parse_args()

    sys.path.insert(0, os.path.abspath(a.repo))
    try:
        import gold_foil as gf
    except ImportError:
        sys.exit(f"Cannot import gold_foil.py from {os.path.abspath(a.repo)} (use --repo)")
    from gold_foil import FoilMeasurement, PowerHistory, Q, analyze_foil

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # ---- simulated line yield: one ROOT run (scenario irrelevant, only counts gammas) ----
    if a.input.endswith(".root"):
        summary = run_root_macro(a.macro, os.path.abspath(a.input), 1.0, 0.0, 1.0, 1.0e6, 1.0,
                                 a.n_sim, gf.HALF_LIFE_AU198_S / 3600.0, a.out_prefix + "_sim")
    else:
        summary = a.input
    s = read_summary(summary)
    n_line = float(s["line_sim_gammas"])
    n_sim = float(s["simulated_neutrons"])
    mc_rel = 1.0 / math.sqrt(n_line)
    print(f"simulation: {n_line:.0f} line gammas from {n_sim:.0f} neutrons "
          f"({100*n_line/n_sim:.3f} per 100 neutrons), simulation error {100*mc_rel:.2f}%")

    # ---- foil and corrections ----
    area = math.pi * (a.radius_mm / 10.0) ** 2
    mass = a.density * area * (a.thickness_mm / 10.0)
    G_n, T_g, sigma, _ = foil_corrections(gf, a.density, a.thickness_mm, a.energy_eV,
                                          a.gamma_transmission)
    corr = G_n * T_g
    print(f"corrections: G_n = {G_n:.4f}, T_gamma = {T_g:.4f}  ->  corr = {corr:.4f}")

    lam = math.log(2.0) / gf.HALF_LIFE_AU198_S                     # 1/s
    scenarios = parse_scenarios(a.scenarios)
    fluxes = np.logspace(math.log10(a.flux_min), math.log10(a.flux_max), a.n_flux)
    rng = np.random.default_rng(a.seed)

    def analyse(C, t_cnt, t_wait, history, c):
        foil = FoilMeasurement(
            C=Q(C, math.sqrt(C)), t_live=t_cnt, t_real=t_cnt, t_trans=Q(t_wait, 0.01*t_wait),
            eps=Q(a.eff, 0.01*a.eff), mass_g=Q(mass, 0.01*mass), corr=Q(c, 0.001),
            i_gamma=Q(gf.I_GAMMA_411, 0.0), half_life_s=Q(gf.HALF_LIFE_AU198_S, 0.0))
        return analyze_foil(foil, history, Q(sigma.v, 0.0)).flux_ref

    # ---- scan ----
    rows = []
    skipped = 0
    for si, (ti_h, tw_h, tc_h) in enumerate(scenarios):
        ti, tw, tc = ti_h * 3600.0, tw_h * 3600.0, tc_h * 3600.0
        history = PowerHistory.constant(ti)
        # decay factors for a constant-rate irradiation (independent of gold_foil.py)
        A_irr = -math.expm1(-lam * ti) / (lam * ti)
        F_dec = math.exp(-lam * tw) * (-math.expm1(-lam * tc))
        for phi in fluxes:
            n_neut = phi * area * ti
            C_exp = (n_neut / n_sim) * n_line * A_irr * F_dec * a.eff
            if C_exp < a.min_counts:
                skipped += 1
                continue
            for _ in range(a.toys):
                C = float(rng.poisson(C_exp))
                f0 = analyse(C, tc, tw, history, 1.0)
                f1 = analyse(C, tc, tw, history, corr)
                rows.append(dict(scenario=si, t_irr_h=ti_h, t_wait_h=tw_h, t_count_h=tc_h,
                                 flux_true=phi, C_expected=C_exp, C_observed=C,
                                 flux_nocorr=f0.v, err_nocorr=f0.s, flux_corr=f1.v, err_corr=f1.s,
                                 ratio_nocorr=f0.v / phi, ratio_corr=f1.v / phi))
    if not rows:
        sys.exit("No points left: lower --min-counts or raise the fluxes/efficiency.")
    if skipped:
        print(f"skipped {skipped} grid points with fewer than {a.min_counts:g} expected peak counts")

    csv_path = a.out_prefix + ".csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---- summary per scenario (inverse-variance weighted, counting errors) ----
    def wmean(r, key):
        y = np.array([x[key] for x in r])
        e = np.array([x["err_corr" if key == "ratio_corr" else "err_nocorr"] / x["flux_true"] for x in r])
        w = 1.0 / e**2
        m = np.sum(w * y) / np.sum(w)
        chi2 = np.sum(w * (y - m) ** 2)
        return m, 1.0 / math.sqrt(np.sum(w)), chi2 / max(len(y) - 1, 1)

    print(f"\n{'scenario (irr/wait/count h)':28s}{'points':>7s}{'no corr':>10s}"
          f"{'corr':>10s}{'+/- stat':>10s}{'chi2/ndf':>10s}")
    means = []
    for si, (ti_h, tw_h, tc_h) in enumerate(scenarios):
        r = [x for x in rows if x["scenario"] == si]
        name = f"{ti_h:g} / {tw_h:g} / {tc_h:g}"
        if not r:
            print(f"{name:28s}{0:>7d}   (no points above --min-counts)")
            continue
        m0, _, _ = wmean(r, "ratio_nocorr")
        m1, e1, c1 = wmean(r, "ratio_corr")
        means.append((m1, e1))
        print(f"{name:28s}{len(r):>7d}{m0:>10.4f}{m1:>10.4f}{e1:>10.5f}{c1:>10.2f}")
    allm, alle, allc = wmean(rows, "ratio_corr")
    spread = max(m for m, _ in means) - min(m for m, _ in means)
    print(f"\nall points, corrected: reco/true = {allm:.4f} +/- {alle:.5f} (counting), "
          f"offset {100*(allm-1):+.2f}% = {(allm-1)/mc_rel:+.1f} sigma of the simulation error ({100*mc_rel:.2f}%)")
    print(f"spread between scenarios (timing settings): {100*spread:.3f}%")
    print("chi2/ndf ~ 1 means the point-to-point scatter matches the counting error that "
          "analyze_foil() reports.")

    # ---- plot ----
    cmap = plt.get_cmap("tab10")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))
    for si, (ti_h, tw_h, tc_h) in enumerate(scenarios):
        r = [x for x in rows if x["scenario"] == si]
        if not r:
            continue
        col = cmap(si % 10)
        lab = f"irr {ti_h:g} h, wait {tw_h:g} h, count {tc_h:g} h"
        phi = np.array([x["flux_true"] for x in r])
        for key, ekey, filled in (("flux_nocorr", "err_nocorr", False), ("flux_corr", "err_corr", True)):
            y = np.array([x[key] for x in r]); e = np.array([x[ekey] for x in r])
            ax1.errorbar(phi, y, yerr=e, fmt="o", ms=5, color=col,
                         mfc=col if filled else "none", label=lab if filled else None)
            ax2.errorbar(phi, y / phi, yerr=e / phi, fmt="o", ms=5, color=col,
                         mfc=col if filled else "none")
    lo, hi = a.flux_min * 0.5, a.flux_max * 2
    ax1.plot([lo, hi], [lo, hi], "k--", lw=1, label="reco = true")
    ax1.set_xscale("log"); ax1.set_yscale("log")
    ax1.set_xlim(lo, hi); ax1.set_ylim(lo * 0.8, hi)
    ax1.set_xlabel("true flux [n/cm$^2$/s]"); ax1.set_ylabel("reconstructed flux [n/cm$^2$/s]")
    ax1.set_title("flux from gold_foil.py vs true flux")
    ax1.legend(fontsize=8, loc="upper left")
    ax2.axhline(1.0, color="k", ls="--", lw=1)
    ax2.axhspan(1 - mc_rel, 1 + mc_rel, color="0.85", zorder=0, label="simulation error")
    ax2.set_xscale("log")
    ax2.set_xlabel("true flux [n/cm$^2$/s]"); ax2.set_ylabel("reconstructed / true")
    ax2.set_title(f"open: no correction   filled: corr = {corr:.4f}\n"
                  f"(G$_n$ = {G_n:.4f}, T$_\\gamma$ = {T_g:.4f})")
    ax2.legend(fontsize=8, loc="center right")
    fig.suptitle(f"{a.radius_mm:g} mm radius, {a.thickness_mm:g} mm Au foil, E$_n$ = {a.energy_eV:g} eV, "
                 f"efficiency {a.eff:g}", fontsize=10)
    fig.tight_layout()
    png = a.out_prefix + ".png"
    fig.savefig(png, dpi=150)
    print(f"\nWrote {csv_path}, {png}")


if __name__ == "__main__":
    main()
