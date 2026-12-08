"""
thickness_scan_analysis.py -- foil corrections and flux closure as a function of foil thickness.

Takes the output of Run_loop_thickness.sh (one ROOT file per foil thickness) and, for every
thickness,
  1. counts the simulated 411.8 keV gammas with gold_foil_spectrum.C,
  2. computes the foil corrections G_n (neutron self-shielding) and T_gamma (411.8 keV escape),
  3. converts the simulated yield into the peak area C an HPGe would record for one fixed
     scenario (true flux, irradiation / wait / count times, efficiency),
  4. runs gold_foil.analyze_foil() with corr = 1 and with corr = G_n * T_gamma.

Plots (thickness_scan.png) and table (thickness_scan_results.csv):
  left   G_n, T_gamma and G_n*T_gamma versus thickness (curves = formulas). The points are what
         the SIMULATION says the correction is: reco/true at corr = 1 (error bar = simulation error).
  right  reconstructed / true flux versus thickness, without and with the correction.

Usage (next to compare_with_geant4.py and gold_foil_spectrum.C):
    python thickness_scan_analysis.py GoldFoil_thickness_scan --repo /path/to/Gold_Foil_experiment --flux 1e7

Options (defaults in brackets)
  scan_dir        folder written by Run_loop_thickness.sh [GoldFoil_thickness_scan]
                  (uses scan_thickness.csv there; without it, GoldFoil_t<um>um.root files are globbed)
  --flux          TRUE flux for the synthetic experiment, n/cm2/s [1e7]
  --t-irr-h / --t-wait-h / --t-count-h / --eff    scenario [5 / 0.5 / 1 / 0.02]
  --radius-mm     foil (= beam) radius used in the simulation [6.35]
  --density       g/cm3 [19.32];  --energy-eV  neutron energy of the simulation [0.025]
  --n-sim         neutrons per file if the CSV is missing (0 = estimate from the file) [0]
  --work-dir      where the ROOT script writes its per-thickness files [thickness_analysis]
  --reuse         skip the ROOT step for thicknesses already analysed in --work-dir
  --out-prefix    [thickness_scan]

The ROOT step reads each file completely; for 10^9-event files expect minutes per file
(use --reuse when you only want to change the scenario or the plot).
"""
import argparse
import csv
import glob
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from compare_with_geant4 import foil_corrections, read_summary, run_root_macro  # noqa: E402


def find_runs(scan_dir, n_sim_default):
    """Returns {thickness_um: dict(thickness_mm, root_file, events)} for finished runs."""
    runs = {}
    csv_path = os.path.join(scan_dir, "scan_thickness.csv")
    if os.path.exists(csv_path):
        with open(csv_path) as fh:
            for row in csv.DictReader(fh):
                if row["status"] != "ok":
                    continue
                f = row["root_file"]
                if not os.path.exists(f):                      # folder moved: look next to the CSV
                    f = os.path.join(scan_dir, os.path.basename(f))
                runs[int(row["thickness_um"])] = dict(
                    thickness_mm=float(row["thickness_mm"]), root_file=f, events=float(row["events"]))
    else:
        for f in glob.glob(os.path.join(scan_dir, "GoldFoil_t*um.root")):
            m = re.search(r"GoldFoil_t(\d+)um\.root$", f)
            if m:
                um = int(m.group(1))
                runs[um] = dict(thickness_mm=um / 1000.0, root_file=f, events=n_sim_default)
    return {um: r for um, r in runs.items() if os.path.exists(r["root_file"])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scan_dir", nargs="?", default="GoldFoil_thickness_scan")
    ap.add_argument("--repo", default=".", help="folder containing gold_foil.py")
    ap.add_argument("--macro", default=os.path.join(HERE, "gold_foil_spectrum.C"))
    ap.add_argument("--flux", type=float, default=1e7)
    ap.add_argument("--t-irr-h", type=float, default=5.0)
    ap.add_argument("--t-wait-h", type=float, default=0.5)
    ap.add_argument("--t-count-h", type=float, default=1.0)
    ap.add_argument("--eff", type=float, default=0.02)
    ap.add_argument("--radius-mm", type=float, default=6.35)
    ap.add_argument("--density", type=float, default=19.32)
    ap.add_argument("--energy-eV", type=float, default=0.025)
    ap.add_argument("--gamma-transmission", type=float, default=None,
                    help="override T_gamma for ALL thicknesses (default: computed per thickness)")
    ap.add_argument("--n-sim", type=float, default=0.0)
    ap.add_argument("--work-dir", default="thickness_analysis")
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--out-prefix", default="thickness_scan")
    a = ap.parse_args()

    if a.t_irr_h <= 0 or a.t_count_h <= 0 or a.t_wait_h < 0 or a.flux <= 0 or a.eff <= 0:
        sys.exit("need t_irr>0, t_count>0, t_wait>=0, flux>0, eff>0")

    sys.path.insert(0, os.path.abspath(a.repo))
    try:
        import gold_foil as gf
    except ImportError:
        sys.exit(f"Cannot import gold_foil.py from {os.path.abspath(a.repo)} (use --repo)")
    from gold_foil import FoilMeasurement, PowerHistory, Q, analyze_foil

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = find_runs(a.scan_dir, a.n_sim)
    if not runs:
        sys.exit(f"No finished runs found in '{a.scan_dir}' (need scan_thickness.csv with status ok, "
                 f"or GoldFoil_t<um>um.root files)")
    os.makedirs(a.work_dir, exist_ok=True)

    t_irr, t_wait, t_cnt = a.t_irr_h * 3600.0, a.t_wait_h * 3600.0, a.t_count_h * 3600.0
    area = math.pi * (a.radius_mm / 10.0) ** 2
    n_neut = a.flux * area * t_irr
    lam = math.log(2.0) / gf.HALF_LIFE_AU198_S
    A_irr = -math.expm1(-lam * t_irr) / (lam * t_irr)
    F_dec = math.exp(-lam * t_wait) * (-math.expm1(-lam * t_cnt))
    history = PowerHistory.constant(t_irr)

    rows = []
    for um in sorted(runs):
        r = runs[um]
        t_mm = r["thickness_mm"]
        prefix = os.path.join(a.work_dir, f"t{um}um")
        summ = prefix + "_summary.csv"
        if a.reuse and os.path.exists(summ):
            print(f"[{t_mm:g} mm] reusing {summ}")
        else:
            print(f"[{t_mm:g} mm] reading {r['root_file']} ...")
            # scenario here is irrelevant: the ROOT step only counts the simulated line gammas
            run_root_macro(a.macro, os.path.abspath(r["root_file"]), 1.0, 0.0, 1.0, 1.0e6, 1.0,
                           r["events"], gf.HALF_LIFE_AU198_S / 3600.0, prefix)
        s = read_summary(summ)
        n_line, n_sim = float(s["line_sim_gammas"]), float(s["simulated_neutrons"])
        if n_line < 100:
            print(f"   WARNING: only {n_line:.0f} line gammas at {t_mm:g} mm; error bars are large")
        mc = 1.0 / math.sqrt(max(n_line, 1.0))

        G_n, T_g, sigma, _ = foil_corrections(gf, a.density, t_mm, a.energy_eV, a.gamma_transmission)
        corr = G_n * T_g
        mass = a.density * area * (t_mm / 10.0)
        C = (n_neut / n_sim) * n_line * A_irr * F_dec * a.eff

        def analyse(c):
            foil = FoilMeasurement(
                C=Q(C, math.sqrt(C)), t_live=t_cnt, t_real=t_cnt, t_trans=Q(t_wait, 0.01*t_wait),
                eps=Q(a.eff, 0.01*a.eff), mass_g=Q(mass, 0.01*mass), corr=Q(c, 0.001),
                i_gamma=Q(gf.I_GAMMA_411, 0.0), half_life_s=Q(gf.HALF_LIFE_AU198_S, 0.0))
            return analyze_foil(foil, history, Q(sigma.v, 0.0)).flux_ref

        f0, f1 = analyse(1.0), analyse(corr)
        rows.append(dict(thickness_mm=t_mm, line_sim_gammas=n_line, simulated_neutrons=n_sim,
                         G_n=G_n, T_gamma=T_g, corr=corr,
                         sim_corr=f0.v / a.flux,              # what the simulation says corr should be
                         ratio_nocorr=f0.v / a.flux, ratio_corr=f1.v / a.flux, mc_error=mc,
                         peak_counts=C))

    # ---- table ----
    csv_path = a.out_prefix + "_results.csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"\nscenario: true flux {a.flux:g} n/cm2/s, {a.t_irr_h:g} h irradiation, {a.t_wait_h:g} h wait, "
          f"{a.t_count_h:g} h count, efficiency {a.eff:g}")
    print(f"{'t [mm]':>8s}{'G_n':>9s}{'T_gamma':>9s}{'G_n*T_g':>9s}{'sim corr':>10s}"
          f"{'reco/true':>11s}{'(corr)':>9s}{'+/- sim':>9s}{'dev [sigma]':>12s}")
    for x in rows:
        dev = (x["ratio_corr"] - 1.0) / x["mc_error"]
        print(f"{x['thickness_mm']:>8g}{x['G_n']:>9.4f}{x['T_gamma']:>9.4f}{x['corr']:>9.4f}"
              f"{x['sim_corr']:>10.4f}{x['ratio_nocorr']:>11.4f}{x['ratio_corr']:>9.4f}"
              f"{x['mc_error']:>9.4f}{dev:>+12.1f}")
    print("\n'sim corr' = reco/true at corr = 1 = the total correction the simulation implies.\n"
          "Where it differs from G_n*T_gamma by more than a few sigma, the formulas (normal-incidence\n"
          "capture-only G_n, slab T_gamma) are not adequate at that thickness.")

    # ---- plot ----
    t = np.array([x["thickness_mm"] for x in rows])
    t_curve = np.logspace(math.log10(t.min() * 0.7), math.log10(t.max() * 1.4), 60)
    Gc, Tc = [], []
    for tc in t_curve:
        g, tg, _, _ = foil_corrections(gf, a.density, tc, a.energy_eV, a.gamma_transmission)
        Gc.append(g); Tc.append(tg)
    Gc, Tc = np.array(Gc), np.array(Tc)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))
    ax1.plot(t_curve, Gc, color="C0", label="G$_n$  (neutron self-shielding)")
    ax1.plot(t_curve, Tc, color="C1", label="T$_\\gamma$  (411.8 keV escape)")
    ax1.plot(t_curve, Gc * Tc, color="k", label="G$_n$ $\\times$ T$_\\gamma$ = corr")
    ax1.errorbar(t, [x["sim_corr"] for x in rows], yerr=[x["sim_corr"] * x["mc_error"] for x in rows],
                 fmt="o", color="C3", ms=6, capsize=3, label="simulation: reco/true at corr = 1")
    ax1.set_xscale("log")
    ax1.set_xlabel("foil thickness [mm]"); ax1.set_ylabel("correction factor")
    ax1.set_title("foil corrections vs thickness")
    ax1.legend(fontsize=8, loc="lower left")
    ax1.grid(alpha=0.3)

    ax2.axhline(1.0, color="k", ls="--", lw=1)
    ax2.errorbar(t, [x["ratio_nocorr"] for x in rows], yerr=[x["ratio_nocorr"] * x["mc_error"] for x in rows],
                 fmt="o", mfc="none", color="C0", ms=7, capsize=3, label="no correction (corr = 1)")
    ax2.errorbar(t, [x["ratio_corr"] for x in rows], yerr=[x["ratio_corr"] * x["mc_error"] for x in rows],
                 fmt="o", color="C3", ms=6, capsize=3, label="corr = G$_n$ $\\times$ T$_\\gamma$")
    ax2.set_xscale("log")
    ax2.set_xlabel("foil thickness [mm]"); ax2.set_ylabel("reconstructed flux / true flux")
    ax2.set_title("flux from gold_foil.py vs true flux")
    ax2.legend(fontsize=8, loc="lower left")
    ax2.grid(alpha=0.3)

    from matplotlib.ticker import FuncFormatter
    for ax in (ax1, ax2):
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}" if v in (0.02, 0.03, 0.05, 0.2, 0.3, 0.5, 2.0) else ""))
    fig.suptitle(f"Au foil, r = {a.radius_mm:g} mm, E$_n$ = {a.energy_eV:g} eV; true flux {a.flux:.3g} n/cm$^2$/s, "
                 f"{a.t_irr_h:g} h irr, {a.t_wait_h:g} h wait, {a.t_count_h:g} h count, $\\varepsilon$ = {a.eff:g}"
                 f"   (error bars: simulation statistics)", fontsize=9)
    fig.tight_layout()
    png = a.out_prefix + ".png"
    fig.savefig(png, dpi=150)
    print(f"\nWrote {csv_path}, {png}")


if __name__ == "__main__":
    main()
