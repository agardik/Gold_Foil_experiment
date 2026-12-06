
from gold_foil import (PowerHistory, FoilMeasurement, Q,
                       analyze_foil, sigma_eff_thermal,monitor_efficiency)

if __name__ == "__main__":

    H = 3600.0  # seconds per hour

    # 1) Irradiation history. Times in seconds from the start of irradiation.
    #    (start, stop, relative level). Here: 4 h at full power, then 2 h at half power.
    #    The last stop time is the end of irradiation (EOI).
    history = PowerHistory.from_steps([
        (0,     4*H, 1.0),
        (4*H,   6*H, 0.5),
    ])
    # Later, to use a CSV instead:
    # history = PowerHistory.from_csv("power_log.csv", mode="step", time_scale=1.0)

    # 2) What you measured with the HPGe for ONE foil.
    foil = FoilMeasurement(
        C        = Q(52300, 230),     # net peak area at 411.8 keV, and its uncertainty
        t_live   = 3600.0,            # HPGe live time (s)
        t_real   = 3700.0,            # HPGe real (clock) time of the count (s)
        t_trans  = Q(1800.0, 5.0),    # EOI -> start of counting (s), with its uncertainty
        eps      = Q(0.020, 0.0006),  # absolute peak efficiency at 411.8 keV for your counting geometry
        mass_g   = Q(0.0100, 0.00001),# foil mass (g)
        label    = "Au foil 1",
    )

    # 3) Which cross section applies to your beam.
    sigma = sigma_eff_thermal()       # thermal Maxwellian beam
    # For cold neutrons of a known wavelength: sigma_eff_monochromatic(4.0)  # Angstrom
    # With a TOF spectrum: sigma_eff_from_spectrum(lam_array, spectrum_array)

    # 4) Run it.
    res = analyze_foil(foil, history, sigma, history_rel_unc=0.01)
    print(res.summary())

    N_monitor= 1.0e6  # counts in the monitor peak, background subtracted
    eff = monitor_efficiency(
    n_counts   = Q(N_monitor, N_monitor**0.5),  # monitor counts, background subtracted
    flux_ref   = res.flux_ref,
    history    = history,
    area_cm2   = Q(5.0, 0.1),                    # beam area seen by the monitor
    )

    print("Monitor efficiency: ", eff)