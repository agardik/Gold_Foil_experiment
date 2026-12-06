// gold_foil_spectrum.C
//
// Decay-gamma spectrum of an irradiated gold foil, from the "GammaShell" tree
// written by NeutronSource, for a chosen irradiation / transport / counting
// scenario and detector efficiency.
//
// Usage (from the folder with the ROOT file):
//   root -l -b -q 'gold_foil_spectrum.C("GoldFoil_gdml_test.root", 24, 2, 1, 1e12, 0.02)'
//
// Arguments
//   fname          ROOT file from the simulation
//   t_irr_h        irradiation time [hours]  (constant neutron rate over this time)
//   t_wait_h       transport / cooling time between end of irradiation and start
//                  of counting [hours]
//   t_count_h      counting time dt [hours]
//   nNeutrons      TOTAL number of neutrons hitting the foil during t_irr
//   efficiency     detector efficiency (0-1), applied to every gamma. Use the
//                  full-energy-peak efficiency to get peak counts.
//   nSim           number of neutrons simulated in the file (beamOn).
//                  0 = estimate from the largest event number in the file.
//   halfLife_h     198Au half-life [hours] (default 2.6941 d = 64.6584 h, the value
//                  used in gold_foil.py, so the two codes agree exactly)
//   lineE_keV      gamma line to report (default 411.8 keV)
//   lineWindow_keV half-width of the line window [keV]. The simulation has
//                  ideal energy resolution, so the line is a delta function;
//                  the window only has to be wider than its recoil shift.
//   eMin/eMax/binWidth_keV   energy axis of the spectrum
//   outPrefix      output name: <prefix>.csv, <prefix>_summary.csv, <prefix>.png
//
// Model (all stated so you can check it):
//   * Only gammas with creator process "RadioactiveDecay" are used.
//   * Every simulated neutron is statistically identical to a real one, so
//         expected counts = S * (simulated gammas), with
//         S = (nNeutrons / nSim) * A_irr * exp(-lambda*t_wait)
//                * (1 - exp(-lambda*t_count)) * efficiency
//         A_irr = (1 - exp(-lambda*t_irr)) / (lambda*t_irr)
//     A_irr is the decay during a constant-rate irradiation (-> 1 for a pulse).
//   * The number of 198Au nuclei created cancels out, so it is not needed.
//   * The decay times stored in the file are used only for consistency checks.

#include "TFile.h"
#include "TTree.h"
#include "TLeaf.h"
#include "TH1D.h"
#include "TCanvas.h"
#include "TStyle.h"
#include "TLatex.h"
#include "TString.h"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

void gold_foil_spectrum(const char* fname = "GoldFoil_gdml_test.root",
                        double t_irr_h = 1.0,
                        double t_wait_h = 1.0,
                        double t_count_h = 1.0,
                        double nNeutrons = 1.0e6,
                        double efficiency = 1.0,
                        double nSim = 0,
                        double halfLife_h = 64.6584,
                        double lineE_keV = 411.8,
                        double lineWindow_keV = 0.5,
                        double eMin_keV = 0.0,
                        double eMax_keV = 1200.0,
                        double binWidth_keV = 1.0,
                        const char* outPrefix = "gold_foil_spectrum")
{
    gStyle->SetOptStat(0);

    // ---------------- input checks ----------------
    if (t_irr_h < 0 || t_wait_h < 0 || t_count_h <= 0 || nNeutrons <= 0 ||
        efficiency <= 0 || halfLife_h <= 0 || binWidth_keV <= 0 ||
        eMax_keV <= eMin_keV) {
        std::cerr << "Invalid argument(s): need t_irr>=0, t_wait>=0, t_count>0, "
                     "nNeutrons>0, efficiency>0, halfLife>0, eMax>eMin, binWidth>0"
                  << std::endl;
        return;
    }
    if (efficiency > 1.0)
        std::cerr << "WARNING: efficiency > 1 (" << efficiency << ")" << std::endl;

    // ---------------- open file / tree ----------------
    TFile* f = TFile::Open(fname);
    if (!f || f->IsZombie()) { std::cerr << "Cannot open " << fname << std::endl; return; }
    TTree* t = (TTree*)f->Get("GammaShell");
    if (!t) { std::cerr << "Tree 'GammaShell' not found in " << fname << std::endl; return; }

    Int_t    evt = 0;
    Double_t E = 0, T = 0;
    t->SetBranchAddress("fEvent", &evt);
    t->SetBranchAddress("fEnergy_keV", &E);
    t->SetBranchAddress("fTime_ns", &T);

    // The creator-process column is stored as a char array (TLeafC) by the
    // Geant4 ROOT writer; TTreeReaderValue<std::string> cannot read that.
    // Handle both a char array and a std::string branch.
    TLeaf* leafP = t->GetLeaf("fCreatorProcessName");
    if (!leafP) { std::cerr << "Branch fCreatorProcessName not found" << std::endl; return; }
    const bool isChar = leafP->InheritsFrom("TLeafC");
    char cbuf[512] = "";
    std::string* sptr = nullptr;
    if (isChar) t->SetBranchAddress("fCreatorProcessName", cbuf);
    else        t->SetBranchAddress("fCreatorProcessName", &sptr);

    // ---------------- first pass: fill the simulated spectrum ----------------
    const int nBins = (int)std::lround((eMax_keV - eMin_keV) / binWidth_keV);
    TH1D* hSim = new TH1D("hSim", "simulated decay gammas", nBins, eMin_keV, eMax_keV);

    const Long64_t nEntries = t->GetEntries();
    Long64_t maxEvt = -1, nDecay = 0, nLine = 0, nLineWin = 0;
    double   sumTau_h = 0;

    for (Long64_t i = 0; i < nEntries; ++i) {
        t->GetEntry(i);
        if (evt > maxEvt) maxEvt = evt;

        const std::string proc = isChar ? std::string(cbuf) : *sptr;
        if (proc != "RadioactiveDecay") continue;

        ++nDecay;
        hSim->Fill(E);

        if (std::fabs(E - lineE_keV) <= lineWindow_keV) {
            ++nLine;
            const double tau_h = T / 3.6e12;           // ns -> hours
            sumTau_h += tau_h;
            if (tau_h >= t_wait_h && tau_h < t_wait_h + t_count_h) ++nLineWin;
        }
    }

    if (nDecay == 0) {
        std::cerr << "No gammas with creator process RadioactiveDecay in the file."
                  << std::endl;
        return;
    }

    // ---------------- number of simulated neutrons ----------------
    if (nSim <= 0) {
        nSim = (double)(maxEvt + 1);
        std::cout << "NOTE: nSim not given; estimated as max(fEvent)+1 = " << nSim
                  << " (lower bound; pass beamOn explicitly for exactness)" << std::endl;
    }

    // ---------------- scale factor ----------------
    const double lambda   = std::log(2.0) / halfLife_h;           // per hour
    const double A_irr    = (t_irr_h > 0) ? -std::expm1(-lambda * t_irr_h) / (lambda * t_irr_h) : 1.0;
    const double F_decay  = std::exp(-lambda * t_wait_h) * (-std::expm1(-lambda * t_count_h));
    const double S        = (nNeutrons / nSim) * A_irr * F_decay * efficiency;

    // ---------------- spectrum: CSV ----------------
    TString csvName = TString(outPrefix) + ".csv";
    {
        std::ofstream out(csvName.Data());
        out << std::setprecision(10);
        out << "bin_low_keV,bin_high_keV,bin_center_keV,sim_gammas,expected_counts,"
               "mc_error,poisson_error\n";
        for (int b = 1; b <= nBins; ++b) {
            const double n  = hSim->GetBinContent(b);
            const double c  = S * n;
            out << hSim->GetBinLowEdge(b) << ',' << hSim->GetBinLowEdge(b) + hSim->GetBinWidth(b)
                << ',' << hSim->GetBinCenter(b) << ',' << n << ',' << c << ','
                << S * std::sqrt(n) << ',' << std::sqrt(c) << '\n';
        }
    }

    // ---------------- line counts ----------------
    const double lineExpected = S * (double)nLine;
    const double lineMcErr    = S * std::sqrt((double)nLine);
    const double linePoisson  = std::sqrt(lineExpected);

    // ---------------- consistency checks (use the stored decay times) ----------------
    const double fracSim  = nLine > 0 ? (double)nLineWin / (double)nLine : 0.0;
    const double fracErr  = nLine > 0 ? std::sqrt(fracSim * (1 - fracSim) / (double)nLine) : 0.0;
    const double t12Sim_h = nLine > 0 ? std::log(2.0) * sumTau_h / (double)nLine : 0.0;
    const double t12Err_h = nLine > 0 ? t12Sim_h / std::sqrt((double)nLine) : 0.0;

    // ---------------- summary CSV ----------------
    TString sumName = TString(outPrefix) + "_summary.csv";
    {
        std::ofstream out(sumName.Data());
        out << std::setprecision(10);
        out << "quantity,value\n";
        out << "input_file," << fname << '\n';
        out << "t_irr_h," << t_irr_h << '\n';
        out << "t_wait_h," << t_wait_h << '\n';
        out << "t_count_h," << t_count_h << '\n';
        out << "neutrons_on_foil," << nNeutrons << '\n';
        out << "efficiency," << efficiency << '\n';
        out << "simulated_neutrons," << nSim << '\n';
        out << "halfLife_h," << halfLife_h << '\n';
        out << "A_irr," << A_irr << '\n';
        out << "decay_fraction_in_window," << F_decay << '\n';
        out << "scale_factor_S," << S << '\n';
        out << "line_keV," << lineE_keV << '\n';
        out << "line_window_keV," << lineWindow_keV << '\n';
        out << "line_sim_gammas," << nLine << '\n';
        out << "line_expected_counts," << lineExpected << '\n';
        out << "line_mc_error," << lineMcErr << '\n';
        out << "line_poisson_error," << linePoisson << '\n';
    }

    // ---------------- console report ----------------
    std::cout << std::setprecision(6);
    std::cout << "\n==================== gold foil decay-gamma spectrum ====================\n"
              << " file               : " << fname << "  (" << nEntries << " entries)\n"
              << " simulated neutrons : " << nSim << "\n"
              << " scenario           : " << nNeutrons << " neutrons over " << t_irr_h
              << " h, wait " << t_wait_h << " h, count " << t_count_h << " h\n"
              << " efficiency         : " << efficiency << "\n"
              << " half-life (input)  : " << halfLife_h << " h\n"
              << " A_irr              : " << A_irr << "\n"
              << " decay fraction     : " << F_decay << "  (Au198 decaying inside the counting window)\n"
              << " scale factor S     : " << S << "  (counts per simulated gamma)\n"
              << " decay gammas total : " << nDecay << " simulated  ->  "
              << S * (double)nDecay << " expected\n"
              << "\n " << lineE_keV << " keV line (+/- " << lineWindow_keV << " keV):\n"
              << "   simulated gammas : " << nLine << "\n"
              << "   EXPECTED COUNTS  : " << lineExpected << "\n"
              << "   MC error         : +/- " << lineMcErr << "   (simulation statistics)\n"
              << "   Poisson error    : +/- " << linePoisson << "   (what a real measurement would show)\n"
              << "\n consistency checks from the stored decay times:\n"
              << "   half-life from file  : " << t12Sim_h << " +/- " << t12Err_h
              << " h   (input " << halfLife_h << " h)\n"
              << "   pulse-irradiation decay fraction, file vs formula : "
              << fracSim << " +/- " << fracErr << "  vs  " << F_decay << "\n"
              << "========================================================================\n";
    if (nLine > 0 && std::fabs(t12Sim_h - halfLife_h) > 3 * t12Err_h)
        std::cout << "WARNING: half-life in the file differs from the input by more than 3 sigma\n";
    if (nLine < 100)
        std::cout << "WARNING: fewer than 100 simulated line gammas; MC error is large\n";

    // ---------------- plot ----------------
    TH1D* hExp = (TH1D*)hSim->Clone("hExp");
    hExp->Sumw2();
    hExp->Scale(S);
    hExp->SetTitle(Form("Au-198 decay gammas;E [keV];counts / %.3g keV", binWidth_keV));
    hExp->SetLineColor(kBlue + 1);
    hExp->SetLineWidth(2);

    TCanvas* c = new TCanvas("c_spec", "Gold foil decay-gamma spectrum", 1000, 650);
    c->SetLogy();
    hExp->Draw("HIST");

    TLatex tx;
    tx.SetNDC();
    tx.SetTextSize(0.032);
    tx.DrawLatex(0.45, 0.86, Form("t_{irr} = %.3g h,  t_{wait} = %.3g h,  t_{count} = %.3g h",
                                  t_irr_h, t_wait_h, t_count_h));
    tx.DrawLatex(0.45, 0.81, Form("%.3g neutrons,  #varepsilon = %.3g", nNeutrons, efficiency));
    tx.DrawLatex(0.45, 0.76, Form("%.1f keV line: %.4g #pm %.2g counts",
                                  lineE_keV, lineExpected, linePoisson));

    TString pngName = TString(outPrefix) + ".png";
    c->SaveAs(pngName.Data());

    std::cout << "Wrote: " << csvName << ", " << sumName << ", " << pngName << std::endl;
}
