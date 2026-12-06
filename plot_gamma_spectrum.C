// Usage (from the directory with the ROOT file):
//   root -l 'plot_gamma_spectrum.C("GoldFoil_gdml_test.root")'
//   root -l 'plot_gamma_spectrum.C("GoldFoil_gdml_test.root", 1.0, 5.8e3)'
//
// Arguments:
//   fname    : ROOT file written by NeutronSource
//   fwhm_keV : optional Gaussian smearing (FWHM, keV) applied to the
//              "smeared" histogram, e.g. ~1.0 for an HPGe at 412 keV.
//              0 = no smearing (the simulation has ideal resolution).
//   nAu198   : optional number of Au198 nuclei created in the run
//              (from the end-of-run "List of generated particles"),
//              used to print gammas per decay.
//
// Reads the "GammaShell" tree (fEnergy_keV, fTime_ns, fCreatorProcessName,...)

#include "TFile.h"
#include "TTree.h"
#include "TTreeReader.h"
#include "TTreeReaderValue.h"
#include "TH1D.h"
#include "TCanvas.h"
#include "TF1.h"
#include "TRandom3.h"
#include "TStyle.h"
#include "TLegend.h"
#include "TMath.h"

#include <iostream>
#include <map>
#include <string>

void plot_gamma_spectrum(const char* fname = "GoldFoil_gdml_test.root",
                         double fwhm_keV = 0.0, double nAu198 = 0.0)
{
    gStyle->SetOptStat(0);

    TFile* f = TFile::Open(fname);
    if (!f || f->IsZombie()) {
        std::cerr << "Cannot open " << fname << std::endl;
        return;
    }
    TTree* t = (TTree*)f->Get("GammaShell");
    if (!t) {
        std::cerr << "Tree 'GammaShell' not found. Contents:" << std::endl;
        f->ls();
        return;
    }
    std::cout << "GammaShell entries: " << t->GetEntries() << std::endl;

    // ---- histograms ----
    const double kLine   = 411.8;   // keV, 198Au -> 198Hg
    const double kWindow = 0.5;     // keV half-window for the peak count
    const double kT12_h  = 64.68;   // 198Au half-life in hours (reference)

    TH1D* hAll   = new TH1D("hAll",   "All gammas crossing the shell;E [keV];counts / keV", 7000, 0, 7000);
    TH1D* hDecay = new TH1D("hDecay", "Radioactive-decay gammas;E [keV];counts / keV",      1000, 0, 1000);
    TH1D* hSmear = new TH1D("hSmear", "Decay gammas, smeared;E [keV];counts / keV",         1000, 0, 1000);
    TH1D* hZoom  = new TH1D("hZoom",  "Zoom around 411.8 keV;E [keV];counts / 0.05 keV",     260, 405, 418);
    TH1D* hTime  = new TH1D("hTime",  "Emission time of 411.8 keV gammas;t [h];counts / 5 h", 100, 0, 500);

    std::map<std::string, long> byProcess;
    long nPeak = 0, nDecay = 0;
    TRandom3 rng(12345);
    const double sigma = fwhm_keV / 2.3548;

    // ---- loop ----
    TTreeReader r(t);
    TTreeReaderValue<double>      E(r, "fEnergy_keV");
    TTreeReaderValue<double>      T(r, "fTime_ns");
    TTreeReaderValue<std::string> P(r, "fCreatorProcessName");

    while (r.Next()) {
        byProcess[*P]++;
        hAll->Fill(*E);

        if (*P == "RadioactiveDecay") {
            ++nDecay;
            hDecay->Fill(*E);
            hZoom->Fill(*E);
            hSmear->Fill(sigma > 0 ? rng.Gaus(*E, sigma) : *E);
            if (TMath::Abs(*E - kLine) < kWindow) {
                ++nPeak;
                hTime->Fill(*T / 3.6e12);   // ns -> hours
            }
        }
    }

    // ---- console summary ----
    std::cout << "\nGammas by creator process:" << std::endl;
    for (auto& kv : byProcess)
        std::cout << "  " << kv.first << " : " << kv.second << std::endl;
    std::cout << "\nDecay gammas            : " << nDecay << std::endl;
    std::cout << "411.8 +/- " << kWindow << " keV (unscattered) : " << nPeak << std::endl;
    if (nAu198 > 0) {
        std::cout << "Au198 created           : " << nAu198 << std::endl;
        std::cout << "411.8 keV gammas / Au198 : " << nPeak / nAu198
                  << "  (I_gamma = 0.9562 x foil transmission)" << std::endl;
    }

    // ---- canvas ----
    TCanvas* c = new TCanvas("c", "Gold foil gamma spectrum", 1300, 900);
    c->Divide(2, 2);

    c->cd(1); gPad->SetLogy();
    hAll->SetLineColor(kBlack); hAll->Draw("HIST");

    c->cd(2); gPad->SetLogy();
    hDecay->SetLineColor(kBlue); hDecay->Draw("HIST");
    if (fwhm_keV > 0) {
        hSmear->SetLineColor(kRed); hSmear->Draw("HIST SAME");
        TLegend* leg = new TLegend(0.55, 0.75, 0.88, 0.88);
        leg->AddEntry(hDecay, "ideal", "l");
        leg->AddEntry(hSmear, Form("smeared, FWHM=%.2f keV", fwhm_keV), "l");
        leg->Draw();
    }

    c->cd(3); gPad->SetLogy();
    hZoom->SetLineColor(kBlue); hZoom->Draw("HIST");

    c->cd(4);
    hTime->SetMarkerStyle(20); hTime->Draw("E");
    if (hTime->GetEntries() > 50) {
        TF1* fexp = new TF1("fexp", "expo", 0, 500);
        hTime->Fit(fexp, "Q");
        double slope = fexp->GetParameter(1);   // per hour
        std::cout << "\nFitted 198Au half-life : " << TMath::Log(2.) / (-slope)
                  << " h  (reference " << kT12_h << " h)" << std::endl;
    }

    c->SaveAs("gamma_spectrum.png");
}
