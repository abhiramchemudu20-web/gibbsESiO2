/**
 * =====================================================================
 * monte_carlo_eutectic.cpp
 * =====================================================================
 * Fast Monte Carlo Forward Simulation for Parameter Sensitivity Analysis
 * on the MgO-MgSiO3 Eutectic Composition (MgO-SiO2 binary system).
 *
 * Replicates the nonlinear sensitivity scatter plots (Yoshi's Figure e & f)
 * across 8 model parameters:
 *   - 5 SiO2 liquid parameters:  K0, K0', alpha0, C0, d0 (anderson)  [C1 = 0]
 *   - 3 Margules mixing params:  W0, v0, s0
 *
 * CHANGES FROM THE ORIGINAL VERSION (see chat writeup for full detail):
 *   1. sio2_best / marg_best were the OLD pre-fit hardcoded guesses, not
 *      the actual optimized parameters -- the whole +/-10% search was
 *      centered on the wrong point. Now uses the real fitted values.
 *   2. eval_mu() had a `static` lazy-initialized pointer shared across
 *      all OpenMP threads -- a genuine data race. Removed `static`.
 *   3. find_bracket() returned the FIRST sign change in its scan,
 *      diverging from the find_bracket() used elsewhere in this project
 *      (which scans to the end and keeps the LAST one). Reverted to
 *      match, so this file selects the same root the rest of the
 *      codebase would for the same inputs.
 *   4. SiO2(t), MgO(p), MgSiO3(p) (and MgO(l), since its one correction
 *      parameter is never varied here) don't depend on ANY Monte Carlo
 *      parameter -- only on the fixed (T,P) data points. These are now
 *      precomputed once, serially, before the parallel region, instead
 *      of being recomputed (with a full Stixrude-file disk scan) on
 *      every single trial.
 *   5. Acceptance criterion can now use an additive Delta-chi^2 region
 *      (statistically meaningful) instead of / alongside the original
 *      flat multiplicative factor. Toggle with USE_DELTA_CHI2_CRITERION.
 *   6. calculateEutectic() reuses the periclase hint instead of a blind
 *      full-range rescan for the final T_eutectic_out evaluation.
 *   7. Thread-count + timing diagnostics added so you can see directly
 *      whether OpenMP is actually active.
 *
 * IMPORTANT: if you ever add MgO(l)'s correction parameter (A_MgO) to
 * the Monte Carlo sampling, the precomputed MgO(l) table in main() (see
 * CHANGE 4) must be removed/reverted, since it's only valid as long as
 * A_MgO is fixed across all trials.
 */

#include "./CGgibbsmin.h"
#include "./gibbse.h"
#include <fstream>
#include <iostream>
#include <iomanip>
#include <cmath>
#include <cstdlib>
#include <vector>
#include <string>
#include <functional>
#include <algorithm>
#include <limits>
#include <random>
#include <chrono>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace std;

// Thermodynamic helper: evaluate species chemical potential mu(name, T, P).
// FIX 2: no `static` -- each call builds its own tiny tensor1d, which is
// negligible next to the Molecule_Gibbs/file-I/O cost in the same call,
// and removes the cross-thread data race entirely.
double eval_mu(const std::string &name, double T, double P,
               const vector<double> &sio2_params, double A_MgO = 0.9)
{
    if (name == "SiO2(l)")
    {
        tensor1d<double> v(0.0, 6);
        for (int i = 0; i < 6; ++i) {
            v[i] = sio2_params[i];
        }
        return Molecule_Gibbs("SiO2(l)", T, P, v).getGibbsE();
    }
    else if (name == "MgO(l)")
    {
        tensor1d<double> w(0.0, 1);
        w[0] = A_MgO;
        return Molecule_Gibbs(name, T, P, w).getGibbsE();
    }
    return Molecule_Gibbs(name, T, P).getGibbsE();
}

inline double calc_W(double T, double P, const vector<double> &marg_params)
{
    return marg_params[0] + marg_params[1] * P - marg_params[2] * (T - 1500.0);
}

// Root-finding utilities (Bracket + Bisection).
// FIX 3: scans the full window and keeps the LAST sign change found,
// matching the find_bracket() used in the rest of this codebase (the
// SiO2/Margules fitters and the eutectic calculator), instead of
// returning on the first one.
bool find_bracket(const std::function<double(double)> &f, double Tmin, double Tmax,
                  double coarse_dT, double hint, bool have_hint,
                  double &bracket_lo, double &bracket_hi)
{
    if (have_hint)
    {
        double lo = std::max(Tmin, hint - 5.0 * coarse_dT);
        double hi = std::min(Tmax, hint + 5.0 * coarse_dT);
        double T_prev = lo, f_prev = f(lo);
        bool found = false;
        double blo = 0, bhi = 0;
        for (double T = lo + coarse_dT; T <= hi; T += coarse_dT)
        {
            double f_cur = f(T);
            if (f_prev * f_cur < 0.0)
            {
                blo = T_prev;
                bhi = T;
                found = true;
            }
            T_prev = T;
            f_prev = f_cur;
        }
        if (found)
        {
            bracket_lo = blo;
            bracket_hi = bhi;
            return true;
        }
    }

    bool found = false;
    double T_prev = Tmin, f_prev = f(Tmin);
    for (double T = Tmin + coarse_dT; T <= Tmax; T += coarse_dT)
    {
        double f_cur = f(T);
        if (f_prev * f_cur < 0.0)
        {
            bracket_lo = T_prev;
            bracket_hi = T;
            found = true;
        }
        T_prev = T;
        f_prev = f_cur;
    }
    return found;
}

double bisect(const std::function<double(double)> &f, double T_low, double T_high,
              double tol = 1e-2, int max_iter = 200)
{
    double f_low = f(T_low), f_high = f(T_high);
    if (f_low * f_high > 0.0) return -1.0;

    for (int i = 0; i < max_iter; ++i)
    {
        double T_mid = 0.5 * (T_low + T_high);
        double f_mid = f(T_mid);
        if (std::abs(f_mid) < tol || (T_high - T_low) < tol) return T_mid;
        if (f_low * f_mid < 0.0) {
            T_high = T_mid;
            f_high = f_mid;
        } else {
            T_low = T_mid;
            f_low = f_mid;
        }
    }
    return 0.5 * (T_low + T_high);
}

// ---------------------------------------------------------------------
// FIX 4: trial-invariant chemical potentials. SiO2(t), MgO(p), MgSiO3(p)
// and (given fixed A_MgO) MgO(l) don't depend on sio2_params/marg_params
// at all -- only on (T,P). At FIXED data points, that means the SAME
// value is recomputed from scratch, with a Stixrude-file disk scan,
// every single one of N_TRIALS times. Precomputing them once up front
// (done serially in main(), before the parallel region -- read-only
// after that, so no locking is needed) removes that redundant work.
// ---------------------------------------------------------------------
struct InvariantMu
{
    double minus, zero, plus; // at T-1, T, T+1
};

// Stage 1 Cost: Pure SiO2 Melting. Takes the precomputed SiO2(t) table;
// only SiO2(l) (which genuinely varies per trial) is computed fresh.
double costFunction_SiO2(const vector<double> &P_data, const vector<double> &T_data,
                         const vector<double> &sigma, const vector<double> &sio2_params,
                         const vector<InvariantMu> &mu_SiO2t)
{
    double psi = 0.0;
    const double derivative_step = 1.0;

    for (size_t i = 0; i < T_data.size(); ++i)
    {
        const double T = T_data[i];
        const double P = P_data[i];

        const double f0 = mu_SiO2t[i].zero  - eval_mu("SiO2(l)", T,                    P, sio2_params);
        const double fp = mu_SiO2t[i].plus  - eval_mu("SiO2(l)", T + derivative_step,  P, sio2_params);
        const double fm = mu_SiO2t[i].minus - eval_mu("SiO2(l)", T - derivative_step,  P, sio2_params);

        if (!std::isfinite(f0) || !std::isfinite(fp) || !std::isfinite(fm)) return 1e100;

        const double dfdT = (fp - fm) / (2.0 * derivative_step);
        if (std::abs(dfdT) < 1e-12) return 1e100;

        const double temperature_error = -f0 / dfdT;
        const double normalized_error = temperature_error / sigma[i];
        psi += normalized_error * normalized_error;
    }
    return psi;
}

// Stage 2 Cost: MgSiO3 Bridgmanite Congruent Melting. Takes the
// precomputed MgO(l) and MgSiO3(p) tables; only SiO2(l) is fresh.
double costFunction_Mixing(const vector<double> &P_data, const vector<double> &T_data,
                           const vector<double> &sigma, const vector<double> &sio2_params,
                           const vector<double> &marg_params,
                           const vector<InvariantMu> &mu_MgOl, const vector<InvariantMu> &mu_MgSiO3p)
{
    double psi = 0.0;
    const double dT = 1.0;
    const double xMgO = 0.5, xSiO2 = 0.5;

    for (size_t i = 0; i < T_data.size(); ++i)
    {
        double T = T_data[i], P = P_data[i];

        auto diffAt = [&](double Tq, double mu_MgOl_q, double mu_MgSiO3p_q)
        {
            double W = calc_W(Tq, P, marg_params);
            double muMg_l    = mu_MgOl_q    * R * Tq;
            double muSi_l    = eval_mu("SiO2(l)", Tq, P, sio2_params) * R * Tq;
            double muBridg_s = mu_MgSiO3p_q * R * Tq;
            return muBridg_s - muMg_l - muSi_l
                 - ((1.0 - xMgO) * W * xSiO2) - (xMgO * W * xMgO)
                 - R * Tq * log(xMgO) - R * Tq * log(xSiO2);
        };

        double f0 = diffAt(T,      mu_MgOl[i].zero,  mu_MgSiO3p[i].zero);
        double fp = diffAt(T + dT, mu_MgOl[i].plus,  mu_MgSiO3p[i].plus);
        double fm = diffAt(T - dT, mu_MgOl[i].minus, mu_MgSiO3p[i].minus);

        if (!std::isfinite(f0) || !std::isfinite(fp) || !std::isfinite(fm)) return 1e100;

        double dfdT = (fp - fm) / (2.0 * dT);
        if (std::abs(dfdT) < 1e-12) return 1e100;

        double temperature_error = -f0 / dfdT;
        double normalized_error = temperature_error / sigma[i];
        psi += normalized_error * normalized_error;
    }
    return psi;
}

// Eutectic Composition & Temperature Solver. Not precomputed -- the
// (T,P) points visited here are adaptive (they shift with marg_params
// via W_MgSi), not a fixed grid, so there's no fixed table to build.
double periclase_T(double xMgO, double P_target, double Tmin, double Tmax, double coarse_dT,
                   const vector<double> &sio2_params, const vector<double> &marg_params,
                   double hint = 0.0, bool have_hint = false)
{
    double xSiO2 = 1.0 - xMgO;
    auto f = [&](double T)
    {
        double W_MgSi = calc_W(T, P_target, marg_params);
        double muMg_s = eval_mu("MgO(p)", T, P_target, sio2_params) * R * T;
        double muMg_l = eval_mu("MgO(l)", T, P_target, sio2_params) * R * T;
        return muMg_s - muMg_l - ((1.0 - xMgO) * W_MgSi * xSiO2) - R * T * log(xMgO);
    };

    double lo, hi;
    if (!find_bracket(f, Tmin, Tmax, coarse_dT, hint, have_hint, lo, hi)) return -1.0;
    return bisect(f, lo, hi);
}

double bridgmanite_T(double xMgO, double P_target, double Tmin, double Tmax, double coarse_dT,
                     const vector<double> &sio2_params, const vector<double> &marg_params,
                     double hint = 0.0, bool have_hint = false)
{
    double xSiO2 = 1.0 - xMgO;
    auto f = [&](double T)
    {
        double W_MgSi = calc_W(T, P_target, marg_params);
        double muMg_l = eval_mu("MgO(l)", T, P_target, sio2_params) * R * T;
        double muSi_l = eval_mu("SiO2(l)", T, P_target, sio2_params) * R * T;
        double muBridg_s = eval_mu("MgSiO3(p)", T, P_target, sio2_params) * R * T;
        return muBridg_s - muMg_l - muSi_l
               - ((1.0 - xMgO) * W_MgSi * xSiO2) - (xMgO * W_MgSi * xMgO)
               - R * T * log(xMgO) - R * T * log(xSiO2);
    };

    double lo, hi;
    if (!find_bracket(f, Tmin, Tmax, coarse_dT, hint, have_hint, lo, hi)) return -1.0;
    return bisect(f, lo, hi);
}

double calculateEutectic(double P_target, const vector<double> &sio2_params,
                         const vector<double> &marg_params, double *T_eutectic_out = nullptr)
{
    const double Tmin = 1000.0, Tmax = 12000.0, coarse_dT = 25.0, dxMgO = 0.005;
    double prevTp = 0.0, prevTb = 0.0;
    bool haveTp = false, haveTb = false;

    auto diff = [&](double xMgO)
    {
        double Tp = periclase_T(xMgO, P_target, Tmin, Tmax, coarse_dT, sio2_params, marg_params, prevTp, haveTp);
        double Tb = bridgmanite_T(xMgO, P_target, Tmin, Tmax, coarse_dT, sio2_params, marg_params, prevTb, haveTb);
        if (Tp > 0.0) { prevTp = Tp; haveTp = true; }
        if (Tb > 0.0) { prevTb = Tb; haveTb = true; }

        if (Tp > 0.0 && Tb > 0.0) return Tp - Tb;
        return std::numeric_limits<double>::quiet_NaN();
    };

    double xLo, xHi;
    if (!find_bracket(diff, 0.5 + dxMgO, 1.0, dxMgO, 0.0, false, xLo, xHi)) return -1.0;

    double xMgO_eut = bisect(diff, xLo, xHi, 1e-8);
    if (xMgO_eut <= 0.0 || xMgO_eut >= 1.0) return -1.0;

    double xSiO2_eut = 1.0 - xMgO_eut;
    if (T_eutectic_out) {
        // FIX 6: reuse the hint from the last `diff` evaluation (very
        // close to xMgO_eut already) instead of a blind full Tmin-Tmax
        // rescan for this final lookup.
        *T_eutectic_out = periclase_T(xMgO_eut, P_target, Tmin, Tmax, coarse_dT,
                                      sio2_params, marg_params, prevTp, haveTp);
    }
    return xSiO2_eut;
}

struct MCSample
{
    long long trial_id;
    double K0, K0p, alpha0, C0, d0;
    double W0, v0, s0;
    double psi_sio2, psi_mixing, psi_total;
    double norm_chi2_sio2, norm_chi2_mixing, norm_chi2_total;
    double delta_chi2_sio2, delta_chi2_mixing, delta_chi2_total;
    double xSiO2_eut, T_eut;
};

int main(int argc, char* argv[])
{
    cout << "==================================================================\n";
    cout << "  MONTE CARLO PARAMETER SENSITIVITY & EUTECTIC COMPOSITION RUNNER \n";
    cout << "==================================================================\n\n";

#ifdef _OPENMP
    cout << "OpenMP active: running with up to " << omp_get_max_threads() << " threads.\n\n";
#else
    cout << "OpenMP NOT enabled at compile time (no -fopenmp) -- running single-threaded.\n";
    cout << "Recompile with -fopenmp -O3 if this is slower than expected.\n\n";
#endif

    const double P_eutectic = 50e9; // 50 GPa

    // SiO2 Melting Data
    vector<double> P_sio2 = {
        37968000000.0, 41335800000.0, 45032800000.0, 49843700000.0, 54017200000.0,
        58734900000.0, 63746500000.0, 69501300000.0, 76625800000.0, 88610900000.0,
        97921600000.0, 104521000000.0, 114886000000.0, 134000000000.0, 136000000000.0,
        140679000000.0, 149957000000.0, 155918000000.0, 159863000000.0
    };
    vector<double> T_sio2 = {
        4910.65, 5017.78, 5098.41, 5207.01, 5298.97, 5352.47, 5414.00, 5458.49,
        5520.55, 5609.88, 5663.74, 5687.97, 5764.71, 5800.00, 5800.00, 5894.47,
        5954.92, 6001.77, 6022.84
    };
    vector<double> sigma_sio2(T_sio2.size(), 50.0);

    // MgSiO3 Bridgmanite Congruent Melting Data
    vector<double> P_mix = {
        29.0287e9, 33.979e9, 39.3875e9, 45.376e9, 50.3584e9, 55.0123e9,
        59.6178e9, 66.1752e9, 71.0533e9, 79.3605e9, 88.7205e9, 99.6712e9,
        109.093e9, 119.788e9, 128.306e9, 135.025e9, 141.94e9
    };
    vector<double> T_mix = {
        3139.66, 3352.26, 3564.90, 3744.41, 3924.47, 4050.74,
        4159.54, 4310.53, 4430.89, 4602.91, 4752.28, 4942.90,
        5086.86, 5221.79, 5336.68, 5429.46, 5501.67
    };
    vector<double> sigma_mix(T_mix.size(), 50.0);

    // ------------------------------------------------------------------
    // FIX 1: baseline parameters. These were previously the OLD pre-fit
    // guesses, centering the whole +/-10% search on the wrong point.
    // Now uses the actual optimized values.
    // ------------------------------------------------------------------
    vector<double> sio2_best = {1.639e+11,  3.4439, 2.20248e-05, 79.785, 0.0, 5.95672};
    vector<double> marg_best = {-156314, 1.48176e-06, 3.9348};

    // ------------------------------------------------------------------
    // FIX 4 (continued): precompute the trial-invariant species at the
    // fixed data points, once, serially, before anything parallel
    // starts. The sio2_best argument below is a don't-care for these
    // three species (none of them actually read it) -- it's only there
    // to satisfy eval_mu's signature.
    // ------------------------------------------------------------------
    vector<InvariantMu> mu_SiO2t(P_sio2.size());
    for (size_t i = 0; i < P_sio2.size(); ++i)
    {
        mu_SiO2t[i].minus = eval_mu("SiO2(t)", T_sio2[i] - 1.0, P_sio2[i], sio2_best);
        mu_SiO2t[i].zero  = eval_mu("SiO2(t)", T_sio2[i],       P_sio2[i], sio2_best);
        mu_SiO2t[i].plus  = eval_mu("SiO2(t)", T_sio2[i] + 1.0, P_sio2[i], sio2_best);
    }

    vector<InvariantMu> mu_MgOl_mix(P_mix.size()), mu_MgSiO3p_mix(P_mix.size());
    for (size_t i = 0; i < P_mix.size(); ++i)
    {
        mu_MgOl_mix[i].minus = eval_mu("MgO(l)", T_mix[i] - 1.0, P_mix[i], sio2_best);
        mu_MgOl_mix[i].zero  = eval_mu("MgO(l)", T_mix[i],       P_mix[i], sio2_best);
        mu_MgOl_mix[i].plus  = eval_mu("MgO(l)", T_mix[i] + 1.0, P_mix[i], sio2_best);

        mu_MgSiO3p_mix[i].minus = eval_mu("MgSiO3(p)", T_mix[i] - 1.0, P_mix[i], sio2_best);
        mu_MgSiO3p_mix[i].zero  = eval_mu("MgSiO3(p)", T_mix[i],       P_mix[i], sio2_best);
        mu_MgSiO3p_mix[i].plus  = eval_mu("MgSiO3(p)", T_mix[i] + 1.0, P_mix[i], sio2_best);
    }

    double psi_sio2_base = costFunction_SiO2(P_sio2, T_sio2, sigma_sio2, sio2_best, mu_SiO2t);
    double psi_mix_base  = costFunction_Mixing(P_mix, T_mix, sigma_mix, sio2_best, marg_best, mu_MgOl_mix, mu_MgSiO3p_mix);
    double T_eut_base = 0.0;
    double xSiO2_eut_base = calculateEutectic(P_eutectic, sio2_best, marg_best, &T_eut_base);

    cout << "--- BASELINE VALUES (at your fitted best-fit parameters) ---\n";
    cout << "SiO2 baseline Psi  : " << psi_sio2_base << "\n";
    cout << "Mixing baseline Psi: " << psi_mix_base  << "\n";
    cout << "Baseline Eutectic  : xSiO2 = " << xSiO2_eut_base << ", T = " << T_eut_base << " K\n\n";

    // Monte Carlo Settings
    const long long N_TRIALS = (argc > 1) ? std::stoll(argv[1]) : 50000;
    const double SEARCH_RADIUS = 0.20; // +/- 10%

    // ------------------------------------------------------------------
    // FIX 5: acceptance criterion. USE_DELTA_CHI2_CRITERION = true uses
    // an ADDITIVE Delta-chi^2 region (Numerical Recipes / Avni 1976
    // style): accept if (psi - psi_base) <= Delta-chi^2(p, confidence),
    // which is tied to an actual confidence level for p simultaneously-
    // varied parameters. Values below are for 68.3% ("1-sigma") joint
    // confidence; for other confidence levels or p, use a chi-squared
    // table or scipy.stats.chi2.ppf(confidence, df).
    //
    // Set to false to use your original flat multiplicative-factor
    // style instead (psi <= factor * psi_base).
    // ------------------------------------------------------------------
    const bool USE_DELTA_CHI2_CRITERION = true;

    const double DELTA_CHI2_SIO2   = 5.89; // p=5 (K0,K0',alpha0,C0,d0), 68.3% CL
    const double DELTA_CHI2_MIXING = 3.53; // p=3 (W0,v0,s0),            68.3% CL

    const double SIO2_COST_FACTOR   = 1.60; // only used if USE_DELTA_CHI2_CRITERION == false
    const double MIXING_COST_FACTOR = 1.60;

    const double MAX_PSI_SIO2   = psi_sio2_base * SIO2_COST_FACTOR;
    const double MAX_PSI_MIXING = psi_mix_base  * MIXING_COST_FACTOR;

    cout << "--- MONTE CARLO CONFIGURATION ---\n";
    cout << "Total random trials : " << N_TRIALS << "\n";
    cout << "Search radius       : +/- " << (SEARCH_RADIUS * 100.0) << "%\n";
    if (USE_DELTA_CHI2_CRITERION) {
        cout << "Acceptance          : Delta-chi^2 <= " << DELTA_CHI2_SIO2 << " (SiO2), "
             << DELTA_CHI2_MIXING << " (mixing)  [68.3% joint CL]\n\n";
    } else {
        cout << "Acceptance          : Psi <= " << SIO2_COST_FACTOR << "x / "
             << MIXING_COST_FACTOR << "x baseline\n\n";
    }

    vector<pair<double, double>> bounds(8);
    auto make_bound = [&](int idx, double val, double radius) {
        double lo = val - std::abs(val) * radius;
        double hi = val + std::abs(val) * radius;
        if (lo > hi) std::swap(lo, hi);
        bounds[idx] = {lo, hi};
    };

    make_bound(0, sio2_best[0], SEARCH_RADIUS); // K0
    make_bound(1, sio2_best[1], SEARCH_RADIUS); // K0'
    make_bound(2, sio2_best[2], SEARCH_RADIUS); // alpha0
    make_bound(3, sio2_best[3], SEARCH_RADIUS); // C0
    make_bound(4, sio2_best[5], SEARCH_RADIUS); // d0

    make_bound(5, marg_best[0], SEARCH_RADIUS); // W0
    make_bound(6, marg_best[1], SEARCH_RADIUS); // v0
    make_bound(7, marg_best[2], SEARCH_RADIUS); // s0

    vector<MCSample> survivors;
    long long count_pass_sio2 = 0, count_pass_mix = 0, count_eutectic = 0;

    auto t_start = std::chrono::steady_clock::now();

    #pragma omp parallel
    {
        #ifdef _OPENMP
        int thread_id = omp_get_thread_num();
        #else
        int thread_id = 0;
        #endif
        std::mt19937_64 rng(1337 + thread_id * 10007);
        std::uniform_real_distribution<double> dist(0.0, 1.0);

        vector<MCSample> local_survivors;
        long long local_pass_sio2 = 0, local_pass_mix = 0, local_eutectic = 0;

        #pragma omp for schedule(dynamic, 100)
        for (long long trial = 0; trial < N_TRIALS; ++trial)
        {
            double r_K0     = bounds[0].first + dist(rng) * (bounds[0].second - bounds[0].first);
            double r_K0p    = bounds[1].first + dist(rng) * (bounds[1].second - bounds[1].first);
            double r_alpha0 = bounds[2].first + dist(rng) * (bounds[2].second - bounds[2].first);
            double r_C0     = bounds[3].first + dist(rng) * (bounds[3].second - bounds[3].first);
            double r_d0     = bounds[4].first + dist(rng) * (bounds[4].second - bounds[4].first);

            double r_W0     = bounds[5].first + dist(rng) * (bounds[5].second - bounds[5].first);
            double r_v0     = bounds[6].first + dist(rng) * (bounds[6].second - bounds[6].first);
            double r_s0     = bounds[7].first + dist(rng) * (bounds[7].second - bounds[7].first);

            vector<double> trial_sio2 = {r_K0, r_K0p, r_alpha0, r_C0, 0.0, r_d0};
            vector<double> trial_marg = {r_W0, r_v0, r_s0};

            // Stage 1: Evaluate pure SiO2 cost function
            double psi_sio2 = costFunction_SiO2(P_sio2, T_sio2, sigma_sio2, trial_sio2, mu_SiO2t);
            if (!std::isfinite(psi_sio2)) continue;
            bool pass_sio2 = USE_DELTA_CHI2_CRITERION
                ? ((psi_sio2 - psi_sio2_base) <= DELTA_CHI2_SIO2)
                : (psi_sio2 <= MAX_PSI_SIO2);
            if (!pass_sio2) continue;
            local_pass_sio2++;

            // Stage 2: Evaluate mixing cost function
            double psi_mix = costFunction_Mixing(P_mix, T_mix, sigma_mix, trial_sio2, trial_marg, mu_MgOl_mix, mu_MgSiO3p_mix);
            if (!std::isfinite(psi_mix)) continue;
            bool pass_mix = USE_DELTA_CHI2_CRITERION
                ? ((psi_mix - psi_mix_base) <= DELTA_CHI2_MIXING)
                : (psi_mix <= MAX_PSI_MIXING);
            if (!pass_mix) continue;
            local_pass_mix++;

            // Stage 3: Compute Eutectic Composition
            double T_eut = 0.0;
            double xSiO2_eut = calculateEutectic(P_eutectic, trial_sio2, trial_marg, &T_eut);
            if (xSiO2_eut <= 0.0 || !std::isfinite(xSiO2_eut)) continue;
            local_eutectic++;

            MCSample s;
            s.trial_id = trial;
            s.K0 = r_K0; s.K0p = r_K0p; s.alpha0 = r_alpha0; s.C0 = r_C0; s.d0 = r_d0;
            s.W0 = r_W0; s.v0 = r_v0; s.s0 = r_s0;
            s.psi_sio2 = psi_sio2; s.psi_mixing = psi_mix; s.psi_total = psi_sio2 + psi_mix;
            s.norm_chi2_sio2 = psi_sio2 / psi_sio2_base;
            s.norm_chi2_mixing = psi_mix / psi_mix_base;
            s.norm_chi2_total = (psi_sio2 + psi_mix) / (psi_sio2_base + psi_mix_base);
            s.delta_chi2_sio2 = psi_sio2 - psi_sio2_base;
            s.delta_chi2_mixing = psi_mix - psi_mix_base;
            s.delta_chi2_total = (psi_sio2 - psi_sio2_base) + (psi_mix - psi_mix_base);
            s.xSiO2_eut = xSiO2_eut;
            s.T_eut = T_eut;

            local_survivors.push_back(s);
        }

        #pragma omp critical
        {
            count_pass_sio2 += local_pass_sio2;
            count_pass_mix  += local_pass_mix;
            count_eutectic  += local_eutectic;
            survivors.insert(survivors.end(), local_survivors.begin(), local_survivors.end());
        }
    }

    auto t_end = std::chrono::steady_clock::now();
    double elapsed_s = std::chrono::duration<double>(t_end - t_start).count();

    cout << "\n--- SIMULATION SUMMARY ---\n";
    cout << "Trials Evaluated     : " << N_TRIALS << "\n";
    cout << "Passed SiO2 Cost     : " << count_pass_sio2 << " (" << (100.0 * count_pass_sio2 / N_TRIALS) << "%)\n";
    cout << "Passed Mixing Cost   : " << count_pass_mix  << " (" << (100.0 * count_pass_mix  / N_TRIALS) << "%)\n";
    cout << "Successful Eutectic  : " << count_eutectic  << " (" << (100.0 * count_eutectic  / N_TRIALS) << "%)\n";
    cout << "Elapsed time         : " << elapsed_s << " s  ("
         << (N_TRIALS / std::max(elapsed_s, 1e-9)) << " trials/s)\n\n";

    if (survivors.empty()) {
        cerr << "Warning: No trials survived both cost filters. Consider relaxing the "
             << "acceptance threshold (DELTA_CHI2_* or *_COST_FACTOR).\n";
        return 1;
    }

    const string filename = "monte_carlo_results.csv";
    ofstream out(filename);
    out << "trial_id,K0,K0p,alpha0,C0,d0,W0,v0,s0,"
        << "psi_sio2,psi_mixing,psi_total,"
        << "norm_chi2_sio2,norm_chi2_mixing,norm_chi2_total,"
        << "delta_chi2_sio2,delta_chi2_mixing,delta_chi2_total,"
        << "xSiO2_eut,T_eut\n";

    out << setprecision(8) << scientific;
    for (const auto &s : survivors) {
        out << s.trial_id << ","
            << s.K0 << "," << s.K0p << "," << s.alpha0 << "," << s.C0 << "," << s.d0 << ","
            << s.W0 << "," << s.v0 << "," << s.s0 << ","
            << s.psi_sio2 << "," << s.psi_mixing << "," << s.psi_total << ","
            << s.norm_chi2_sio2 << "," << s.norm_chi2_mixing << "," << s.norm_chi2_total << ","
            << s.delta_chi2_sio2 << "," << s.delta_chi2_mixing << "," << s.delta_chi2_total << ","
            << s.xSiO2_eut << "," << s.T_eut << "\n";
    }
    out.close();

    cout << "Saved " << survivors.size() << " valid survivor states to " << filename << ".\n";
    return 0;
}

/* 
clang++ -std=c++11 -O3 -Xpreprocessor -fopenmp -lomp \
-I$(brew --prefix libomp)/include -L$(brew --prefix libomp)/lib \
monte_carlo_eutectic.cpp CGgibbsmin.cpp gibbse.cpp element.cpp solution.cpp initcomp.cpp massb_oxide.cpp \
-o monte_carlo_eutectic

./monte_carlo_eutectic n

python3 analyze_mc_sensitivity.py monte_carlo_results.csv
python3 analyze_partial_regression.py monte_carlo_results.csv --radius 0.20
python3 plot_monte_carlo.py
*/
