/**
 * =====================================================================
 * monte_carlo_eutectic.cpp
 * =====================================================================
 * Fast Monte Carlo Forward Simulation for Parameter Sensitivity Analysis
 * on the MgO-MgSiO3 Eutectic Composition (MgO-SiO2 binary system).
 *
 * Across 8 model parameters:
 *   - 5 SiO2 liquid parameters:  K0, K0', alpha0, C0, d0 (anderson)  [C1 = 0]
 *   - 3 Margules mixing params:  W0, v0, s0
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

// Standard species chemical potential lookup (used only at startup to
// build the in-memory lookup tables before the OpenMP loop).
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

// ---------------------------------------------------------------------
// Fast in-memory evaluator for SiO2(l) matching Molecule_Gibbs::GibbsE_SiO2
// in gibbse.cpp without redundant disk I/O to Gibbs_Stixrude.txt.
// Because VP and pressureCorrection0 depend only on P (not T), computing
// them once per pressure P allows O(1) evaluations at any temperature T.
// ---------------------------------------------------------------------
struct FastSiO2LiquidAtP
{
    double Gqtz_plus_VP;
    double pCorr_over_alpha0;
    double alpha0, C0, C1;
    static constexpr double Tm0 = 4100.0;
    static constexpr double S0  = 234.367;
    static constexpr double V0  = 15.41e-6;

    static double int_VP_fast(double V0_, double P_start, double P_end,
                              double K0_, double K0d_, double T1, double alpha0_)
    {
        double V0_T = V0_ * std::exp(alpha0_ * (T1 - Tref));
        return V0_T * K0_ / (K0d_ - 1.0) *
               (std::pow(1.0 + K0d_ * P_end / K0_, 1.0 - 1.0 / K0d_) -
                std::pow(1.0 + K0d_ * P_start / K0_, 1.0 - 1.0 / K0d_));
    }

    static double int_alVdP_fast(double V0_, double P_start, double P_end,
                                 double K0_, double K0d_, double alpha0_, double d0_, double T1)
    {
        const int N = 200;
        double dP = (P_end - P_start) / double(N);
        double dS = 0.0;
        double expo = -(1.0 + d0_) / K0d_;
        double exp_T = std::exp(alpha0_ * (T1 - Tref));
        for (int i = 0; i < N; ++i)
        {
            double Pa = P_start + dP * double(i);
            double Pb = P_start + dP * double(i + 1);
            double Xa = std::pow(1.0 + K0d_ * Pa / K0_, expo) * exp_T;
            double Xb = std::pow(1.0 + K0d_ * Pb / K0_, expo) * exp_T;
            dS += alpha0_ * V0_ * (Xa + Xb) * dP / 2.0;
        }
        return dS;
    }

    FastSiO2LiquidAtP(double P, const vector<double> &sio2_params, double Gqtz_anchor)
    {
        double K0  = sio2_params[0];
        double K0d = sio2_params[1];
        alpha0     = sio2_params[2];
        C0         = sio2_params[3];
        C1         = sio2_params[4];
        double d0  = sio2_params[5];

        double VP = (P <= 40e9)
            ? int_VP_fast(2.861e-5, 25e9, P, 20.1e9, 2.46, Tm0, alpha0)
            : (int_VP_fast(2.861e-5, 25e9, 40e9, 20.1e9, 2.46, Tm0, alpha0) +
               int_VP_fast(V0, 40e9, P, K0, K0d, Tm0, alpha0));

        double pCorr = (P <= 40e9)
            ? int_alVdP_fast(2.861e-5, Patm, P, 20.1e9, 2.46, alpha0, d0, Tm0)
            : (int_alVdP_fast(2.861e-5, Patm, 40e9, 20.1e9, 2.46, alpha0, d0, Tm0) +
               int_alVdP_fast(V0, 40e9, P, K0, K0d, alpha0, d0, Tm0));

        Gqtz_plus_VP = Gqtz_anchor + VP;
        pCorr_over_alpha0 = pCorr / alpha0;
    }

    // Returns Gf in [J/mol] (equivalent to eval_mu("SiO2(l)", T, P) * R * T)
    inline double eval_Gf(double T) const
    {
        double deltaT = T - Tm0;
        double SdT = S0 * deltaT
                   + C0 * (T * std::log(T / Tm0) - T + Tm0)
                   + 0.5 * C1 * deltaT * deltaT
                   - pCorr_over_alpha0 * (std::exp(alpha0 * deltaT) - 1.0);
        return Gqtz_plus_VP - SdT;
    }

    // Returns dimensionless mu / (R * T) (equivalent to eval_mu("SiO2(l)", T, P))
    inline double eval_mu_dimless(double T) const
    {
        return eval_Gf(T) / (R * T);
    }
};

// ---------------------------------------------------------------------
// Pre-tabulated 50 GPa lookup table for trial-invariant phases in the
// eutectic solver: MgO(p), MgO(l), MgSiO3(p), and the SiO2(t) anchor.
// ---------------------------------------------------------------------
struct EutecticGrid50GPa
{
    double Tmin = 1000.0, Tmax = 12000.0, dT = 1.0;
    int N = 0;
    vector<double> mu_MgOp_RT, mu_MgOl_RT, mu_MgSiO3p_RT;
    double Gqtz_anchor = 0.0;

    void init(double P_target, const vector<double> &sio2_dummy)
    {
        N = int((Tmax - Tmin) / dT) + 1;
        mu_MgOp_RT.resize(N);
        mu_MgOl_RT.resize(N);
        mu_MgSiO3p_RT.resize(N);

        #pragma omp parallel for schedule(static)
        for (int i = 0; i < N; ++i)
        {
            double T = Tmin + i * dT;
            mu_MgOp_RT[i]    = eval_mu("MgO(p)",    T, P_target, sio2_dummy) * R * T;
            mu_MgOl_RT[i]    = eval_mu("MgO(l)",    T, P_target, sio2_dummy) * R * T;
            mu_MgSiO3p_RT[i] = eval_mu("MgSiO3(p)", T, P_target, sio2_dummy) * R * T;
        }
        Gqtz_anchor = eval_mu("SiO2(t)", 4100.0, 25e9, sio2_dummy) * R * 4100.0;
    }

    inline void interp_periclase(double T, double &muMg_s, double &muMg_l) const
    {
        double idx_f = (T - Tmin) / dT;
        int i = std::max(0, std::min(N - 2, int(idx_f)));
        double w = idx_f - i;
        muMg_s = (1.0 - w) * mu_MgOp_RT[i] + w * mu_MgOp_RT[i + 1];
        muMg_l = (1.0 - w) * mu_MgOl_RT[i] + w * mu_MgOl_RT[i + 1];
    }

    inline void interp_bridgmanite(double T, double &muMg_l, double &muBridg_s) const
    {
        double idx_f = (T - Tmin) / dT;
        int i = std::max(0, std::min(N - 2, int(idx_f)));
        double w = idx_f - i;
        muMg_l    = (1.0 - w) * mu_MgOl_RT[i]    + w * mu_MgOl_RT[i + 1];
        muBridg_s = (1.0 - w) * mu_MgSiO3p_RT[i] + w * mu_MgSiO3p_RT[i + 1];
    }
} g_eut_grid;

// Root-finding utilities (Bracket + Bisection)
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

struct InvariantMu
{
    double minus, zero, plus; // at T-1, T, T+1
};

// Stage 1 Cost: Pure SiO2 Melting (Zero disk I/O)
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

        FastSiO2LiquidAtP sio2_liq(P, sio2_params, g_eut_grid.Gqtz_anchor);

        const double f0 = mu_SiO2t[i].zero  - sio2_liq.eval_mu_dimless(T);
        const double fp = mu_SiO2t[i].plus  - sio2_liq.eval_mu_dimless(T + derivative_step);
        const double fm = mu_SiO2t[i].minus - sio2_liq.eval_mu_dimless(T - derivative_step);

        if (!std::isfinite(f0) || !std::isfinite(fp) || !std::isfinite(fm)) return 1e100;

        const double dfdT = (fp - fm) / (2.0 * derivative_step);
        if (std::abs(dfdT) < 1e-12) return 1e100;

        const double temperature_error = -f0 / dfdT;
        const double normalized_error = temperature_error / sigma[i];
        psi += normalized_error * normalized_error;
    }
    return psi;
}

// Stage 2 Cost: MgSiO3 Bridgmanite Congruent Melting (Zero disk I/O)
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
        FastSiO2LiquidAtP sio2_liq(P, sio2_params, g_eut_grid.Gqtz_anchor);

        auto diffAt = [&](double Tq, double mu_MgOl_q, double mu_MgSiO3p_q)
        {
            double W = calc_W(Tq, P, marg_params);
            double muMg_l    = mu_MgOl_q    * R * Tq;
            double muSi_l    = sio2_liq.eval_Gf(Tq);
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

// Fast Eutectic Composition & Temperature Solver (Zero disk I/O)
double periclase_T(double xMgO, double P_target, double Tmin, double Tmax, double coarse_dT,
                   const vector<double> &marg_params,
                   double hint = 0.0, bool have_hint = false)
{
    double xSiO2 = 1.0 - xMgO;
    auto f = [&](double T)
    {
        double W_MgSi = calc_W(T, P_target, marg_params);
        double muMg_s, muMg_l;
        g_eut_grid.interp_periclase(T, muMg_s, muMg_l);
        return muMg_s - muMg_l - ((1.0 - xMgO) * W_MgSi * xSiO2) - R * T * log(xMgO);
    };

    double lo, hi;
    if (!find_bracket(f, Tmin, Tmax, coarse_dT, hint, have_hint, lo, hi)) return -1.0;
    return bisect(f, lo, hi);
}

double bridgmanite_T(double xMgO, double P_target, double Tmin, double Tmax, double coarse_dT,
                     const FastSiO2LiquidAtP &sio2_50GPa, const vector<double> &marg_params,
                     double hint = 0.0, bool have_hint = false)
{
    double xSiO2 = 1.0 - xMgO;
    auto f = [&](double T)
    {
        double W_MgSi = calc_W(T, P_target, marg_params);
        double muMg_l, muBridg_s;
        g_eut_grid.interp_bridgmanite(T, muMg_l, muBridg_s);
        double muSi_l = sio2_50GPa.eval_Gf(T);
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

    FastSiO2LiquidAtP sio2_50GPa(P_target, sio2_params, g_eut_grid.Gqtz_anchor);

    auto diff = [&](double xMgO)
    {
        double Tp = periclase_T(xMgO, P_target, Tmin, Tmax, coarse_dT, marg_params, prevTp, haveTp);
        double Tb = bridgmanite_T(xMgO, P_target, Tmin, Tmax, coarse_dT, sio2_50GPa, marg_params, prevTb, haveTb);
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
        *T_eutectic_out = periclase_T(xMgO_eut, P_target, Tmin, Tmax, coarse_dT,
                                      marg_params, prevTp, haveTp);
    }
    return xSiO2_eut;
}

struct MCSample
{
    long long trial_id;
    string focus_param;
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
    cout << "OpenMP NOT enabled at compile time (no -fopenmp) -- running single-threaded.\n\n";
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

    vector<double> sio2_best = {1.639e+11, 3.4439, 2.20248e-05, 79.785, 0.0, 5.95672};
    vector<double> marg_best = {-156314.0, 1.48176e-06, 3.9348};

    cout << "Precomputing 50 GPa phase lookup tables and data-point chemical potentials...\n";
    g_eut_grid.init(P_eutectic, sio2_best);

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

    cout << "\n--- BASELINE VALUES (at fitted best-fit parameters) ---\n";
    cout << "SiO2 baseline Psi  : " << psi_sio2_base << "\n";
    cout << "Mixing baseline Psi: " << psi_mix_base  << "\n";
    cout << "Baseline Eutectic  : xSiO2 = " << xSiO2_eut_base << ", T = " << T_eut_base << " K\n\n";

    const long long N_TRIALS = (argc > 1) ? std::stoll(argv[1]) : 100000;
    const double MAX_SEARCH_RADIUS = 0.20; // cap at +/- 20%

    const bool USE_DELTA_CHI2_CRITERION = true;
    const double DELTA_CHI2_SIO2   = 5.89; // p=5, 68.3% CL
    const double DELTA_CHI2_MIXING = 3.53; // p=3, 68.3% CL
    const double SIO2_COST_FACTOR   = 1.60;
    const double MIXING_COST_FACTOR = 1.60;
    const double MAX_PSI_SIO2   = psi_sio2_base * SIO2_COST_FACTOR;
    const double MAX_PSI_MIXING = psi_mix_base  * MIXING_COST_FACTOR;

    const vector<string> param_names = {"K0", "K0p", "alpha0", "C0", "d0", "W0", "v0", "s0"};
    const vector<double> best_vals = {
        sio2_best[0], sio2_best[1], sio2_best[2], sio2_best[3], sio2_best[5],
        marg_best[0], marg_best[1], marg_best[2]
    };

    auto build_trial_vectors = [&](const vector<double> &p8, vector<double> &sio2_out, vector<double> &marg_out) {
        sio2_out = {p8[0], p8[1], p8[2], p8[3], 0.0, p8[4]};
        marg_out = {p8[5], p8[6], p8[7]};
    };

    auto passes_cost = [&](const vector<double> &p8) {
        vector<double> ts, tm;
        build_trial_vectors(p8, ts, tm);
        double ps = costFunction_SiO2(P_sio2, T_sio2, sigma_sio2, ts, mu_SiO2t);
        if (!std::isfinite(ps)) return false;
        bool ok_s = USE_DELTA_CHI2_CRITERION ? ((ps - psi_sio2_base) <= DELTA_CHI2_SIO2) : (ps <= MAX_PSI_SIO2);
        if (!ok_s) return false;

        double pm = costFunction_Mixing(P_mix, T_mix, sigma_mix, ts, tm, mu_MgOl_mix, mu_MgSiO3p_mix);
        if (!std::isfinite(pm)) return false;
        bool ok_m = USE_DELTA_CHI2_CRITERION ? ((pm - psi_mix_base) <= DELTA_CHI2_MIXING) : (pm <= MAX_PSI_MIXING);
        return ok_m;
    };

    // Calibrate each parameter's feasible low-cost window [lo, hi] and
    // its direct eutectic sensitivity dX_k
    vector<pair<double, double>> feasible_bounds(8);
    vector<double> half_span(8), dX_sens(8);

    cout << "--- CALIBRATING PARAMETER SENSITIVITY WINDOWS ---\n";
    for (int k = 0; k < 8; ++k)
    {
        double val = best_vals[k];
        double scan_lo = val - std::abs(val) * MAX_SEARCH_RADIUS;
        double scan_hi = val + std::abs(val) * MAX_SEARCH_RADIUS;
        if (scan_lo > scan_hi) std::swap(scan_lo, scan_hi);

        double valid_min = val, valid_max = val;
        const int N_SCAN = 250;
        for (int s = 0; s <= N_SCAN; ++s)
        {
            double test_val = scan_lo + (scan_hi - scan_lo) * (double(s) / N_SCAN);
            vector<double> p8 = best_vals;
            p8[k] = test_val;
            if (passes_cost(p8))
            {
                valid_min = std::min(valid_min, test_val);
                valid_max = std::max(valid_max, test_val);
            }
        }
        feasible_bounds[k] = {valid_min, valid_max};
        half_span[k] = 0.5 * (valid_max - valid_min);

        vector<double> p_lo = best_vals, p_hi = best_vals, ts_lo, tm_lo, ts_hi, tm_hi;
        p_lo[k] = valid_min;
        p_hi[k] = valid_max;
        build_trial_vectors(p_lo, ts_lo, tm_lo);
        build_trial_vectors(p_hi, ts_hi, tm_hi);

        double x_lo = calculateEutectic(P_eutectic, ts_lo, tm_lo);
        double x_hi = calculateEutectic(P_eutectic, ts_hi, tm_hi);
        dX_sens[k] = std::max(0.5 * std::abs(x_hi - x_lo), 1e-7);

        cout << "  " << setw(6) << left << param_names[k]
             << ": feasible [" << scientific << setprecision(4) << valid_min
             << ", " << valid_max << "]  (dX_eut = " << fixed << setprecision(5) << dX_sens[k] << ")\n";
    }
    cout << "\n";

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
        std::uniform_real_distribution<double> sym_dist(-1.0, 1.0);

        vector<MCSample> local_survivors;
        long long local_pass_sio2 = 0, local_pass_mix = 0, local_eutectic = 0;

        #pragma omp for schedule(dynamic, 250)
        for (long long trial = 0; trial < N_TRIALS; ++trial)
        {
            int focus_k = int(trial % 8);
            vector<double> p8(8);

            for (int j = 0; j < 8; ++j)
            {
                if (j == focus_k)
                {
                    p8[j] = feasible_bounds[j].first
                          + dist(rng) * (feasible_bounds[j].second - feasible_bounds[j].first);
                }
                else
                {
                    double scale_ratio = 0.20 * (dX_sens[focus_k] / dX_sens[j]);
                    double bg_frac = std::min(0.22, scale_ratio);
                    p8[j] = best_vals[j] + sym_dist(rng) * (bg_frac * half_span[j]);
                }
            }

            vector<double> trial_sio2, trial_marg;
            build_trial_vectors(p8, trial_sio2, trial_marg);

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
            s.focus_param = param_names[focus_k];
            s.K0 = p8[0]; s.K0p = p8[1]; s.alpha0 = p8[2]; s.C0 = p8[3]; s.d0 = p8[4];
            s.W0 = p8[5]; s.v0 = p8[6]; s.s0 = p8[7];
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

    cout << "--- SIMULATION SUMMARY ---\n";
    cout << "Trials Evaluated     : " << N_TRIALS << "\n";
    cout << "Passed SiO2 Cost     : " << count_pass_sio2 << " (" << fixed << setprecision(2) << (100.0 * count_pass_sio2 / N_TRIALS) << "%)\n";
    cout << "Passed Mixing Cost   : " << count_pass_mix  << " (" << (100.0 * count_pass_mix  / N_TRIALS) << "%)\n";
    cout << "Successful Eutectic  : " << count_eutectic  << " (" << (100.0 * count_eutectic  / N_TRIALS) << "%)\n";
    cout << "Elapsed time         : " << elapsed_s << " s  ("
         << (N_TRIALS / std::max(elapsed_s, 1e-9)) << " trials/s)\n\n";

    if (survivors.empty()) {
        cerr << "Warning: No trials survived both cost filters.\n";
        return 1;
    }

    const string filename = "monte_carlo_results.csv";
    ofstream out(filename);
    out << "trial_id,focus_param,K0,K0p,alpha0,C0,d0,W0,v0,s0,"
        << "psi_sio2,psi_mixing,psi_total,"
        << "norm_chi2_sio2,norm_chi2_mixing,norm_chi2_total,"
        << "delta_chi2_sio2,delta_chi2_mixing,delta_chi2_total,"
        << "xSiO2_eut,T_eut\n";

    out << setprecision(8) << scientific;
    for (const auto &s : survivors) {
        out << s.trial_id << "," << s.focus_param << ","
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
