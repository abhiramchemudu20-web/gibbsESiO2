#include "./CGgibbsmin.h"
#include "./gibbse.h"
#include <fstream>
#include <iostream>
#include <cmath>
#include <cstdlib>
#include <vector>
#include <functional>
#include <algorithm>
#include <limits>

using namespace std;

// NOTE: changed from `constexpr` to a plain global so that getEutecticComp()
// can temporarily override it to explore the eutectic at a different pressure.
// Everything else in the file (mu1, main's W_MgSi formulas, etc.) still just
// reads this global, so behavior is unchanged unless you explicitly pass a
// different pressure into getEutecticComp().
double P = 50e9;

double mu1(const std::string &name, double T)
{
    static tensor1d<double> *v = nullptr;
    static tensor1d<double> *w = nullptr;
    if (!v)
    {
        v = new tensor1d<double>(0.0, 6);
        (*v)[0] = 1.04505e11;
        (*v)[1] = 10.4072;
        (*v)[2] = 1.17448e-05;
        (*v)[3] = 90.5895;
        (*v)[4] = 0;
        (*v)[5] = 3.61421;

        w = new tensor1d<double>(0.0, 1);
        (*w)[0] = 0.9;
    }

    if (name == "SiO2(l)")
    {
        return Molecule_Gibbs("SiO2(l)", T, P, *v).getGibbsE();
    }
    else if (name == "MgO(l)")
    {
        return Molecule_Gibbs(name, T, P, *w).getGibbsE();
    }
    return Molecule_Gibbs(name, T, P).getGibbsE();
}

struct PhaseData
{
    double T, mMg_s, mSi_s, mMg_l, mSi_l;
};

// sees if a sign change occurs and modifies variables bracket_lo and bracket+hi to contain sign change. hint used to speed up search, starts by searching around hint location
bool find_bracket(const std::function<double(double)> &f, double Tmin, double Tmax, double coarse_dT, double hint, bool have_hint, double &bracket_lo, double &bracket_hi)
{
    if (have_hint)
    {
        double lo = std::max(Tmin, hint - 5 * coarse_dT);
        double hi = std::min(Tmax, hint + 5 * coarse_dT);
        double T_prev = lo, f_prev = f(lo);
        bool found = false;
        double blo = 0, bhi = 0;
        for (double T = lo + coarse_dT; T <= hi; T += coarse_dT)
        {
            double f_cur = f(T);
            if (f_prev * f_cur < 0)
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
        if (f_prev * f_cur < 0)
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

// simple bisection search
double bisect(const std::function<double(double)> &f, double T_low, double T_high, double tol = 1e-2, int max_iter = 200)
{
    double f_low = f(T_low), f_high = f(T_high);
    if (f_low * f_high > 0)
        return -1.0; // issue with bracketing; no sign change

    for (int i = 0; i < max_iter; ++i)
    {
        double T_mid = 0.5 * (T_low + T_high);
        double f_mid = f(T_mid);
        if (std::abs(f_mid) < tol || (T_high - T_low) < tol)
            return T_mid;
        if (f_low * f_mid < 0)
        {
            T_high = T_mid;
            f_high = f_mid;
        }
        else
        {
            T_low = T_mid;
            f_low = f_mid;
        }
    }
    return 0.5 * (T_low + T_high);
}
// runs bisection on a function with chemical potentials of solid and liquid periclase to find when chemical potentials are equal to find melting temp
double periclase_T(double xMgO, double Tmin, double Tmax, double coarse_dT, const string &Mg_s, const string &Mg_l, double hint = 0.0, bool have_hint = false)
{
    double xSiO2 = 1.0 - xMgO;
    auto f = [&](double T)
    {
            double W_MgSi = -104.425e3 + 7.19e-07 * P - 2.8231 * (T - 1500);
        double muMg_s = mu1(Mg_s, T) * R * T;
        double muMg_l = mu1(Mg_l, T) * R * T;
        return muMg_s - muMg_l - ((1 - xMgO) * W_MgSi * xSiO2) - R * T * log(xMgO);
    };

    double lo, hi;
    if (!find_bracket(f, Tmin, Tmax, coarse_dT, hint, have_hint, lo, hi))
        return -1.0;
    return bisect(f, lo, hi);
}
// runs bisection on a function with chemical potentials of solid and liquid bridgmanite to find when chemical potentials are equal to find melting temp
double bridgmanite_T(double xMgO, double Tmin, double Tmax, double coarse_dT,
                     const string &Mg_l, const string &Si_l,
                     double hint = 0.0, bool have_hint = false)
{
    double xSiO2 = 1.0 - xMgO;
    auto f = [&](double T)
    {
            double W_MgSi = -104.425e3 + 7.19e-07 * P - 2.8231 * (T - 1500);
        double muMg_l = mu1(Mg_l, T) * R * T;
        double muSi_l = mu1(Si_l, T) * R * T;
        double muBridg_s = mu1("MgSiO3(p)", T) * R * T;
        return muBridg_s - muMg_l - muSi_l - ((1 - xMgO) * W_MgSi * xSiO2) - (xMgO * W_MgSi * xMgO) - R * T * log(xMgO) - R * T * log(xSiO2);
    };

    double lo, hi;
    if (!find_bracket(f, Tmin, Tmax, coarse_dT, hint, have_hint, lo, hi))
        return -1.0;
    return bisect(f, lo, hi);
}
//gets eutectic composition using bisection with temperatures of both branches
double getEutecticComp(double *T_eutectic_out = nullptr)
{
    double Tmin = 1000.0, Tmax = 12000.0, coarse_dT = 25.0, dxMgO = 0.005;
    const string Mg_s = "MgO(p)", Mg_l = "MgO(l)", Si_l = "SiO2(l)";

    double prevTp = 0.0, prevTb = 0.0;
    bool haveTp = false, haveTb = false;

    // Tp - Tb at a given bulk composition. NaN if either branch has no root here.
    auto diff = [&](double xMgO)
    {
        double Tp = periclase_T(xMgO, Tmin, Tmax, coarse_dT, Mg_s, Mg_l, prevTp, haveTp);
        double Tb = bridgmanite_T(xMgO, Tmin, Tmax, coarse_dT, Mg_l, Si_l, prevTb, haveTb);
        if (Tp > 0)
        {
            prevTp = Tp;
            haveTp = true;
        }
        if (Tb > 0)
        {
            prevTb = Tb;
            haveTb = true;
        }
        if (Tp > 0 && Tb > 0) {
            return Tp - Tb;
        }
        else {
            return std::numeric_limits<double>::quiet_NaN();
        }
    };

    double xLo, xHi;
    if (!find_bracket(diff, 0.5 + dxMgO, 1.0, dxMgO, 0.0, false, xLo, xHi))
    {
        cerr << "getEutecticComp does not have bracketed inputs\n";
        return -1.0;
    }

    double xMgO_eut = bisect(diff, xLo, xHi, 1e-8);
    double xSiO2_eut = 1.0 - xMgO_eut;

    if (T_eutectic_out)
        *T_eutectic_out = periclase_T(xMgO_eut, Tmin, Tmax, coarse_dT, Mg_s, Mg_l);

    return xSiO2_eut;
}

int main()
{
    ofstream file("data.txt");
    if (!file.is_open())
    {
        cerr << "Error: Could not open output file!" << endl;
        return 1;
    }

    string Mg_s = "MgO(p)", Si_s = "SiO2(c)";
    string Mg_l = "MgO(l)", Si_l = "SiO2(l)";

    const double Tmin = 1000.0;
    const double Tmax = 12000.0;
    const double coarse_dT = 25.0;

    const double dxMgO = 0.005;
    const int N = (int)round(0.5 / dxMgO);
    const int RES = 200;
    double fPrint[RES + 1] = {0.0};

    double prevT_periclase = 0.0;
    bool have_prev_p = false;
    double prevT_bridg = 0.0;
    bool have_prev_b = false;

    for (int i = 0; i < N; ++i)
    {
        double xMgO = 0.5 + dxMgO * i;
        double xSiO2 = 1.0 - xMgO;
        int idx = (int)round(xSiO2 * RES);

        // --- Periclase (MgO) branch ---
        auto f_periclase = [&](double T)
        {
            double W_MgSi = -104.425e3 + 7.19e-07 * P - 2.8231 * (T - 1500);
            double muMg_s = mu1(Mg_s, T) * R * T;
            double muMg_l = mu1(Mg_l, T) * R * T;
            return muMg_s - muMg_l - ((1 - xMgO) * W_MgSi * xSiO2) - R * T * log(xMgO);
        };

        double lo, hi;
        if (find_bracket(f_periclase, Tmin, Tmax, coarse_dT,
                         prevT_periclase, have_prev_p, lo, hi))
        {
            double T_root = bisect(f_periclase, lo, hi);
            if (T_root > 0)
            {
                fPrint[idx] = std::max(fPrint[idx], T_root);
                prevT_periclase = T_root;
                have_prev_p = true;
            }
        }
        else
        {
            cerr << "No periclase root bracketed at xSiO2=" << xSiO2 << "\n";
        }

        // --- Bridgmanite (MgSiO3) branch ---
        auto f_bridg = [&](double T)
        {
            double W_MgSi = -104.425e3 + 7.19e-07 * P - 2.8231 * (T - 1500);
            double muMg_l = mu1(Mg_l, T) * R * T;
            double muSi_l = mu1(Si_l, T) * R * T;
            double muBridg_s = mu1("MgSiO3(p)", T) * R * T;
            return muBridg_s - muMg_l - muSi_l - ((1 - xMgO) * W_MgSi * xSiO2) - (xMgO * W_MgSi * xMgO) - R * T * log(xMgO) - R * T * log(xSiO2);
        };

        if (find_bracket(f_bridg, Tmin, Tmax, coarse_dT,
                         prevT_bridg, have_prev_b, lo, hi))
        {
            double T_root = bisect(f_bridg, lo, hi);
            if (T_root > 0)
            {
                fPrint[idx] = std::max(fPrint[idx], T_root);
                prevT_bridg = T_root;
                have_prev_b = true;
            }
        }
        else
        {
            cerr << "No bridgmanite root bracketed at xSiO2=" << xSiO2 << "\n";
        }
    }

    for (double xSiO2 = 0.02; xSiO2 < 0.5; xSiO2 += dxMgO)
    {
        int idx = (int)round(xSiO2 * RES);
        if (fPrint[idx] > 0)
            file << xSiO2 << " " << fPrint[idx] << "\n";
    }
    file.close();

    double T_eut = 0.0;
    double xSiO2_eut = getEutecticComp(&T_eut);
    if (xSiO2_eut > 0)
    {
        cout << "Eutectic: xSiO2 = " << xSiO2_eut
             << ", T = " << T_eut << " K (P = " << P / 1e9 << " GPa)\n";
    }

    double P_GPa = P / 1e9;
    std::string cmd =
        "gnuplot -p -e \""
        "set title 'MgO-SiO2 Liquidus (" +
        std::to_string(P_GPa) + " GPa)';"
                                "set xlabel 'Mole Fraction xSiO2';"
                                "set ylabel 'Temperature (K)';"
                                "set grid;"
                                "plot 'data.txt' with lines lw 2 title 'Liquidus'\"";
    system(cmd.c_str());
    return 0;
}
