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
double P = 100e9;






double mu1(const std::string &name, double T)
{
  static tensor1d<double>* v = nullptr;
  static tensor1d<double>* w = nullptr;
   if (!v) {
      v = new tensor1d<double>(0.0, 6);
      (*v)[0] = 1.04505e11; (*v)[1] = 10.4072; (*v)[2] = 1.17448e-05;
      (*v)[3] = 90.5895; (*v)[4] = 0; (*v)[5] = 3.61421;
    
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




double liquidus_function(double T, double xMg, const string &Mg_s, const string &Si_s, const string &Mg_l, const string &Si_l)
{
  double xSi = 1.0 - xMg;




  double mMg_s = mu1(Mg_s, T);
  double mSi_s = mu1(Si_s, T);
  double mMg_l = mu1(Mg_l, T);
  double mSi_l = mu1(Si_l, T);
  double l_val = xMg * exp(mMg_l - mMg_s) + xSi * exp(mSi_l - mSi_s);
  return l_val - 1.0;
}




double find_liquidus(double xMg, double T_low, double T_high, const string &Mg_s, const string &Si_s, const string &Mg_l, const string &Si_l)
{
  const double tol = 1e-6;
  const int max_iter = 1000;




  double f_low = liquidus_function(T_low, xMg, Mg_s, Si_s, Mg_l, Si_l);
  double f_high = liquidus_function(T_high, xMg, Mg_s, Si_s, Mg_l, Si_l);




  if (f_low * f_high > 0)
  {
      cerr << "Liquidus root not bracketed!\n";
      return 0.0;
  }




  for (int i = 0; i < max_iter; ++i)
  {
      double T_mid = 0.5 * (T_low + T_high);
      double f_mid = liquidus_function(T_mid, xMg, Mg_s, Si_s, Mg_l, Si_l);




      if (abs(f_mid) < tol)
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




struct PhaseData {
  double T, mMg_s, mSi_s, mMg_l, mSi_l;
};




// Generic: find the highest-T sign-change bracket for f(T) within [Tmin, Tmax],
// starting the coarse scan from `hint` if provided (continuation), else from Tmin.
bool find_bracket(const std::function<double(double)> &f,
                   double Tmin, double Tmax, double coarse_dT,
                   double hint, bool have_hint,
                   double &bracket_lo, double &bracket_hi)
{
    if (have_hint) {
        double lo = std::max(Tmin, hint - 5 * coarse_dT);
        double hi = std::min(Tmax, hint + 5 * coarse_dT);
        double T_prev = lo, f_prev = f(lo);
        bool found = false;
        double blo = 0, bhi = 0;
        for (double T = lo + coarse_dT; T <= hi; T += coarse_dT) {
            double f_cur = f(T);
            if (f_prev * f_cur < 0) { blo = T_prev; bhi = T; found = true; }
            T_prev = T; f_prev = f_cur;
        }
        if (found) { bracket_lo = blo; bracket_hi = bhi; return true; }
    }

    bool found = false;
    double T_prev = Tmin, f_prev = f(Tmin);
    for (double T = Tmin + coarse_dT; T <= Tmax; T += coarse_dT) {
        double f_cur = f(T);
        if (f_prev * f_cur < 0) {
            bracket_lo = T_prev; bracket_hi = T;
            found = true;
        }
        T_prev = T; f_prev = f_cur;
    }
    return found;
}

double bisect(const std::function<double(double)> &f,
              double T_low, double T_high, double tol = 1e-2, int max_iter = 200)
{
    double f_low = f(T_low), f_high = f(T_high);
    if (f_low * f_high > 0) return -1.0; // not bracketed, caller should handle

    for (int i = 0; i < max_iter; ++i) {
        double T_mid = 0.5 * (T_low + T_high);
        double f_mid = f(T_mid);
        if (std::abs(f_mid) < tol || (T_high - T_low) < tol) return T_mid;
        if (f_low * f_mid < 0) { T_high = T_mid; f_high = f_mid; }
        else                   { T_low = T_mid;  f_low = f_mid; }
    }
    return 0.5 * (T_low + T_high);
}




// --------------------------------------------------------------------------
// Helper: temperature on the periclase (MgO) liquidus branch for a given
// bulk composition xMgO. Same physics as the f_periclase lambda in main().
// Returns -1.0 if no root is bracketed in [Tmin, Tmax].
// --------------------------------------------------------------------------
double periclase_T(double xMgO, double Tmin, double Tmax, double coarse_dT,
                    const string &Mg_s, const string &Mg_l,
                    double hint = 0.0, bool have_hint = false)
{
    double xSiO2 = 1.0 - xMgO;
    auto f = [&](double T) {
        double W_MgSi = -127e3 + 1.31e-6 * P - 3.4 * (T - 1500);
        double muMg_s = mu1(Mg_s, T) * R * T;
        double muMg_l = mu1(Mg_l, T) * R * T;
        return muMg_s - muMg_l - ((1 - xMgO) * W_MgSi * xSiO2) - R * T * log(xMgO);
    };

    double lo, hi;
    if (!find_bracket(f, Tmin, Tmax, coarse_dT, hint, have_hint, lo, hi))
        return -1.0;
    return bisect(f, lo, hi);
}

// --------------------------------------------------------------------------
// Helper: temperature on the bridgmanite (MgSiO3) liquidus branch for a
// given bulk composition xMgO. Same physics as the f_bridg lambda in main().
// Returns -1.0 if no root is bracketed in [Tmin, Tmax].
// --------------------------------------------------------------------------
double bridgmanite_T(double xMgO, double Tmin, double Tmax, double coarse_dT,
                      const string &Mg_l, const string &Si_l,
                      double hint = 0.0, bool have_hint = false)
{
    double xSiO2 = 1.0 - xMgO;
    auto f = [&](double T) {
        double W_MgSi = -127e3 + 1.31e-6 * P - 3.4 * (T - 1500);
        double muMg_l = mu1(Mg_l, T) * R * T;
        double muSi_l = mu1(Si_l, T) * R * T;
        double muBridg_s = mu1("MgSiO3(p)", T) * R * T;
        return muBridg_s - muMg_l - muSi_l
               - ((1 - xMgO) * W_MgSi * xSiO2)
               - (xMgO * W_MgSi * xMgO)
               - R * T * log(xMgO) - R * T * log(xSiO2);
    };

    double lo, hi;
    if (!find_bracket(f, Tmin, Tmax, coarse_dT, hint, have_hint, lo, hi))
        return -1.0;
    return bisect(f, lo, hi);
}




double getEutecticComp(double Tmin = 1000.0, double Tmax = 12000.0, double coarse_dT = 25.0, double dxMgO = 0.005, double P_val = P, double *T_eutectic_out = nullptr)
{
    // Temporarily use the requested pressure, restore on return (even on
    // early return) via RAII.
    struct PRestore {
        double old;
        ~PRestore() { P = old; }
    } p_guard{P};
    P = P_val;

    const string Mg_s = "MgO(p)", Si_s = "SiO2(c)";
    const string Mg_l = "MgO(l)", Si_l = "SiO2(l)";

    // difference(xMgO) = T_periclase - T_bridgmanite at that composition.
    // NaN signals "couldn't bracket one of the branches here, skip it".
    double prevTp = 0.0, prevTb = 0.0;
    bool haveTp = false, haveTb = false;

    auto diff = [&](double xMgO) -> double {
        double Tp = periclase_T(xMgO, Tmin, Tmax, coarse_dT, Mg_s, Mg_l, prevTp, haveTp);
        double Tb = bridgmanite_T(xMgO, Tmin, Tmax, coarse_dT, Mg_l, Si_l, prevTb, haveTb);
        if (Tp > 0) { prevTp = Tp; haveTp = true; }
        if (Tb > 0) { prevTb = Tb; haveTb = true; }
        if (Tp < 0 || Tb < 0) return std::numeric_limits<double>::quiet_NaN();
        return Tp - Tb;
    };

    // 1) Coarse scan over composition looking for a sign change in diff().
    double xPrev = 0.5, dPrev = std::numeric_limits<double>::quiet_NaN();
    double xLo = -1.0, xHi = -1.0;
    bool found = false;

    for (double xMgO = 0.5 + dxMgO; xMgO < 1.0; xMgO += dxMgO) {
        double dCur = diff(xMgO);
        if (!std::isnan(dCur) && !std::isnan(dPrev) && dPrev * dCur < 0) {
            xLo = xPrev; xHi = xMgO;
            found = true;
            break;
        }
        if (!std::isnan(dCur)) { xPrev = xMgO; dPrev = dCur; }
    }

    if (!found) {
        cerr << "getEutecticComp: no branch crossing found in composition range.\n";
        return -1.0;
    }

    // 2) Bisect on composition within [xLo, xHi] to converge on the crossing.
    double dLo = diff(xLo);
    for (int i = 0; i < 60 && (xHi - xLo) > 1e-8; ++i) {
        double xMid = 0.5 * (xLo + xHi);
        double dMid = diff(xMid);
        if (std::isnan(dMid)) break; // shouldn't normally happen this close in
        if (dLo * dMid < 0) {
            xHi = xMid;
        } else {
            xLo = xMid;
            dLo = dMid;
        }
    }

    double xMgO_eut = 0.5 * (xLo + xHi);
    double xSiO2_eut = 1.0 - xMgO_eut;

    if (T_eutectic_out) {
        // Either branch gives (essentially) the same T right at the crossing;
        // periclase_T is picked arbitrarily.
        *T_eutectic_out = periclase_T(xMgO_eut, Tmin, Tmax, coarse_dT, Mg_s, Mg_l);
    }

    return xSiO2_eut;
}




int main()
{
    ofstream file("data.txt");   // merged/true liquidus (max of both branches)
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
    const int N = (int)round(0.5 / dxMgO);   // xMgO from 0.5 up to ~1.0
    const int RES = 200;                     // bins across xSiO2 in [0,1], matches dxMgO=0.005
    double fPrint[RES + 1] = {0.0};

    double prevT_periclase = 0.0; bool have_prev_p = false;
    double prevT_bridg     = 0.0; bool have_prev_b = false;

    for (int i = 0; i < N; ++i) {
        double xMgO = 0.5 + dxMgO * i;
        double xSiO2 = 1.0 - xMgO;
        int idx = (int)round(xSiO2 * RES);

        // --- Periclase (MgO) branch ---
        auto f_periclase = [&](double T) {
            double W_MgSi = -127e3 + 1.31e-6 * P - 3.4 * (T - 1500);
            double muMg_s = mu1(Mg_s, T) * R * T;
            double muMg_l = mu1(Mg_l, T) * R * T;
            return muMg_s - muMg_l - ((1 - xMgO) * W_MgSi * xSiO2) - R * T * log(xMgO);
        };

        double lo, hi;
        if (find_bracket(f_periclase, Tmin, Tmax, coarse_dT,
                          prevT_periclase, have_prev_p, lo, hi)) {
            double T_root = bisect(f_periclase, lo, hi);
            if (T_root > 0) {
                fPrint[idx] = std::max(fPrint[idx], T_root);
                prevT_periclase = T_root; have_prev_p = true;
            }
        } else {
            cerr << "No periclase root bracketed at xSiO2=" << xSiO2 << "\n";
        }

        // --- Bridgmanite (MgSiO3) branch ---
        auto f_bridg = [&](double T) {
            double W_MgSi = -127e3 + 1.31e-6 * P - 3.4 * (T - 1500);
            double muMg_l = mu1(Mg_l, T) * R * T;
            double muSi_l = mu1(Si_l, T) * R * T;
            double muBridg_s = mu1("MgSiO3(p)", T) * R * T;
            return muBridg_s - muMg_l - muSi_l
                   - ((1 - xMgO) * W_MgSi * xSiO2)
                   - (xMgO * W_MgSi * xMgO)
                   - R * T * log(xMgO) - R * T * log(xSiO2);
        };

        if (find_bracket(f_bridg, Tmin, Tmax, coarse_dT,
                          prevT_bridg, have_prev_b, lo, hi)) {
            double T_root = bisect(f_bridg, lo, hi);
            if (T_root > 0) {
                fPrint[idx] = std::max(fPrint[idx], T_root);
                prevT_bridg = T_root; have_prev_b = true;
            }
        } else {
            cerr << "No bridgmanite root bracketed at xSiO2=" << xSiO2 << "\n";
        }
    }

    for (double xSiO2 = 0.02; xSiO2 < 0.5; xSiO2 += dxMgO) {
        int idx = (int)round(xSiO2 * RES);
        if (fPrint[idx] > 0) file << xSiO2 << " " << fPrint[idx] << "\n";
    }
    file.close();

    // --- Eutectic point (composition + temperature) at the current global P ---
    double T_eut = 0.0;
    double xSiO2_eut = getEutecticComp(Tmin, Tmax, coarse_dT, dxMgO, P, &T_eut);
    if (xSiO2_eut > 0) {
        cout << "Eutectic: xSiO2 = " << xSiO2_eut
             << ", T = " << T_eut << " K (P = " << P / 1e9 << " GPa)\n";
    }

    double P_GPa = P / 1e9;
    std::string cmd =
        "gnuplot -p -e \""
        "set title 'MgO-SiO2 Liquidus (" + std::to_string(P_GPa) + " GPa)';"
        "set xlabel 'Mole Fraction xSiO2';"
        "set ylabel 'Temperature (K)';"
        "set grid;"
        "plot 'data.txt' with lines lw 2 title 'Liquidus'\"";
    system(cmd.c_str());
    return 0;
}
