#include "./CGgibbsmin.h"
#include "./gibbse.h"
#include <fstream>
#include <iostream>
#include <cmath>
#include <cstdlib>
#include <vector>


using namespace std;


constexpr double P = 100e9;


double mu1(const std::string &name, double T)
{
   static tensor1d<double> *v = nullptr;
   static tensor1d<double> *w = nullptr;
   if (!v)
   {
       v = new tensor1d<double>(0.0, 6);
       (*v)[0] = 2.62623e+10; // K0
       (*v)[1] = 4.25195; // k0p
       (*v)[2] = 1.54054e-05; // a0
       (*v)[3] = 3.32459; // 
       (*v)[4] = 0.0559212;
       (*v)[5] = 0.238776;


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

vector<double> g_sio2l_params = {
    2.62623e+10, 4.25195, 1.54054e-5, 167, 0.0559212*0, 0.238776
    //K0, K'0, a0, C0, C1, anderson
};
const vector<double> g_param_scale = {
    1e10,  // K0
    1.0,   // K0'
    1e-5,  // alpha0
    100.0, // C0
    0.1,   // C1
    0.1    // d0
};
// bounds, same order as g_sio2l_params: {K0, K'0, a0, C0, C1, anderson}
vector<double> g_lower_bounds = {1e9,   1.01,  1e-6, -500.0, -10.0, 0.0};
vector<double> g_upper_bounds = {1e12,  10.0, 1.15e-4,  500.0,  10.0, 4.0};

double clamp(double x, double lo, double hi)
{
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

void setParam(size_t i, double value)
{
    g_sio2l_params[i] = clamp(value, g_lower_bounds[i], g_upper_bounds[i]);
}
double mu2(const std::string &name, double T, double P)
{
    static tensor1d<double> *w = nullptr;
    if (!w) { w = new tensor1d<double>(0.0, 1); (*w)[0] = 0.9; }

    if (name == "SiO2(l)")
    {
        tensor1d<double> v(0.0, 6);
        for (int i = 0; i < 6; ++i){
            v[i] = g_sio2l_params[i];
        } 
        return Molecule_Gibbs("SiO2(l)", T, P, v).getGibbsE();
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


struct PhaseData
{
   double T, mMg_s, mSi_s, mMg_l, mSi_l;
};

double getHeatCapacity(double T, double P) {
    double dT = -0.5;
    double G0 = mu2("SiO2(l)", T, P)*R*T;
    double G1 = mu2("SiO2(l)", T+dT, P)*R*(T+dT);
    double G2 = mu2("SiO2(l)", T+dT*2, P)*R*(T+dT*2);
    double Cp = -T*(G2-2*G1+G0)/((dT)*dT);
    return Cp;
}
double findMeltingT(double P_Pa, const string &Si_s, const string &Si_l)
{
    double T_lo = 1000, T_hi = 15000;
    double f_lo = mu2(Si_s, T_lo, P_Pa) - mu2(Si_l, T_lo, P_Pa);
    double f_hi = mu2(Si_s, T_hi, P_Pa) - mu2(Si_l, T_hi, P_Pa);

    if (std::isnan(f_lo) || std::isnan(f_hi) || f_lo * f_hi > 0)
    {
        // no valid root in [T_lo, T_hi] for these parameters -- signal failure
        return -1.0; // sentinel: "no melting point found"
    }

    double T_melt = 0.5 * (T_lo + T_hi);
    for (int i = 0; i < 1000; i++)
    {
        double T_mid = 0.5 * (T_lo + T_hi);
        double f_mid = mu2(Si_s, T_mid, P_Pa) - mu2(Si_l, T_mid, P_Pa);
        if (abs(f_mid) < 1e-6) {
            T_melt = T_mid;
            break;
        }
        if (f_lo * f_mid < 0) {
            T_hi = T_mid;
            f_hi = f_mid;
        }
        else {
            T_lo = T_mid;
            f_lo = f_mid;
        }
        T_melt = 0.5 * (T_lo + T_hi);
    }
    return T_melt;
}
double phaseDifference(double T, double P)
{
    return mu2("SiO2(t)", T, P)
         - mu2("SiO2(l)", T, P);
}

double costFunction(
    const vector<double>& P_data,
    const vector<double>& T_data,
    const vector<double>& sigma)
{
    double psi = 0.0;
    const double derivative_step = 1.0; // kelvin

    for (size_t i = 0; i < T_data.size(); ++i)
    {
        const double T = T_data[i];
        const double P = P_data[i];

        const double f0 = phaseDifference(T, P);
        const double fp = phaseDifference(T + derivative_step, P);
        const double fm = phaseDifference(T - derivative_step, P);

        if (!std::isfinite(f0) ||
            !std::isfinite(fp) ||
            !std::isfinite(fm))
        {
            return 1e100;
        }

        const double dfdT =
            (fp - fm) / (2.0 * derivative_step);

        if (std::abs(dfdT) < 1e-12)
            return 1e100;

        // Approximate displacement of the model root from measured T.
        const double temperature_error = -f0 / dfdT;
        const double normalized_error =
            temperature_error / sigma[i];

        psi += normalized_error * normalized_error;
    }

    return psi;
}
vector<double> costGradient(
    const vector<double>& P_data,
    const vector<double>& T_data,
    const vector<double>& sigma,
    const vector<bool>& fit_mask,
    double rel_step = 1e-3)
{
    const size_t n = g_sio2l_params.size();
    vector<double> grad(n, 0.0);

    for (size_t i = 0; i < n; ++i)
    {
        if (!fit_mask[i])
            continue;

        const double orig = g_sio2l_params[i];
        const double h = rel_step * g_param_scale[i];

        const double plus = clamp(
            orig + h,
            g_lower_bounds[i],
            g_upper_bounds[i]
        );

        const double minus = clamp(
            orig - h,
            g_lower_bounds[i],
            g_upper_bounds[i]
        );

        if (plus == minus)
        {
            grad[i] = 0.0;
            continue;
        }

        g_sio2l_params[i] = plus;
        const double psi_plus =
            costFunction(P_data, T_data, sigma);

        g_sio2l_params[i] = minus;
        const double psi_minus =
            costFunction(P_data, T_data, sigma);

        g_sio2l_params[i] = orig;

        // Gradient with respect to the scaled coordinate.
        grad[i] =
            (psi_plus - psi_minus) /
            (plus - minus) *
            g_param_scale[i];
    }

    return grad;
}
void setTrialParameters(
    const vector<double>& theta_old,
    const vector<double>& direction,
    const vector<bool>& fit_mask,
    double step)
{
    for (size_t i = 0; i < theta_old.size(); ++i)
    {
        if (!fit_mask[i])
            continue;

        setParam(
            i,
            theta_old[i]
                + step
                * direction[i]
                * g_param_scale[i]
        );
    }
}
// --- golden section search along direction n from theta_old, minimizing Psi(theta_old + c*n) ---
double goldenSectionSearch(const vector<double> &theta_old, const vector<double> &n,
                            const vector<bool> &fit_mask,
                            const vector<double> &P_data, const vector<double> &T_data,
                            const vector<double> &sigma,
                            double lo, double hi, double tol = 1e-8, int max_iter = 200)
{
    auto psiAt = [&](double c) -> double
    {
        setTrialParameters(theta_old, n, fit_mask, c);
        return costFunction(P_data, T_data, sigma);
    };

    const double gr = (sqrt(5.0) - 1.0) / 2.0;

    double c1 = hi - gr * (hi - lo);
    double c2 = lo + gr * (hi - lo);
    double f1 = psiAt(c1);
    double f2 = psiAt(c2);

    for (int i = 0; i < max_iter && (hi - lo) > tol; ++i)
    {
        if (f1 < f2)
        {
            hi = c2;
            c2 = c1; f2 = f1;
            c1 = hi - gr * (hi - lo);
            f1 = psiAt(c1);
        }
        else
        {
            lo = c1;
            c1 = c2; f1 = f2;
            c2 = lo + gr * (hi - lo);
            f2 = psiAt(c2);
        }
    }
    return 0.5 * (lo + hi);
}

// finds an upper bracket `hi` such that Psi(theta_old + hi*n) is worse than
// Psi at some smaller c, guaranteeing the golden section search has a real
// minimum trapped inside [0, hi] rather than guessing a fixed constant
double findBracketHi(const vector<double> &theta_old, const vector<double> &n,
                      const vector<bool> &fit_mask,
                      const vector<double> &P_data, const vector<double> &T_data,
                      const vector<double> &sigma,
                      double psi_at_0, double c_init = 1e-3, int max_expand = 60)
{
    auto psiAt = [&](double c) -> double
    {
        setTrialParameters(theta_old, n, fit_mask, c);
        return costFunction(P_data, T_data, sigma);
    };

    double c = c_init;
    double psi_prev = psi_at_0;
    for (int i = 0; i < max_expand; ++i)
    {
        double psi_c = psiAt(c);
        if (!(psi_c < psi_prev) || std::isnan(psi_c) || std::isinf(psi_c))
        {
            // stopped improving (or blew up) -- bracket found
            return c;
        }
        psi_prev = psi_c;
        c *= 2.0; // grow geometrically
    }
    return c; // fall back to whatever we reached
}
// --- batch steepest descent on g_sio2l_params, minimizing costFunction ---
void fitEOSParams(const vector<double> &P_data, const vector<double> &T_data,
                   const vector<double> &sigma, vector<bool> fit_mask = {},
                   int max_iter = 200, double grad_tol = 1e-8)
{
    if (fit_mask.empty()) fit_mask.assign(g_sio2l_params.size(), true);

    double psi_prev = costFunction(P_data, T_data, sigma);
    cout << "iter 0: Psi = " << psi_prev << endl;

    for (int iter = 1; iter <= max_iter; ++iter)
    {
        vector<double> grad = costGradient(P_data, T_data, sigma, fit_mask);

        double grad_norm = 0.0;
        for (double g : grad) grad_norm += g * g;
        grad_norm = sqrt(grad_norm);

        cout << "  grad = ";
        for (double g : grad) cout << g << " ";
        cout << " (|grad| = " << grad_norm << ")\n";

        if (grad_norm < grad_tol)
        {
            cout << "Converged (|grad| = " << grad_norm << ") at iter " << iter << endl;
            break;
        }

        // unit direction: n = -grad / |grad|
        vector<double> n(grad.size());
        for (size_t i = 0; i < grad.size(); ++i) n[i] = -grad[i] / grad_norm;

        vector<double> theta_old = g_sio2l_params;

        double hi = findBracketHi(theta_old, n, fit_mask, P_data, T_data, sigma, psi_prev);
        double c_best = goldenSectionSearch(theta_old, n, fit_mask, P_data, T_data, sigma, 0.0, hi);

        setTrialParameters(theta_old, n, fit_mask, c_best);
        double psi_new = costFunction(P_data, T_data, sigma);

        if (psi_new >= psi_prev)
        {
            cout << "Line search did not improve cost; stopping at iter " << iter << endl;
            g_sio2l_params = theta_old;
            break;
        }

        cout << "iter " << iter << ": Psi = " << psi_new
             << ", |grad| = " << grad_norm << ", c = " << c_best << ", hi = " << hi << endl;
        psi_prev = psi_new;
    }

    cout << "Final params (K0, K'0, a0, C0, C1, anderson):\n";
    for (double p : g_sio2l_params) cout << p << " ";
    cout << endl;
}
int main()
{
    // ------------------------------------------------------------------
    // 1. Your data points: pressure (Pa), measured melting T (K), and
    //    uncertainty sigma (K) for each point. Replace with real data.
    // ------------------------------------------------------------------
    vector<double> P_data = {36.3e9, 50.7e9, 76.8e9};
    vector<double> T_data = {4255.14, 5210, 5515};
    vector<double> sigma  = {175,   200,   200};

    // ------------------------------------------------------------------
    // 2. Choose which of the 6 EOS parameters to optimize.
    //    Order matches g_sio2l_params: {K0, K'0, a0, C0, C1, anderson}
    //    true  = let the optimizer adjust this parameter
    //    false = freeze it at its current value
    // ------------------------------------------------------------------
    vector<bool> fit_mask = {
        false,   // K0
        false,   // K'0
        true,   // a0
        false,  // C0   (frozen)
        false,  // C1   (frozen, currently pinned at 0 anyway)
        true    // anderson
    };

    cout << "Starting parameters:\n";
    for (double p : g_sio2l_params) cout << p << " ";
    cout << "\n\n";

    double psi_start = costFunction(P_data, T_data, sigma);
    cout << "Initial Psi = " << psi_start << "\n\n";

    // ------------------------------------------------------------------
    // 3. Run the optimizer.
    //    max_iter  : cap on outer steepest-descent iterations
    //    grad_tol  : stop when the gradient norm drops below this
    //    c_max     : upper bound for the line-search step-length bracket
    //                (may need tuning: too small -> can't take a big-enough
    //                step; too large -> golden section search wastes time
    //                scanning irrelevant territory)
    // ------------------------------------------------------------------
    cout << "alpha0 scan:\n";
    double orig_alpha0 = g_sio2l_params[2];

    for (double alpha0 = 5e-6;
        alpha0 <= g_upper_bounds[2];
        alpha0 += 5e-6)
    {
        setParam(2, alpha0);

        cout << "alpha0 = " << g_sio2l_params[2]
            << ", Psi = "
            << costFunction(P_data, T_data, sigma)
            << '\n';
    }

    setParam(2, orig_alpha0);

    cout << '\n';
    fitEOSParams(P_data, T_data, sigma, fit_mask, /*max_iter=*/200, /*grad_tol=*/1e-8);


    // ------------------------------------------------------------------
    // 4. Report results and write the fitted melting curve to file for
    //    plotting alongside the data.
    // ------------------------------------------------------------------
    double psi_final = costFunction(P_data, T_data, sigma);
    cout << "\nFinal Psi = " << psi_final << " (started at " << psi_start << ")\n";

    ofstream fit_curve("fit_curve.txt");
    ofstream data_pts("data_points.txt");
    if (!fit_curve.is_open() || !data_pts.is_open())
    {
        cerr << "Error: Could not open output files!" << endl;
        return 1;
    }

    // Fitted model curve, densely sampled over the pressure range
    for (double P_GPa = 20; P_GPa <= 150; P_GPa += 1)
    {
        double P_Pa = P_GPa * 1e9;
        double T_melt = findMeltingT(P_Pa, "SiO2(t)", "SiO2(l)");
        fit_curve << P_GPa << " " << T_melt << "\n";
    }
    fit_curve.close();

    // Your actual data points, with error bars, for comparison
    for (size_t i = 0; i < P_data.size(); ++i)
    {
        data_pts << P_data[i] / 1e9 << " " << T_data[i] << " " << sigma[i] << "\n";
    }
    data_pts.close();

    std::string cmd =
        "gnuplot -p -e \""
        "set title 'SiO2 Melting Curve: Fit vs Data';"
        "set xlabel 'Pressure (GPa)';"
        "set ylabel 'Temperature (K)';"
        "set grid;"
        "plot 'fit_curve.txt' with lines title 'Fitted model', "
        "     'data_points.txt' using 1:2:3 with yerrorbars title 'Data'\"";
    system(cmd.c_str());

    return 0;
}
/*g++ -std=c++11 \
main.cpp \
CGgibbsmin.cpp \
gibbse.cpp \
element.cpp \
solution.cpp \
initcomp.cpp \
massb_oxide.cpp \
-o main*/
