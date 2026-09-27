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

// =====================================================================
// mu1p: identical species dispatch to mu1() in the liquidus program,
// except P is an explicit argument instead of read from a file-scope
// global. The fit below has to evaluate the model at whatever pressure
// each data point was actually measured at, so P can't be pinned for
// the whole program the way it is in the liquidus plotter.
// =====================================================================
double mu1p(const std::string &name, double T, double P)
{
    static tensor1d<double> *v = nullptr;
    static tensor1d<double> *w = nullptr;
    if (!v)
    {
        v = new tensor1d<double>(0.0, 6);
        (*v)[0] = 1.10319e11;
        (*v)[1] = 4.80571;
        (*v)[2] = 2.695623e-05;
        (*v)[3] = 102.596;
        (*v)[4] = 0;
        (*v)[5] = 4.70033;

        w = new tensor1d<double>(0.0, 1);
        (*w)[0] = 0.9;
    }

    if (name == "SiO2(l)")
        return Molecule_Gibbs("SiO2(l)", T, P, *v).getGibbsE();
    if (name == "MgO(l)")
        return Molecule_Gibbs(name, T, P, *w).getGibbsE();
    return Molecule_Gibbs(name, T, P).getGibbsE();
}

// =====================================================================
// The 3 Margules parameters being fit, plus everything needed to move,
// scale, and label them generically -- mirrors g_sio2l_params /
// g_param_scale / param_names from the SiO2 EOS fitter.
//
//   W_MgSi(T, P) = W0 + v0 * P - s0 * (T - 1500)
//
// g_marg_params = {W0, v0, s0}. Defaults below are the values already
// hardcoded in the liquidus program, so a fit that changes nothing
// should reproduce the existing curve.
// =====================================================================
vector<double> g_marg_params = {-127e3, 1.31e-6, 3.4};
vector<string> param_names = {"W0", "v0", "s0"};

// Roughly the order of magnitude of a "reasonable" step in each
// parameter. Tune these if the optimizer crawls or overshoots.
const vector<double> g_param_scale = {
    -127e3,  // W0  (J/mol)
    1.31e-6, // v0  (m^3/mol -- the pressure coefficient)
    3.4   // s0  (J/mol/K -- the temperature coefficient)
};

double W_Margules(double T, double P)
{
    return g_marg_params[0] + g_marg_params[1] * P - g_marg_params[2] * (T - 1500);
}

// =====================================================================
// Generic bracket + bisection root finders, carried over verbatim from
// the liquidus program. Used here only for plotting the fitted melting
// curve afterwards, not inside the cost function itself.
// =====================================================================
bool find_bracket(const std::function<double(double)> &f, double Tmin, double Tmax, double coarse_dT,
                  double hint, bool have_hint, double &bracket_lo, double &bracket_hi)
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

double bisect(const std::function<double(double)> &f, double T_low, double T_high, double tol = 1e-2, int max_iter = 200)
{
    double f_low = f(T_low), f_high = f(T_high);
    if (f_low * f_high > 0)
        return -1.0;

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

// =====================================================================
// Congruent-melting condition for MgSiO3 bridgmanite: solid MgSiO3 in
// equilibrium with a liquid of the SAME bulk composition (xMgO = xSiO2
// = 0.5). This is exactly bridgmanite_T's equilibrium function from the
// liquidus program, evaluated at xMgO = 0.5, so it reduces to "pure
// bridgmanite's own melting point" instead of a liquidus point at an
// arbitrary composition. If your data is actually liquidus points at
// other compositions rather than congruent melting, this is the
// function to generalize (add xMgO as a per-datapoint input).
// =====================================================================
double bridgmaniteCongruentDiff(double T, double P)
{
    const double xMgO = 0.5, xSiO2 = 0.5;
    double W = W_Margules(T, P);
    double muMg_l = mu1p("MgO(l)", T, P) * R * T;
    double muSi_l = mu1p("SiO2(l)", T, P) * R * T;
    double muBridg_s = mu1p("MgSiO3(p)", T, P) * R * T;
    return muBridg_s - muMg_l - muSi_l - ((1 - xMgO) * W * xSiO2) - (xMgO * W * xMgO) - R * T * log(xMgO) - R * T * log(xSiO2);
}

// Root-in-T of bridgmaniteCongruentDiff at fixed P: the model's
// predicted MgSiO3 melting temperature at that pressure, given whatever
// g_marg_params currently holds.
double findBridgmaniteMeltingT(double P, double hint = 0.0, bool have_hint = false,
                               double Tmin = 1000.0, double Tmax = 12000.0, double coarse_dT = 25.0)
{
    auto f = [&](double T)
    { return bridgmaniteCongruentDiff(T, P); };
    double lo, hi;
    if (!find_bracket(f, Tmin, Tmax, coarse_dT, hint, have_hint, lo, hi))
        return -1.0;
    return bisect(f, lo, hi);
}

// =====================================================================
// Cost function. Same linearization as costFunction() in the SiO2
// fitter: rather than root-finding T at every data point on every
// perturbation of every parameter (expensive, and called constantly by
// the gradient and line search below), it approximates the model's
// temperature offset from the data point as -f(T_data,P)/(df/dT). This
// is cheap and matches well once the model is reasonably close to the
// data, which it should be if the starting parameters are sane.
// =====================================================================
double costFunction(const vector<double> &P_data, const vector<double> &T_data, const vector<double> &sigma)
{
    double psi = 0.0;
    const double dT = 1.0; // kelvin

    for (size_t i = 0; i < T_data.size(); ++i)
    {
        double T = T_data[i], P = P_data[i];

        double f0 = bridgmaniteCongruentDiff(T, P);
        double fp = bridgmaniteCongruentDiff(T + dT, P);
        double fm = bridgmaniteCongruentDiff(T - dT, P);

        if (!std::isfinite(f0) || !std::isfinite(fp) || !std::isfinite(fm))
            return 1e100;

        double dfdT = (fp - fm) / (2.0 * dT);
        if (std::abs(dfdT) < 1e-12)
            return 1e100;

        double temperature_error = -f0 / dfdT;
        double normalized_error = temperature_error / sigma[i];
        psi += normalized_error * normalized_error;
    }
    return psi;
}

// Evaluate Psi at theta(c) = theta_old + c * direction * g_param_scale.
// Only parameters selected by fit_mask are changed.
double costAlongDirection(double c, const vector<double> &theta_old, const vector<double> &direction,
                          const vector<bool> &fit_mask, const vector<double> &P_data,
                          const vector<double> &T_data, const vector<double> &sigma)
{
    g_marg_params = theta_old;

    for (size_t i = 0; i < theta_old.size(); ++i)
        if (fit_mask[i])
            g_marg_params[i] = theta_old[i] + c * direction[i] * g_param_scale[i];

    double psi = costFunction(P_data, T_data, sigma);
    if (!std::isfinite(psi))
        return std::numeric_limits<double>::infinity();
    return psi;
}

// Finite-difference gradient with respect to scaled coordinates.
vector<double> costGradient(const vector<double> &P_data, const vector<double> &T_data,
                            const vector<double> &sigma, const vector<bool> &fit_mask, double h = 1e-3)
{
    const vector<double> theta = g_marg_params;
    vector<double> gradient(theta.size(), 0.0);

    const double psi0 = costFunction(P_data, T_data, sigma);

    for (size_t i = 0; i < theta.size(); ++i)
    {
        if (!fit_mask[i])
            continue;

        g_marg_params = theta;
        g_marg_params[i] = theta[i] + h * g_param_scale[i];
        double psi_plus = costFunction(P_data, T_data, sigma);

        g_marg_params = theta;
        g_marg_params[i] = theta[i] - h * g_param_scale[i];
        double psi_minus = costFunction(P_data, T_data, sigma);

        if (std::isfinite(psi_plus) && std::isfinite(psi_minus))
            gradient[i] = (psi_plus - psi_minus) / (2.0 * h);
        else if (std::isfinite(psi_plus) && std::isfinite(psi0))
            gradient[i] = (psi_plus - psi0) / h;
        else if (std::isfinite(psi_minus) && std::isfinite(psi0))
            gradient[i] = (psi0 - psi_minus) / h;
        else
            gradient[i] = 0.0;
    }

    g_marg_params = theta;
    return gradient;
}

// Bracket a line minimum along the negative-gradient direction: find a
// downhill step, then keep doubling until Psi starts increasing again.
bool bracketLineMinimum(const vector<double> &theta_old, const vector<double> &direction,
                        const vector<bool> &fit_mask, const vector<double> &P_data,
                        const vector<double> &T_data, const vector<double> &sigma,
                        double psi_at_zero, double &lo, double &hi,
                        double initial_step = 1e-3, int max_shrink = 30, int max_expand = 60)
{
    double step = initial_step;
    double psi_step = costAlongDirection(step, theta_old, direction, fit_mask, P_data, T_data, sigma);

    int shrink_count = 0;
    while (!(psi_step < psi_at_zero) && shrink_count < max_shrink)
    {
        step *= 0.5;
        psi_step = costAlongDirection(step, theta_old, direction, fit_mask, P_data, T_data, sigma);
        ++shrink_count;
    }

    if (!(psi_step < psi_at_zero))
    {
        g_marg_params = theta_old;
        return false;
    }

    double a = 0.0, b = step, psi_b = psi_step;
    double c = 2.0 * b;
    double psi_c = costAlongDirection(c, theta_old, direction, fit_mask, P_data, T_data, sigma);

    for (int i = 0; i < max_expand; ++i)
    {
        if (!std::isfinite(psi_c) || psi_c >= psi_b)
        {
            lo = a;
            hi = c;
            g_marg_params = theta_old;
            return true;
        }

        a = b;
        b = c;
        psi_b = psi_c;

        c *= 2.0;
        psi_c = costAlongDirection(c, theta_old, direction, fit_mask, P_data, T_data, sigma);
    }

    g_marg_params = theta_old;
    return false;
}

// Golden-section minimization of Psi(theta_old + c * direction) over an
// already-bracketed interval [lo, hi].
double goldenSectionSearch(const vector<double> &theta_old, const vector<double> &direction,
                           const vector<bool> &fit_mask, const vector<double> &P_data,
                           const vector<double> &T_data, const vector<double> &sigma,
                           double lo, double hi, double tolerance = 1e-7, int max_iterations = 200)
{
    const double golden_ratio = (std::sqrt(5.0) - 1.0) / 2.0;

    double c1 = hi - golden_ratio * (hi - lo);
    double c2 = lo + golden_ratio * (hi - lo);
    double psi1 = costAlongDirection(c1, theta_old, direction, fit_mask, P_data, T_data, sigma);
    double psi2 = costAlongDirection(c2, theta_old, direction, fit_mask, P_data, T_data, sigma);

    for (int iteration = 0; iteration < max_iterations; ++iteration)
    {
        double width = hi - lo;
        if (width <= tolerance * (1.0 + std::abs(lo) + std::abs(hi)))
            break;

        if (psi1 <= psi2)
        {
            hi = c2;
            c2 = c1;
            psi2 = psi1;
            c1 = hi - golden_ratio * (hi - lo);
            psi1 = costAlongDirection(c1, theta_old, direction, fit_mask, P_data, T_data, sigma);
        }
        else
        {
            lo = c1;
            c1 = c2;
            psi1 = psi2;
            c2 = lo + golden_ratio * (hi - lo);
            psi2 = costAlongDirection(c2, theta_old, direction, fit_mask, P_data, T_data, sigma);
        }
    }

    return (psi1 <= psi2) ? c1 : c2;
}

// Steepest-descent optimizer over {W0, v0, s0}.
void fitMargulesParams(const vector<double> &P_data, const vector<double> &T_data, const vector<double> &sigma,
                       vector<bool> fit_mask = {}, int max_iterations = 200,
                       double gradient_tolerance = 1e-8, double cost_tolerance = 1e-10)
{
    if (fit_mask.empty())
        fit_mask.assign(g_marg_params.size(), true);

    double psi_current = costFunction(P_data, T_data, sigma);
    cout << "iter 0: Psi = " << psi_current << '\n';

    for (int iteration = 1; iteration <= max_iterations; ++iteration)
    {
        vector<double> gradient = costGradient(P_data, T_data, sigma, fit_mask);

        double gradient_norm_squared = 0.0;
        for (size_t i = 0; i < gradient.size(); ++i)
            if (fit_mask[i])
                gradient_norm_squared += gradient[i] * gradient[i];
        double gradient_norm = std::sqrt(gradient_norm_squared);

        cout << "gradient: ";
        for (double value : gradient)
            cout << value << " ";
        cout << " |gradient| = " << gradient_norm << '\n';

        if (!std::isfinite(gradient_norm))
        {
            cout << "Non-finite gradient; stopping.\n";
            break;
        }
        if (gradient_norm < gradient_tolerance)
        {
            cout << "Converged by gradient tolerance.\n";
            break;
        }

        vector<double> direction(gradient.size(), 0.0);
        for (size_t i = 0; i < gradient.size(); ++i)
            if (fit_mask[i])
                direction[i] = -gradient[i] / gradient_norm;

        const vector<double> theta_old = g_marg_params;
        double bracket_lo = 0.0, bracket_hi = 0.0;

        bool bracket_found = bracketLineMinimum(theta_old, direction, fit_mask, P_data, T_data, sigma,
                                                psi_current, bracket_lo, bracket_hi);
        if (!bracket_found)
        {
            g_marg_params = theta_old;
            cout << "Could not bracket a finite line minimum.\n"
                 << "The step may be too small, the gradient may be numerically noisy, "
                 << "or Psi may decrease without reaching a finite minimum.\n";
            break;
        }

        double best_step = goldenSectionSearch(theta_old, direction, fit_mask, P_data, T_data, sigma,
                                               bracket_lo, bracket_hi);
        double psi_new = costAlongDirection(best_step, theta_old, direction, fit_mask, P_data, T_data, sigma);

        if (!std::isfinite(psi_new) || psi_new >= psi_current)
        {
            g_marg_params = theta_old;
            cout << "Line search did not improve Psi; stopping.\n";
            break;
        }

        double relative_improvement = (psi_current - psi_new) / std::max(1.0, std::abs(psi_current));
        psi_current = psi_new;

        cout << "iter " << iteration << ": Psi = " << psi_current
             << ", step = " << best_step
             << ", bracket = [" << bracket_lo << ", " << bracket_hi << "]\n";

        if (relative_improvement < cost_tolerance)
        {
            cout << "Converged by cost tolerance.\n";
            break;
        }
    }

    cout << "Final parameters:\n";
    for (size_t i = 0; i < g_marg_params.size(); ++i)
        cout << param_names[i] << ": " << g_marg_params[i] << "  ";
    cout << '\n';
}

int main()
{
    // ------------------------------------------------------------------
    // 1. Your MgSiO3 (bridgmanite) congruent melting data: pressure (Pa),
    //    measured melting T (K), and uncertainty sigma (K) per point.
    //    REPLACE THESE PLACEHOLDER VALUES WITH YOUR REAL DATA.
    // ------------------------------------------------------------------
    vector<double> P_data = {
        29.0287e9, 33.979e9, 39.3875e9, 45.376e9, 50.3584e9,
        55.0123e9, 59.6178e9, 66.1752e9, 71.0533e9, 79.3605e9,
        88.7205e9, 99.6712e9, 109.093e9, 119.788e9, 128.306e9,
        135.025e9, 141.94e9};

    vector<double> T_data = {
        3139.66, 3352.26, 3564.9, 3744.41, 3924.47,
        4050.74, 4159.54, 4310.53, 4430.89, 4602.91,
        4752.28, 4942.9, 5086.86, 5221.79, 5336.68,
        5429.46, 5501.67};

    vector<double> sigma = {
        50, 50, 50, 50, 50,
        50, 50, 50, 50, 50,
        50, 50, 50, 50, 50,
        50, 50};

    // ------------------------------------------------------------------
    // 2. Choose which of the 3 Margules parameters to optimize.
    //    Order matches g_marg_params: {W0, v0, s0}
    // ------------------------------------------------------------------
    vector<bool> fit_mask = {
        true, // W0
        true, // v0
        true  // s0
    };

    if (P_data.empty())
    {
        cerr << "No data loaded -- fill in P_data/T_data/sigma in main() before running.\n";
        return 1;
    }

    cout << "Starting parameters:\n";
    for (size_t i = 0; i < g_marg_params.size(); ++i)
        cout << param_names[i] << ": " << g_marg_params[i] << "  ";
    cout << "\n\n";

    double psi_start = costFunction(P_data, T_data, sigma);
    cout << "Initial Psi = " << psi_start << "\n\n";

    fitMargulesParams(P_data, T_data, sigma, fit_mask, /*max_iter=*/200, /*grad_tol=*/1e-8);

    double psi_final = costFunction(P_data, T_data, sigma);
    cout << "\nFinal Psi = " << psi_final << " (started at " << psi_start << ")\n";

    // ------------------------------------------------------------------
    // 3. Write the fitted melting curve and the data points to file for
    //    plotting alongside each other.
    // ------------------------------------------------------------------
    ofstream fit_curve("bridgmanite_fit_curve.txt");
    ofstream data_pts("bridgmanite_data_points.txt");
    if (!fit_curve.is_open() || !data_pts.is_open())
    {
        cerr << "Error: Could not open output files!" << endl;
        return 1;
    }

    double prevT = 0.0;
    bool have_prev = false;
    for (double P_GPa = 20; P_GPa <= 150; P_GPa += 1)
    {
        double P_Pa = P_GPa * 1e9;
        double T_melt = findBridgmaniteMeltingT(P_Pa, prevT, have_prev);
        if (T_melt > 0)
        {
            fit_curve << P_GPa << " " << T_melt << "\n";
            prevT = T_melt;
            have_prev = true;
        }
    }
    fit_curve.close();

    for (size_t i = 0; i < P_data.size(); ++i)
        data_pts << P_data[i] / 1e9 << " " << T_data[i] << " " << sigma[i] << "\n";
    data_pts.close();

    std::string cmd =
        "gnuplot -p -e \""
        "set title 'MgSiO3 Bridgmanite Melting Curve: Fit vs Data';"
        "set xlabel 'Pressure (GPa)';"
        "set ylabel 'Temperature (K)';"
        "set xrange [0:*];"
        "set yrange [0:*];"
        "set grid;"
        "plot 'bridgmanite_fit_curve.txt' with lines title 'Fitted model', "
        "     'bridgmanite_data_points.txt' using 1:2:3 with yerrorbars title 'Data'\"";
    system(cmd.c_str());

    return 0;
}

/* g++ -std=c++11 \
fit_bridgmanite_margules.cpp \
CGgibbsmin.cpp \
gibbse.cpp \
element.cpp \
solution.cpp \
initcomp.cpp \
massb_oxide.cpp \
-o fit_bridgmanite_margules */
