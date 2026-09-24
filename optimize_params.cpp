#include "./CGgibbsmin.h"
#include "./gibbse.h"
#include <fstream>
#include <iostream>
#include <cmath>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <limits>

using namespace std;


constexpr double P = 100e9;


double mu1(const std::string &name, double T)
{
   static tensor1d<double> *v = nullptr;
   static tensor1d<double> *w = nullptr;
   if (!v)
   {
       v = new tensor1d<double>(0.0, 6);
       (*v)[0] = 1.22623e+10; // K0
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
    7e+10, 4.25195, 1.54054e-5, 90, 0.0559212*0, 3.38776
    //K0, K'0, a0, C0, C1, anderson
};
vector<string> param_names = {"K0", "K0'", "alpha0", "C0", "C1", "d0"}; 
const vector<double> g_param_scale = {
    1e10,  // K0
    1.0,   // K0'
    1e-5,  // alpha0
    10.0, // C0
    0.1,   // C1
    1.0    // d0
};
// bounds, same order as g_sio2l_params: {K0, K'0, a0, C0, C1, anderson}
vector<double> g_lower_bounds = {1e9,   1.01,  1e-6, -500.0, -10.0, 0.0};
vector<double> g_upper_bounds = {1e12,  10.0, 1.15e-4,  500.0,  10.0, 4.0};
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
// Evaluate Psi at:
//
// theta(c) = theta_old + c * direction * parameter_scale
//
// Only parameters selected by fit_mask are changed.
double costAlongDirection(
    double c,
    const vector<double>& theta_old,
    const vector<double>& direction,
    const vector<bool>& fit_mask,
    const vector<double>& P_data,
    const vector<double>& T_data,
    const vector<double>& sigma)
{
    // Start from exactly theta_old every time.
    g_sio2l_params = theta_old;

    for (size_t i = 0; i < theta_old.size(); ++i)
    {
        if (fit_mask[i])
        {
            g_sio2l_params[i] =
                theta_old[i]
                + c * direction[i] * g_param_scale[i];
        }
    }

    const double psi =
        costFunction(P_data, T_data, sigma);

    if (!std::isfinite(psi))
        return std::numeric_limits<double>::infinity();

    return psi;
}


// Finite-difference gradient with respect to scaled coordinates.
//
// A scaled coordinate change dz changes parameter i by:
//
// d(parameter_i) = dz * g_param_scale[i]
vector<double> costGradient(
    const vector<double>& P_data,
    const vector<double>& T_data,
    const vector<double>& sigma,
    const vector<bool>& fit_mask,
    double h = 1e-3)
{
    const vector<double> theta = g_sio2l_params;
    vector<double> gradient(theta.size(), 0.0);

    // Cost at the unperturbed point, useful for one-sided differences.
    const double psi0 =
        costFunction(P_data, T_data, sigma);

    for (size_t i = 0; i < theta.size(); ++i)
    {
        if (!fit_mask[i])
            continue;

        // Positive perturbation
        g_sio2l_params = theta;
        g_sio2l_params[i] =
            theta[i] + h * g_param_scale[i];

        const double psi_plus =
            costFunction(P_data, T_data, sigma);

        // Negative perturbation
        g_sio2l_params = theta;
        g_sio2l_params[i] =
            theta[i] - h * g_param_scale[i];

        const double psi_minus =
            costFunction(P_data, T_data, sigma);

        // Prefer a central difference.
        if (std::isfinite(psi_plus) &&
            std::isfinite(psi_minus))
        {
            gradient[i] =
                (psi_plus - psi_minus) / (2.0 * h);
        }
        // Fall back to one-sided differences if necessary.
        else if (std::isfinite(psi_plus) &&
                 std::isfinite(psi0))
        {
            gradient[i] =
                (psi_plus - psi0) / h;
        }
        else if (std::isfinite(psi_minus) &&
                 std::isfinite(psi0))
        {
            gradient[i] =
                (psi0 - psi_minus) / h;
        }
        else
        {
            gradient[i] = 0.0;
        }
    }

    // Restore the original parameters.
    g_sio2l_params = theta;

    return gradient;
}


// Search for an interval [lo, hi] containing a minimum along the
// negative-gradient direction.
//
// First find a step that improves Psi. Then repeatedly double the step
// until Psi begins increasing.
bool bracketLineMinimum(
    const vector<double>& theta_old,
    const vector<double>& direction,
    const vector<bool>& fit_mask,
    const vector<double>& P_data,
    const vector<double>& T_data,
    const vector<double>& sigma,
    double psi_at_zero,
    double& lo,
    double& hi,
    double initial_step = 1e-3,
    int max_shrink = 30,
    int max_expand = 60)
{
    double step = initial_step;

    double psi_step = costAlongDirection(
        step,
        theta_old,
        direction,
        fit_mask,
        P_data,
        T_data,
        sigma
    );

    // The first guess may be too large. Shrink it until it improves.
    int shrink_count = 0;

    while (!(psi_step < psi_at_zero) &&
           shrink_count < max_shrink)
    {
        step *= 0.5;

        psi_step = costAlongDirection(
            step,
            theta_old,
            direction,
            fit_mask,
            P_data,
            T_data,
            sigma
        );

        ++shrink_count;
    }

    // No downhill step was found.
    if (!(psi_step < psi_at_zero))
    {
        g_sio2l_params = theta_old;
        return false;
    }

    double a = 0.0;
    double b = step;
    double psi_b = psi_step;

    double c = 2.0 * b;
    double psi_c = costAlongDirection(
        c,
        theta_old,
        direction,
        fit_mask,
        P_data,
        T_data,
        sigma
    );

    for (int i = 0; i < max_expand; ++i)
    {
        // We now have a lower interior value:
        //
        // Psi(b) < Psi(a)
        // Psi(b) <= Psi(c)
        if (!std::isfinite(psi_c) || psi_c >= psi_b)
        {
            lo = a;
            hi = c;
            g_sio2l_params = theta_old;
            return true;
        }

        // Still decreasing, so move farther along the line.
        a = b;
        b = c;
        psi_b = psi_c;

        c *= 2.0;

        psi_c = costAlongDirection(
            c,
            theta_old,
            direction,
            fit_mask,
            P_data,
            T_data,
            sigma
        );
    }

    // The cost continued decreasing during every expansion.
    // This suggests no finite minimum was bracketed.
    g_sio2l_params = theta_old;
    return false;
}


// Golden-section minimization of:
//
// Psi(theta_old + c * direction)
//
// over the already-bracketed interval [lo, hi].
double goldenSectionSearch(
    const vector<double>& theta_old,
    const vector<double>& direction,
    const vector<bool>& fit_mask,
    const vector<double>& P_data,
    const vector<double>& T_data,
    const vector<double>& sigma,
    double lo,
    double hi,
    double tolerance = 1e-7,
    int max_iterations = 200)
{
    const double golden_ratio =
        (std::sqrt(5.0) - 1.0) / 2.0;

    double c1 = hi - golden_ratio * (hi - lo);
    double c2 = lo + golden_ratio * (hi - lo);

    double psi1 = costAlongDirection(
        c1,
        theta_old,
        direction,
        fit_mask,
        P_data,
        T_data,
        sigma
    );

    double psi2 = costAlongDirection(
        c2,
        theta_old,
        direction,
        fit_mask,
        P_data,
        T_data,
        sigma
    );

    for (int iteration = 0;
         iteration < max_iterations;
         ++iteration)
    {
        const double width = hi - lo;

        if (width <= tolerance *
                     (1.0 + std::abs(lo) + std::abs(hi)))
        {
            break;
        }

        // Use <= so equal-cost flat regions favor the smaller step.
        if (psi1 <= psi2)
        {
            hi = c2;

            c2 = c1;
            psi2 = psi1;

            c1 = hi - golden_ratio * (hi - lo);

            psi1 = costAlongDirection(
                c1,
                theta_old,
                direction,
                fit_mask,
                P_data,
                T_data,
                sigma
            );
        }
        else
        {
            lo = c1;

            c1 = c2;
            psi1 = psi2;

            c2 = lo + golden_ratio * (hi - lo);

            psi2 = costAlongDirection(
                c2,
                theta_old,
                direction,
                fit_mask,
                P_data,
                T_data,
                sigma
            );
        }
    }

    // Return the better of the two final points.
    if (psi1 <= psi2)
        return c1;

    return c2;
}


// Steepest-descent optimizer.
void fitEOSParams(
    const vector<double>& P_data,
    const vector<double>& T_data,
    const vector<double>& sigma,
    vector<bool> fit_mask = {},
    int max_iterations = 200,
    double gradient_tolerance = 1e-8,
    double cost_tolerance = 1e-10)
{
    if (fit_mask.empty())
    {
        fit_mask.assign(
            g_sio2l_params.size(),
            true
        );
    }

    double psi_current =
        costFunction(P_data, T_data, sigma);

    cout << "iter 0: Psi = "
         << psi_current << '\n';

    for (int iteration = 1;
         iteration <= max_iterations;
         ++iteration)
    {
        vector<double> gradient =
            costGradient(
                P_data,
                T_data,
                sigma,
                fit_mask
            );

        double gradient_norm_squared = 0.0;

        for (size_t i = 0; i < gradient.size(); ++i)
        {
            if (fit_mask[i])
            {
                gradient_norm_squared +=
                    gradient[i] * gradient[i];
            }
        }

        const double gradient_norm =
            std::sqrt(gradient_norm_squared);

        cout << "gradient: ";

        for (double value : gradient)
            cout << value << " ";

        cout << " |gradient| = "
             << gradient_norm << '\n';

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

        // Unit steepest-descent direction:
        //
        // n = -gradient / |gradient|
        vector<double> direction(
            gradient.size(),
            0.0
        );

        for (size_t i = 0; i < gradient.size(); ++i)
        {
            if (fit_mask[i])
            {
                direction[i] =
                    -gradient[i] / gradient_norm;
            }
        }

        const vector<double> theta_old =
            g_sio2l_params;

        double bracket_lo = 0.0;
        double bracket_hi = 0.0;

        const bool bracket_found =
            bracketLineMinimum(
                theta_old,
                direction,
                fit_mask,
                P_data,
                T_data,
                sigma,
                psi_current,
                bracket_lo,
                bracket_hi
            );

        if (!bracket_found)
        {
            g_sio2l_params = theta_old;

            cout << "Could not bracket a finite line minimum.\n"
                 << "The step may be too small, the gradient may be "
                 << "numerically noisy, or Psi may decrease without "
                 << "reaching a finite minimum.\n";

            break;
        }

        const double best_step =
            goldenSectionSearch(
                theta_old,
                direction,
                fit_mask,
                P_data,
                T_data,
                sigma,
                bracket_lo,
                bracket_hi
            );

        const double psi_new =
            costAlongDirection(
                best_step,
                theta_old,
                direction,
                fit_mask,
                P_data,
                T_data,
                sigma
            );

        if (!std::isfinite(psi_new) ||
            psi_new >= psi_current)
        {
            g_sio2l_params = theta_old;

            cout << "Line search did not improve Psi; stopping.\n";
            break;
        }

        const double relative_improvement =
            (psi_current - psi_new) /
            std::max(1.0, std::abs(psi_current));

        psi_current = psi_new;

        cout << "iter " << iteration
             << ": Psi = " << psi_current
             << ", step = " << best_step
             << ", bracket = ["
             << bracket_lo << ", "
             << bracket_hi << "]\n";

        if (relative_improvement < cost_tolerance)
        {
            cout << "Converged by cost tolerance.\n";
            break;
        }
    }

    cout << "Final parameters:\n";

    for (int i = 0; i < g_sio2l_params.size(); i++) {
            cout << param_names[i] << ": " << g_sio2l_params[i] << " ";
    }
    cout << '\n';
}
int main()
{
    // ------------------------------------------------------------------
    // 1. Your data points: pressure (Pa), measured melting T (K), and
    //    uncertainty sigma (K) for each point. Replace with real data.
    // ------------------------------------------------------------------
    vector<double> P_data = {37968000000, 41335800000, 45032800000, 49843700000, 54017200000, 58734900000, 63746500000, 69501300000, 76625800000, 88610900000, 97921600000, 104521000000, 114886000000, 134000000000, 136000000000, 140679000000, 149957000000, 155918000000, 159863000000};
    vector<double> T_data = {4910.65, 5017.78, 5098.41, 5207.01, 5298.97, 5352.47, 5414, 5458.49, 5520.55, 5609.88, 5663.74, 5687.97, 5764.71, 5800, 5800, 5894.47, 5954.92, 6001.77, 6022.84};
    vector<double> sigma  = {50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50};

    // ------------------------------------------------------------------
    // 2. Choose which of the 6 EOS parameters to optimize.
    //    Order matches g_sio2l_params: {K0, K'0, a0, C0, C1, anderson}
    //    true  = let the optimizer adjust this parameter
    //    false = freeze it at its current value
    // ------------------------------------------------------------------
    vector<bool> fit_mask = {
        true,   // K0
        true,   // K'0
        true,   // a0
        true,  // C0   (frozen)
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

    double original_alpha0 = g_sio2l_params[2];

    for (double alpha0 = 5e-6;
        alpha0 <= 1.15e-4;
        alpha0 += 5e-6)
    {
        g_sio2l_params[2] = alpha0;

        cout << "alpha0 = " << alpha0
            << ", Psi = "
            << costFunction(P_data, T_data, sigma)
            << '\n';
    }

    g_sio2l_params[2] = original_alpha0;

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
    P_data = {0, 3347080000, 5039610000, 8425570000, 11486000000, 13000000000, 14367500000, 17950600000, 19798600000, 20609600000, 21938700000, 24039900000, 25695300000, 27724200000, 29166300000, 30913100000, 33016100000, 35237500000, 37968000000, 41335800000, 45032800000, 49843700000, 54017200000, 58734900000, 63746500000, 69501300000, 76625800000, 88610900000, 97921600000, 104521000000, 114886000000, 134000000000, 136000000000, 140679000000, 149957000000, 155918000000, 159863000000};
    T_data = {1943, 2523.02, 2771.15, 2885.91, 2966.9, 2977.2, 3005.14, 3066.89, 3340.45, 3534.86, 3700.57, 3988.19, 4146.46, 4300.88, 4423.01, 4562.13, 4682.33, 4808.07, 4910.65, 5017.78, 5098.41, 5207.01, 5298.97, 5352.47, 5414, 5458.49, 5520.55, 5609.88, 5663.74, 5687.97, 5764.71, 5800, 5800, 5894.47, 5954.92, 6001.77, 6022.84};
    sigma  = {50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50};
    for (size_t i = 0; i < P_data.size(); ++i)
    {
        data_pts << P_data[i] / 1e9 << " " << T_data[i] << " " << sigma[i] << "\n";
    }
    data_pts.close();
    double molarMass = 0.0600843;  
    double V0 = 24.5e-6;
    double K0 = 6.47e9;
    double K0d = 6.601;
    double alpha0 = 1.107e-05;
    double V = V0 * exp(alpha0 * (5000 - Tref)) / pow(1.0 + K0d * 70e9 / K0, 1.0 / K0d);
    cout << "Density at 5000 K and 70 GPa: " << molarMass/V << endl;
    std::string cmd =
        "gnuplot -p -e \""
        "set title 'SiO2 Melting Curve: Fit vs Data';"
        "set xlabel 'Pressure (GPa)';"
        "set ylabel 'Temperature (K)';"
        "set xrange [0:*];"
        "set yrange [0:*];"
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
