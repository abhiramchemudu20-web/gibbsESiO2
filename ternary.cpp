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
   static tensor1d<double> *z = nullptr;


   if (!v)
   {
       v = new tensor1d<double>(0.0, 6);
       (*v)[0] = 2.62623e+10;
       (*v)[1] = 4.25195;
       (*v)[2] = 1.54054e-05;
       (*v)[3] = 3.32459; //C0: 3.32459
       (*v)[4] = 0.0559212; //C1: 0.0559212
       (*v)[5] = 0.238776;


       w = new tensor1d<double>(0.0, 1);
       (*w)[0] = 0.96;
       z = new tensor1d<double>(0.0, 1);
       (*z)[0] = -0.38;
   }


   if (name == "SiO2(l)")
   {
       return Molecule_Gibbs("SiO2(l)", T, P, *v).getGibbsE();
   }
   else if (name == "MgO(l)")
   {
       return Molecule_Gibbs(name, T, P, *w).getGibbsE();
   }
   else if (name == "FeO(l)")
   {
       return Molecule_Gibbs(name, T, P, *z).getGibbsE();
   }
   return Molecule_Gibbs(name, T, P).getGibbsE();
}


struct PhaseData
{
   double T, mMg_s, mSi_s, mMg_l, mSi_l;
};


struct SolidComposition
{
   double n_MgO, n_FeO, n_MgSiO3, n_FeSiO3;
   double x_MgO, x_FeO, x_MgSiO3, x_FeSiO3;
};


SolidComposition solve_nMgO(double N_Mg, double N_Fe, double N_Si, double total_mu0, double T)
{
   double K = std::exp(-total_mu0 / (R * T));


   double A = N_Mg + N_Fe - N_Si; // total fp moles
   double B = N_Si;               // total bm moles


   double coeff_a = 1.0 - K;
   double coeff_b = (N_Si - N_Mg) + K * (A + N_Mg);
   double coeff_c = -K * A * N_Mg;


   double discriminant = coeff_b * coeff_b - 4.0 * coeff_a * coeff_c;
   double root1 = (-coeff_b + std::sqrt(discriminant)) / (2.0 * coeff_a);
   double root2 = (-coeff_b - std::sqrt(discriminant)) / (2.0 * coeff_a);


   // has to be 0 < n_MgO < A to be valid
   double n_MgO = -1.0;
   int valid_count = 0;


   if (root1 < A && root1 > 0)
   {
       n_MgO = root1;
   }
   else if (root2 < A && root2 > 0)
   {
       n_MgO = root2;
   }


   double n_MgSiO3 = N_Mg - n_MgO;
   double n_FeSiO3 = N_Si - N_Mg + n_MgO;
   double n_FeO = N_Fe - N_Si + N_Mg - n_MgO;


   SolidComposition result;
   result.n_MgO = n_MgO;
   result.n_FeO = n_FeO;
   result.n_MgSiO3 = n_MgSiO3;
   result.n_FeSiO3 = n_FeSiO3;
   result.x_MgO = n_MgO / A;
   result.x_FeO = n_FeO / A;
   result.x_MgSiO3 = n_MgSiO3 / B;
   result.x_FeSiO3 = n_FeSiO3 / B;


   return result;
}


struct LiquidComposition
{
   double xMgO, xFeO, xSiO2; // x_MgO, x_FeO, x_SiO2
   bool converged;
   bool on_solidus;
};


LiquidComposition solve_liquid(const SolidComposition &solid, double T)
{
   const double tol = 1e-3;


   double mu_MgSiO3_s = mu1("MgSiO3(p)", T) * R * T;
   double mu_FeSiO3_s = mu1("FeSiO3(p)", T) * R * T;
   double mu_MgO_s = mu1("MgO(p)", T) * R * T;


   double mu_MgO_l = mu1("MgO(l)", T) * R * T;
   double mu_FeO_l = mu1("FeO(l)", T) * R * T;
   double mu_SiO2_l = mu1("SiO2(l)", T) * R * T;


   double xMg_br = solid.x_MgSiO3;
   double xFe_br = solid.x_FeSiO3;
   double xMgO_pe = solid.x_MgO;


   // Solid potentials
   double solid0 = mu_MgSiO3_s + R * T * std::log(xMg_br);
   double solid1 = mu_FeSiO3_s + R * T * std::log(xFe_br);
   double solid2 = mu_MgO_s + R * T * std::log(xMgO_pe);


   // Required liquid potentials to be in equilibrium with the solid
   double target_mu_MgO = solid2;
   double target_mu_SiO2 = solid0 - solid2;
   double target_mu_FeO = solid1 - target_mu_SiO2;


   // Isolate the temperature-independent parts for the iteration
   double T_MgO = target_mu_MgO - mu_MgO_l;
   double T_FeO = target_mu_FeO - mu_FeO_l;
   double T_SiO2 = target_mu_SiO2 - mu_SiO2_l;


   // Symmetric guess
   double x0 = 0.333, x1 = 0.333, x2 = 0.334;


   double W_MgSi = -127e3 + 1.31e-6 * P - 3.4 * (T - 1500);
   double W_FeSi = -100e3 + 0.47e-6 * P - 3.4 * (T - 1500);


   bool converged = false;


   for (int i = 0; i < 1000; i++)
   {
       // 1. Calculate Activity coefficients using CURRENT x
       double RTloggamma_MgO = ((1.0 - x0) * W_MgSi - x1 * W_FeSi) * x2;
       double RTloggamma_FeO = ((1.0 - x1) * W_FeSi - x0 * W_MgSi) * x2;
       double RTloggamma_SiO2 = (x0 * W_MgSi + x1 * W_FeSi) * (x0 + x1);


       // 2. Calculate NEXT x using explicit exponential formulation
       double next_x0 = std::exp((T_MgO - RTloggamma_MgO) / (R * T));
       double next_x1 = std::exp((T_FeO - RTloggamma_FeO) / (R * T));
       double next_x2 = std::exp((T_SiO2 - RTloggamma_SiO2) / (R * T));


       // 3. Check for convergence
       if (std::abs(next_x0 - x0) < tol &&
           std::abs(next_x1 - x1) < tol &&
           std::abs(next_x2 - x2) < tol)
       {
           x0 = next_x0;
           x1 = next_x1;
           x2 = next_x2;
           converged = true;
           break;
       }


       // 4. Update x with a damping factor (0.5) to prevent numerical oscillation
       x0 = (x0 * 0.5) + (next_x0 * 0.5);
       x1 = (x1 * 0.5) + (next_x1 * 0.5);
       x2 = (x2 * 0.5) + (next_x2 * 0.5);
   }


   if (converged)
   {
       double sum = x0 + x1 + x2;
       // If the equilibrium fractions sum to 1, we are on the solidus
       if (std::abs(sum - 1.0) < 1e-4)
       {
           return {x0, x1, x2, true, true};
       }
       return {x0, x1, x2, true, false};
   }


   return {x0, x1, x2, false, false};
}


double find_solidus(double N_Mg, double N_Fe, double N_Si)
{
   string Mg_s = "MgO(p)", Si_s = "SiO2(c)", Fe_s = "FeO(p)", Mg_br = "MgSiO3(p)", Fe_br = "FeSiO3(p)";
   string Mg_l = "MgO(l)", Si_l = "SiO2(l)", Fe_l = "FeO(l)";
   double T_low = 2000.0;
   double T_high = 15000.0;
   double T_tol = 1e-10; // Stop if the temperature bracket is smaller than this
   int max_iter = 100;
   LiquidComposition best_liq;
   double solidus_T = 0.0;
   bool found = false;
   for (int iter = 0; iter < max_iter; ++iter)
   {
       double T_mid = 0.5 * (T_low + T_high);


       double delta_mu0 = mu1(Mg_s, T_mid) * R * T_mid - mu1(Fe_s, T_mid) * R * T_mid - mu1(Mg_br, T_mid) * R * T_mid + mu1(Fe_br, T_mid) * R * T_mid;
       SolidComposition solid = solve_nMgO(N_Mg, N_Fe, N_Si, delta_mu0, T_mid);
       LiquidComposition liq = solve_liquid(solid, T_mid);


       double sum = liq.xMgO + liq.xFeO + liq.xSiO2;
       // std::cout << "Iter " << iter << ": T = " << T_mid << " K | sum = " << sum << "\n";


       // Check if we hit the solidus target (sum is 1.0 within tolerance)
       if (std::abs(sum - 1.0) < 1e-4 || (T_high - T_low) < T_tol)
       {
           solidus_T = T_mid;
           best_liq = liq;
           found = true;
           break;
       }


       // Bisection Logic
       if (sum < 1.0)
       {
           T_low = T_mid; // Sum is too low, we need a higher temperature
       }
       else
       {
           T_high = T_mid; // Sum is too high, we need a lower temperature
       }
   }
   return solidus_T;
}


double find_Br_liquidus(double N_Mg, double N_Fe, double N_Si)
{
   string Mg_br = "MgSiO3(p)", Fe_br = "FeSiO3(p)";
   string Mg_l = "MgO(l)", Si_l = "SiO2(l)", Fe_l = "FeO(l)";


   double xMgO = N_Mg / (N_Mg + N_Fe + N_Si);
   double xFeO = N_Fe / (N_Mg + N_Fe + N_Si);
   double xSiO2 = N_Si / (N_Mg + N_Fe + N_Si);


   auto liquidus_eq = [&](double T) -> double
   {
       double W_MgSi = -127e3 + 1.31e-6 * P - 3.4 * (T - 1500);
       double W_FeSi = -100e3 + 0.47e-6 * P - 3.4 * (T - 1500);


       double xBr_Fe = exp(
           (mu1(Fe_l, T) * R * T + ((1.0 - xFeO) * W_FeSi - xMgO * W_MgSi) * xSiO2 + R * T * log(xFeO) + mu1(Si_l, T) * R * T + (xMgO * W_MgSi + xFeO * W_FeSi) * (xMgO + xFeO) + R * T * log(xSiO2) - mu1(Fe_br, T) * R * T) / (R * T));


       if (xBr_Fe >= 1.0 || xBr_Fe <= 0.0)
       {
           return 999.0;
       }


       return mu1(Mg_l, T) * R * T + ((1.0 - xMgO) * W_MgSi - xFeO * W_FeSi) * xSiO2 + R * T * log(xMgO) + mu1(Si_l, T) * R * T + (xMgO * W_MgSi + xFeO * W_FeSi) * (xMgO + xFeO) + R * T * log(xSiO2) - mu1(Mg_br, T) * R * T - R * T * log(1.0 - xBr_Fe);
   };


   double T_low = 2000.0, T_high = 10000.0;
   double f_low = liquidus_eq(T_low);
   double f_high = liquidus_eq(T_high);


   for (int i = 0; i < 1000; i++)
   {
       double T_mid = 0.5 * (T_low + T_high);
       double f_mid = liquidus_eq(T_mid);


       if (std::abs(f_mid) < 1e-6)
       {
           return T_mid;
       }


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


double find_Pe_liquidus(double N_Mg, double N_Fe, double N_Si)
{
   string Mg_s = "MgO(p)", Si_s = "SiO2(c)", Fe_s = "FeO(p)", Mg_br = "MgSiO3(p)", Fe_br = "FeSiO3(p)";
   string Mg_l = "MgO(l)", Si_l = "SiO2(l)", Fe_l = "FeO(l)";


   double xMgO = N_Mg / (N_Mg + N_Fe + N_Si);
   double xFeO = N_Fe / (N_Mg + N_Fe + N_Si);
   double xSiO2 = N_Si / (N_Mg + N_Fe + N_Si);
   auto liquidus_eq = [&](double T) -> double
   {
       double W_MgSi = -127e3 + 1.31e-6 * P - 3.4 * (T - 1500);
       double W_FeSi = -100e3 + 0.47e-6 * P - 3.4 * (T - 1500);


       double xPe_Fe = exp((mu1(Fe_l, T) * R * T + ((1.0 - xFeO) * W_FeSi - xMgO * W_MgSi) * xSiO2 + R * T * log(xFeO) - mu1(Fe_s, T) * R * T) / (R * T));
       if (xPe_Fe >= 1.0 || xPe_Fe <= 0.0)
       {
           return 999.0;
       }
       return mu1(Mg_l, T) * R * T + ((1.0 - xMgO) * W_MgSi - xFeO * W_FeSi) * xSiO2 + R * T * log(xMgO) - mu1(Mg_s, T) * R * T - R * T * log(1 - xPe_Fe);
   };
   double T_low = 2000.0, T_high = 10000.0;
   double f_low = liquidus_eq(T_low);
   double f_high = liquidus_eq(T_high);


   for (int i = 0; i < 1000; i++)
   {
       double T_mid = 0.5 * (T_low + T_high);
       double f_mid = liquidus_eq(T_mid);


       if (std::abs(f_mid) < 1e-6)
       {
           return T_mid;
       }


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


int main()
{
   ofstream file("data.txt");
   ofstream file2("data2.txt");
   ofstream file3("data3.txt");
   if (!file.is_open() || !file2.is_open() || !file3.is_open())
   {
       cerr << "Error: Could not open output files!" << endl;
       return 1;
   }


   string Mg_s = "MgO(p)", Si_s = "SiO2(c)", Fe_s = "FeO(p)", Mg_br = "MgSiO3(p)", Fe_br = "FeSiO3(p)";
   string Mg_l = "MgO(l)", Si_l = "SiO2(l)", Fe_l = "FeO(l)";


   double N_Mg = 0.675;
   double N_Fe = 0.075;
   double N_Si = 0.25;
   for (double xSiO2 = 0.01; xSiO2 < 0.5; xSiO2 += 0.01)
   {
       // N_Mg = 9*N_Fe
       // N_Si/10N_Fe+N_Si = xSiO2
       N_Si = 1;
       N_Fe = ((N_Si / xSiO2) - N_Si) / 10; // 0.3
       N_Mg = 9 * N_Fe;                     // 2.7
       file3 << xSiO2 << " " << find_solidus(N_Mg, N_Fe, N_Si) << "\n";
       // cout << "xSiO2: " << xSiO2 << "Solidus Temperatrure: " << find_solidus(N_Mg, N_Fe, N_Si) << endl;
       double br_temp = find_Br_liquidus(N_Mg, N_Fe, N_Si);
       double pe_temp = find_Pe_liquidus(N_Mg, N_Fe, N_Si);
       if (pe_temp > br_temp)
       {
           file2 << xSiO2 << " " << pe_temp << "\n";
       }
       else
       {
           file2 << xSiO2 << " " << br_temp << "\n";
       }
       cout << "xSiO2: " << xSiO2 << "Liquidus Temperatrure: " << find_Br_liquidus(N_Mg, N_Fe, N_Si) << endl;
   }
   // Bisection Setup


   file.close();
   file2.close();
   file3.close();


   double P_GPa = P / 1e9;
   std::string cmd =
       "gnuplot -p -e \""
       "set title 'MgO-FeO-SiO2 Phase Diagram (" +
       std::to_string(P_GPa) + " GPa)';"
                               "set xlabel 'Mole Fraction xSiO2';"
                               "set ylabel 'Temperature (K)';"
                               "set yrange [1000:10000];"
                               "set grid;"
                               "plot 'data.txt'  with linespoints title 'Cotectic', "
                               "     'data2.txt' with linespoints title 'Liquidus', "
                               "     'data3.txt' with linespoints title 'Solidus'\"";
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



