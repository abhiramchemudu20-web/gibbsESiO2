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
       (*v)[0] = 2.62623e+10;
       (*v)[1] = 4.25195;
       (*v)[2] = 1.54054e-05;
       (*v)[3] = 3.32459;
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
double mu2(const std::string &name, double T, double P)
{
   static tensor1d<double> *v = nullptr;
   static tensor1d<double> *w = nullptr;
   if (!v)
   {
       v = new tensor1d<double>(0.0, 6);
       (*v)[0] = 2.62623e+10; //K0
       (*v)[1] = 4.25195; //K'0
       (*v)[2] = 1.54054e-05; //a0
       (*v)[3] = 3.32459*0+167; //C0
       (*v)[4] = 0.0559212*0; //C1
       (*v)[5] = 0.238776; //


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
double getHeatCapacity(double T, double P) {
    double dT = -0.5;
    double G0 = mu2("SiO2(l)", T, P)*R*T;
    double G1 = mu2("SiO2(l)", T+dT, P)*R*(T+dT);
    double G2 = mu2("SiO2(l)", T+dT*2, P)*R*(T+dT*2);
    double Cp = -T*(G2-2*G1+G0)/((dT)*dT);
    return Cp;
}
int main()
{
   ofstream file("data.txt");
   ofstream file2("data2.txt");
   if (!file.is_open() || !file2.is_open())
   {
       cerr << "Error: Could not open output files!" << endl;
       return 1;
   }
   string Mg_s = "MgO(p)", Si_s = "SiO2(t)";
   string Mg_l = "MgO(l)", Si_l = "SiO2(l)";
   double Tmin = 1;
   double Tmax = 15000;
   double dT = 1;
   double xSiO2;
   cout << getHeatCapacity(3000, 30e9) << endl;
   for (double P_GPa = 10; P_GPa < 20000; P_GPa += 2)
   {
    //    double P_Pa = P_GPa * 1e9;
    //    double T_lo = Tmin, T_hi = Tmax;
    //    double f_lo = mu2(Si_s, T_lo, P_Pa) - mu2(Si_l, T_lo, P_Pa);
    //    double f_hi = mu2(Si_s, T_hi, P_Pa) - mu2(Si_l, T_hi, P_Pa);


    //    double T_melt = 0.0;
    //    for (int i = 0; i < 1000; i++)
    //    {
    //        double T_mid = 0.5 * (T_lo + T_hi);
    //        double f_mid = mu2(Si_s, T_mid, P_Pa) - mu2(Si_l, T_mid, P_Pa);
    //        if (abs(f_mid) < 1e-6)
    //        {
    //            T_melt = T_mid;
    //            break;
    //        }
    //        if (f_lo * f_mid < 0)
    //        {
    //            T_hi = T_mid;
    //            f_hi = f_mid;
    //        }
    //        else
    //        {
    //            T_lo = T_mid;
    //            f_lo = f_mid;
    //        }
    //        T_melt = 0.5 * (T_lo + T_hi);
    //    }


       //cout << "P=" << P_GPa << " GPa, T_melt=" << T_melt << " K\n";
       //Graph chemical potential vs temperaaturea at 135 GPa
       file << P_GPa << " " << mu2(Si_s, P_GPa, 130e9) << "\n";
       file2 << P_GPa << " " << mu2(Si_l, P_GPa, 130e9) << "\n";
   }
   std::cout << mu2("SiO2(l)", 4100.0, 130e9) << '\n';
   file.close();
   file2.close();
   double P_GPa = P / 1e9;
    std::string cmd =
        "gnuplot -p -e \""
                "set xrange [2000:20000];"
        "set title 'MgO-SiO2 Phase Diagram (" +
        std::to_string(P_GPa) + " GPa)';"
        "set xlabel 'Mole Fraction xSiO2 (xSiO2)';"
        "set ylabel 'Temperature (K)';"
        "set grid;"
        "plot 'data.txt' with linespoints title 'Solidus', "
        "     'data2.txt' with linespoints title 'Liquidus'\"";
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
