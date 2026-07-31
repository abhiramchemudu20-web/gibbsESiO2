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
        (*v)[0] = 2.62623e+10;       // K0
        (*v)[1] = 4.25195;           // K'0
        (*v)[2] = 1.54054e-05;       // a0
        (*v)[3] = 3.32459 * 0 + 167; // C0
        (*v)[4] = 0.0559212 * 0;     // C1
        (*v)[5] = 0.238776;          //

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
double deltaMu(double T, double pressure)
{
    return mu2("SiO2(t)", T, pressure) - mu2("SiO2(l)", T, pressure);
}
bool bisectMeltingRoot(
    double pressure,
    double T_low,
    double T_high,
    double &T_root)
{
    double f_low = deltaMu(T_low, pressure);
    double f_high = deltaMu(T_high, pressure);

    /*
     * We specifically want the physical crossing:
     *
     * below melting:  Gsolid < Gliquid, so deltaMu < 0
     * above melting:  Gsolid > Gliquid, so deltaMu > 0
     */
    if (!(f_low <= 0.0 && f_high >= 0.0))
        return false;

    for (int i = 0; i < 60; ++i)
    {
        double T_mid = 0.5 * (T_low + T_high);
        double f_mid = deltaMu(T_mid, pressure);

        if (!std::isfinite(f_mid))
            return false;

        if (std::abs(f_mid) < 1e-8 ||
            std::abs(T_high - T_low) < 1e-4)
        {
            T_root = T_mid;
            return true;
        }

        if (f_mid >= 0.0)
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

    T_root = 0.5 * (T_low + T_high);
    return true;
}

bool findMeltingTemperature(
    double pressure,
    double Tmin,
    double Tmax,
    double scanStep,
    double &T_root)
{
    double previousT = Tmin;
    double previousF = deltaMu(previousT, pressure);

    if (!std::isfinite(previousF))
        return false;

    if (std::abs(previousF) < 1e-8)
    {
        T_root = previousT;
        return true;
    }

    for (double currentT = Tmin + scanStep;
         currentT <= Tmax;
         currentT += scanStep)
    {
        double currentF = deltaMu(currentT, pressure);

        if (!std::isfinite(currentF))
            return false;

        if (std::abs(currentF) < 1e-8)
        {
            T_root = currentT;
            return true;
        }

        // Locate the negative-to-positive physical crossing.
        if (previousF < 0.0 && currentF > 0.0)
        {
            return bisectMeltingRoot(
                pressure,
                previousT,
                currentT,
                T_root);
        }

        previousT = currentT;
        previousF = currentF;
    }

    return false;
}
double getHeatCapacity(double T, double P)
{
    double dT = -0.5;
    double G0 = mu2("SiO2(l)", T, P) * R * T;
    double G1 = mu2("SiO2(l)", T + dT, P) * R * (T + dT);
    double G2 = mu2("SiO2(l)", T + dT * 2, P) * R * (T + dT * 2);
    double Cp = -T * (G2 - 2 * G1 + G0) / ((dT)*dT);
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
    double dT = 1;
    double xSiO2;
    cout << getHeatCapacity(3000, 30e9) << endl;
    const double Tmin = 2000.0;
    const double Tmax = 15000.0;
    const double scanStep = 100.0;

    for (double pressureGPa = 15.0;
         pressureGPa < 150.0;
         pressureGPa += 2.0)
    {
        double pressurePa = pressureGPa * 1e9;
        double meltingTemperature = 0.0;

        bool found = findMeltingTemperature(
            pressurePa,
            Tmin,
            Tmax,
            scanStep,
            meltingTemperature);

        if (found)
        {
            cout << "P = " << pressureGPa
                 << " GPa, T_melt = "
                 << meltingTemperature << " K\n";

            file << pressureGPa
                 << " "
                 << meltingTemperature
                 << '\n';
        }
        else
        {
            cerr << "No physical melting root found at "
                 << pressureGPa << " GPa\n";
        }
    }
    std::cout << mu2("SiO2(l)", 4100.0, 25e9) << '\n';
    std::cout << mu2("SiO2(t)", 4100.0, 25e9) << '\n';
    vector<double> P_data = { 50.7e9, 76.8e9, 14000000000, 25000000000, 28000000000, 37000000000, 37000000000, 40000000000, 42000000000, 38000000000, 36000000000, 46000000000, 55000000000, 60000000000, 66000000000, 74000000000, 102000000000, 101000000000, 117000000000, 114000000000};
    vector<double> T_data = {5210, 5515, 2816, 3877, 3835.5, 4751, 4616, 4904, 4979.5, 4596, 4400, 4865.5, 4865.5, 4941.5, 5129.5, 4941.5, 5604.5, 5533, 6163, 5957};
    vector<double> sigma  = {200,   200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200};
    for(int i = 0; i < P_data.size(); i++) {
        file2 << P_data[i]/1e9 << " " << T_data[i] << " " << sigma[i] << "\n";
    }
    file.close();
    file2.close();
    double P_GPa = P / 1e9;
    std::string cmd =
    "gnuplot -p -e \""
    "set title 'SiO2 Melting Curve';"
    "set xlabel 'Pressure (GPa)';"
    "set ylabel 'Melting Temperature (K)';"
    "set grid;"
    "plot "
    "'data.txt' using 1:2 with linespoints "
    "title 'SiO2 melting curve', "
    "'data2.txt' using 1:2:3 with yerrorbars "
    "title 'Experimental data'\"";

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
