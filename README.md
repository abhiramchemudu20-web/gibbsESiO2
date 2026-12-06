# gibbsESiO2

Gibbs energy model and optimizer for SiO2-Feo-MgO system and beyond.


Current parameter yield:

Current smallest
vector<double> sio2_best = {1.277815e+11, 3.595666e+00, 2.975803e-05, 5.207316e+01, 0.0, 3.665367e+00};
vector<double> marg_best = {-1.476077e+05, 1.527348e-06, 4.223918e+00};

--- BEST PARAMETER SET FOUND (LOWEST TOTAL CHI^2) ---
Trial ID          : 88022
Lowest Total Chi^2: 28.863612  (Baseline: 31.864308, Delta: -3.000696)
  -> SiO2 Chi^2   : 20.333345  (Baseline: 23.107847, Delta: -2.774502)
  -> Mixing Chi^2 : 8.530267  (Baseline: 8.756462, Delta: -0.226194)
Eutectic Output   : xSiO2 = 0.308368, T = 3745.358276 K

Smallest realistic
vector<double> sio2_best = {1.639e+11, 3.4439, 2.20248e-05, 79.785, 0.0, 5.95672};
vector<double> marg_best = {-156314.0, 1.48176e-06, 3.9348};

--- BASELINE VALUES (at your fitted best-fit parameters) ---
SiO2 baseline Psi  : 196.87
Mixing baseline Psi: 62.2986
Baseline Eutectic  : xSiO2 = 0.308187, T = 3669.29 K


Just optimizer:
Final parameters:
K0: 8.46085e+10 K0': 3.84776 alpha0: 4.75484e-05 C0: 83.1454 C1: 0 d0: 3.00749 

Final Psi = 29.746 (started at 249677)
