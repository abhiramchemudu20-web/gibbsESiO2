#!/usr/bin/env python3
"""
Diagnostics for monte_carlo_results.csv.

Why do only a few parameters show trends in one-at-a-time scatter plots?
This script tests the usual suspects:
  1. noise floor        - how big must |r| be to mean anything at this N?
  2. box coverage       - which parameters does the data actually constrain?
  3. parameter coupling - are the accepted samples correlated with each other?
  4. joint regression   - how much of the eutectic variation do ALL params
                          explain together, and what does each add UNIQUELY?
  5. effective W        - the Margules W only matters through one combination
  6. baseline check     - is the "best fit" actually the minimum?
"""
import sys, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- must match monte_carlo_eutectic.cpp ---------------------------------
P_EUT = 50e9
RADIUS = 0.20
BASELINE = {"K0": 1.639e+11, "K0p": 3.4439, "alpha0": 2.20248e-05,
            "C0": 79.785, "d0": 5.95672,
            "W0": -156314, "v0": 1.48176e-06, "s0": 3.9348}
LABELS = {"K0": r"$K_0$ (Pa)", "K0p": r"$K_0'$", "alpha0": r"$\alpha_0$ (1/K)",
          "C0": r"$C_0$", "d0": r"$\delta_0$", "W0": r"$W_0$ (J/mol)",
          "v0": r"$v_0$ (m$^3$/mol)", "s0": r"$s_0$ (J/mol/K)"}
PARAMS = list(BASELINE)
# --------------------------------------------------------------------------


def fit_r2(Z, yz):
    """Least-squares fit of standardized y on standardized columns of Z."""
    A = np.column_stack([np.ones(len(yz)), Z])
    coef, *_ = np.linalg.lstsq(A, yz, rcond=None)
    pred = A @ coef
    ss_res = np.sum((yz - pred) ** 2)
    ss_tot = np.sum((yz - yz.mean()) ** 2)
    return coef[1:], pred, 1.0 - ss_res / ss_tot


def main():
    csv = sys.argv[1] if len(sys.argv) > 1 else "monte_carlo_results.csv"
    if not os.path.exists(csv):
        sys.exit(f"Could not find '{csv}'.")
    df = pd.read_csv(csv)
    n = len(df)
    y = df["xSiO2_eut"].to_numpy()
    print(f"Loaded {n} survivors from {csv}")
    print(f"xSiO2_eut range: {y.min():.5f} - {y.max():.5f}  (spread {y.max()-y.min():.5f}, std {y.std():.5f})\n")

    # 1. noise floor -------------------------------------------------------
    print(f"[1] NOISE FLOOR: with N={n}, |r| below ~{2/np.sqrt(n):.3f} is indistinguishable from zero (2 sigma).\n")

    # 2. box coverage ------------------------------------------------------
    print(f"[2] BOX COVERAGE (survivor range as a percent of the sampled +/-{RADIUS*100:.0f}% box)")
    print("    ~100%: data does not constrain it within the box; small: data constrains it.")
    print("    Also flags survivors pressed against a box edge (box may be clipping the true region).")
    for p in PARAMS:
        b = BASELINE[p]
        lo, hi = b - abs(b) * RADIUS, b + abs(b) * RADIUS
        x = df[p]
        cov = 100 * (x.max() - x.min()) / (hi - lo)
        edge = ""
        tol = 0.03 * (hi - lo)
        if x.min() - lo < tol: edge += " [touches LOWER edge]"
        if hi - x.max() < tol: edge += " [touches UPPER edge]"
        print(f"    {p:<7} {cov:5.1f}%{edge}")
    print()

    # 3. parameter-parameter coupling -------------------------------------
    C = df[PARAMS].corr()
    pairs = [(PARAMS[i], PARAMS[j], C.iloc[i, j])
             for i in range(len(PARAMS)) for j in range(i + 1, len(PARAMS))]
    pairs.sort(key=lambda t: -abs(t[2]))
    print("[3] STRONGEST PARAMETER-PARAMETER CORRELATIONS among survivors")
    print("    (inputs were sampled independently, so any coupling here was CREATED by the cost gates)")
    for a, b, r in pairs[:6]:
        print(f"    {a:<7} vs {b:<7} r = {r:+.3f}")
    print()

    fig, ax = plt.subplots(figsize=(6, 5), dpi=200)
    im = ax.imshow(C.values, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(PARAMS))); ax.set_xticklabels(PARAMS, rotation=45)
    ax.set_yticks(range(len(PARAMS))); ax.set_yticklabels(PARAMS)
    for i in range(len(PARAMS)):
        for j in range(len(PARAMS)):
            ax.text(j, i, f"{C.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, label="Pearson r")
    ax.set_title("Parameter correlations among accepted samples")
    fig.tight_layout(); fig.savefig("param_correlation_matrix.png"); plt.close(fig)

    # 4. joint regression --------------------------------------------------
    X = df[PARAMS].to_numpy()
    Z = (X - X.mean(0)) / X.std(0)
    yz = (y - y.mean()) / y.std()
    betas, pred, r2_full = fit_r2(Z, yz)
    print(f"[4] JOINT LINEAR REGRESSION on all 8 params: R^2 = {r2_full:.3f}")
    print("    'unique' = R^2 lost if this parameter is removed (its contribution NOT shared with others)")
    uniq = {}
    for j, p in enumerate(PARAMS):
        keep = [k for k in range(len(PARAMS)) if k != j]
        _, _, r2_wo = fit_r2(Z[:, keep], yz)
        uniq[p] = r2_full - r2_wo
    for j, p in sorted(enumerate(PARAMS), key=lambda t: -abs(betas[t[0]])):
        r_alone = np.corrcoef(df[p], y)[0, 1]
        print(f"    {p:<7} std.beta = {betas[j]:+.3f}   r alone = {r_alone:+.3f}   unique R^2 = {uniq[p]:.3f}")
    if r2_full < 0.5:
        print("    -> low joint R^2: the eutectic depends on these params nonlinearly or through combinations")
        print("       not captured by a plain linear fit (see [5]), or there is real noise in the eutectic solve.")
    print()

    # 5. effective Margules W at the eutectic ------------------------------
    Weff = df["W0"] + df["v0"] * P_EUT - df["s0"] * (df["T_eut"] - 1500.0)
    r_w = np.corrcoef(Weff, y)[0, 1]
    print("[5] EFFECTIVE MARGULES W at the eutectic's own (T, P):")
    print(f"    W_eff = W0 + v0*P - s0*(T_eut-1500)    corr with xSiO2_eut: r = {r_w:+.3f}")
    print("    (W0, v0, s0 only enter through this combination; individually they can look like noise)\n")

    # 6. baseline check ----------------------------------------------------
    if "norm_chi2_total" in df:
        print(f"[6] BASELINE CHECK: lowest normalized chi2 among survivors = {df['norm_chi2_total'].min():.3f}")
        if df["norm_chi2_total"].min() < 1.0:
            print("    < 1 means random samples fit BETTER than your 'optimized' baseline -> the optimizer")
            print("    did not reach the true minimum, and the search box is off-center.")
            b = df.loc[df["psi_total"].idxmin()]
            print("    Best survivor (candidate new center):")
            for p in PARAMS:
                print(f"      {p:<7} = {b[p]:.6g}")
        print()

    # figures --------------------------------------------------------------
    top = max(PARAMS, key=lambda p: abs(np.corrcoef(df[p], y)[0, 1]))
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), dpi=200, constrained_layout=True)
    a = axes[0, 0]
    a.scatter(df[top], y, s=5, c="k", alpha=0.5)
    a.set_xlabel(LABELS[top]); a.set_ylabel(r"Eutectic $X_{SiO_2}$"); a.set_title(f"(a) best single parameter: {top}")
    a = axes[0, 1]
    a.scatter(Weff, y, s=5, c="k", alpha=0.5)
    a.set_xlabel(r"$W_{eff}$ at eutectic (J/mol)"); a.set_ylabel(r"Eutectic $X_{SiO_2}$")
    a.set_title(f"(b) combined Margules term (r = {r_w:+.2f})")
    a = axes[1, 0]
    a.scatter(pred * y.std() + y.mean(), y, s=5, c="k", alpha=0.5)
    lim = [y.min(), y.max()]; a.plot(lim, lim, "r--", lw=1)
    a.set_xlabel("Predicted by joint linear fit"); a.set_ylabel("Actual eutectic $X_{SiO_2}$")
    a.set_title(f"(c) all 8 params together (R$^2$ = {r2_full:.2f})")
    a = axes[1, 1]
    order = sorted(PARAMS, key=lambda p: -uniq[p])
    a.bar(order, [uniq[p] for p in order], color="tab:blue")
    a.set_ylabel("Unique $R^2$"); a.set_title("(d) unique contribution of each parameter")
    a.tick_params(axis="x", rotation=45)
    fig.savefig("mc_diagnostics.png"); plt.close(fig)

    # fixed version of the 2x4 grid (no overlapping labels) -----------------
    ccol = "delta_chi2_total" if "delta_chi2_total" in df else "norm_chi2_total"
    fig, axes = plt.subplots(2, 4, figsize=(17, 8.5), dpi=200, sharey=True, constrained_layout=True)
    for ax, p in zip(axes.flatten(), PARAMS):
        sc = ax.scatter(df[p], y, s=4, c=df[ccol], cmap="viridis_r", alpha=0.65)
        ax.set_xlabel(LABELS[p]); ax.tick_params(axis="x", labelrotation=30)
        ax.set_title(f"{p} (r = {np.corrcoef(df[p], y)[0, 1]:+.3f})", fontsize=10)
        ax.grid(True, linestyle=":", alpha=0.6)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"Eutectic $X_{SiO_2}$")
    fig.colorbar(sc, ax=axes.ravel().tolist(), orientation="horizontal", fraction=0.04, pad=0.04, label=ccol)
    fig.savefig("all_parameters_sensitivity_grid_fixed.png"); plt.close(fig)

    print("Wrote: mc_diagnostics.png, param_correlation_matrix.png, all_parameters_sensitivity_grid_fixed.png")


if __name__ == "__main__":
    main()
