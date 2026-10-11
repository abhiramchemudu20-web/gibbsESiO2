#!/usr/bin/env python3
"""
Partial-regression (added-variable) analysis for monte_carlo_results.csv.

Why: in one-at-a-time scatter plots, parameters that the cost gates have coupled
(W0/v0, K0/K0', K0/alpha0) mask each other, so only alpha0 shows a trend even
though the joint linear fit explains ~100% of the eutectic variation.

For each parameter p_j this script removes the linear effect of the OTHER seven
from both p_j and xSiO2_eut, then plots the residuals against each other.
The slope of that line is p_j's own effect with everything else held fixed.

Usage:
    python3 analyze_partial_regression.py monte_carlo_results.csv [--radius 0.20]

--radius must match SEARCH_RADIUS in monte_carlo_eutectic.cpp for the run that
produced the CSV (it is only used to convert slopes into "effect across the box").
"""
import argparse, os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P_EUT = 50e9
BASELINE = {"K0": 1.639e+11, "K0p": 3.4439, "alpha0": 2.20248e-05,
            "C0": 79.785, "d0": 5.95672,
            "W0": -156314, "v0": 1.48176e-06, "s0": 3.9348}
LABELS = {"K0": r"$K_0$", "K0p": r"$K_0'$", "alpha0": r"$\alpha_0$",
          "C0": r"$C_0$", "d0": r"$\delta_0$", "W0": r"$W_0$",
          "v0": r"$v_0$", "s0": r"$s_0$"}
PARAMS = list(BASELINE)


def residualize(v, Z):
    """Residual of v after least-squares regression on [1, Z]."""
    A = np.column_stack([np.ones(len(v)), Z])
    coef, *_ = np.linalg.lstsq(A, v, rcond=None)
    return v - A @ coef


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default="monte_carlo_results.csv")
    ap.add_argument("--radius", type=float, default=0.20,
                    help="SEARCH_RADIUS used by the C++ run (default 0.20)")
    ap.add_argument("--center", choices=["baseline", "survivors"], default="baseline",
                    help="box center used for the effect-across-box column")
    args = ap.parse_args()

    if not os.path.exists(args.csv):
        sys.exit(f"Could not find '{args.csv}'.")
    df = pd.read_csv(args.csv)
    n, k = len(df), len(PARAMS)
    if n <= k + 2:
        sys.exit(f"Only {n} survivors; need more than {k + 2} for a {k}-parameter fit.")

    y = df["xSiO2_eut"].to_numpy()
    X = df[PARAMS].to_numpy()
    # Columns span ~1e11 down to ~1e-6, so regress on standardized columns;
    # otherwise lstsq drops the small-scale ones as numerically rank-deficient.
    sd = X.std(0)
    Z = (X - X.mean(0)) / sd
    print(f"Loaded {n} survivors. xSiO2_eut spread = {y.max() - y.min():.5f}, std = {y.std():.5f}\n")

    # full model, raw units, for effect-across-box
    A = np.column_stack([np.ones(n), Z])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    r2_full = 1 - np.sum((y - A @ coef) ** 2) / np.sum((y - y.mean()) ** 2)
    raw_slope = coef[1:] / sd   # dX per raw unit of each parameter

    rows, resid_pairs = [], {}
    dof = n - k - 1
    for j, p in enumerate(PARAMS):
        others = np.delete(Z, j, axis=1)
        rx = residualize(Z[:, j], others)
        ry = residualize(y, others)
        resid_pairs[p] = (rx, ry)

        # partial correlation and its t statistic (dof = n - k - 1)
        denom = np.sqrt(np.sum(rx ** 2) * np.sum(ry ** 2))
        r_part = float(np.sum(rx * ry) / denom) if denom > 0 else 0.0
        t = r_part * np.sqrt(dof / max(1e-12, 1 - r_part ** 2))

        # VIF = 1 / (1 - R^2 of p_j regressed on the others)
        r2_j = 1 - np.sum(rx ** 2) / np.sum(Z[:, j] ** 2)
        vif = 1.0 / max(1e-12, 1 - r2_j)

        r_alone = np.corrcoef(X[:, j], y)[0, 1]

        # effect on xSiO2 of moving p_j across the whole sampled box, others fixed
        center = BASELINE[p] if args.center == "baseline" else df[p].mean()
        width = 2 * abs(center) * args.radius
        eff_box = raw_slope[j] * width
        # effect per 1 sigma of the survivor spread, others fixed
        eff_sigma = raw_slope[j] * X[:, j].std()

        rows.append(dict(param=p, r_alone=r_alone, r_partial=r_part, t=t, VIF=vif,
                         eff_sigma=eff_sigma, eff_box=eff_box))

    tab = pd.DataFrame(rows).sort_values("eff_box", key=np.abs, ascending=False)

    print(f"Joint linear fit R^2 = {r2_full:.4f}   (dof = {dof})")
    print("=" * 96)
    print(f"{'param':<8}{'r alone':>9}{'r partial':>11}{'t-stat':>9}{'VIF':>8}"
          f"{'dX per 1sd':>13}{'dX across box':>16}")
    print("=" * 96)
    for _, r in tab.iterrows():
        flag = "  <- coupled" if r.VIF > 5 else ""
        print(f"{r.param:<8}{r.r_alone:>+9.3f}{r.r_partial:>+11.3f}{r.t:>9.1f}{r.VIF:>8.1f}"
              f"{r.eff_sigma:>+13.2e}{r.eff_box:>+16.2e}{flag}")
    print("=" * 96)
    print("r alone    : what the one-at-a-time scatter plot shows")
    print("r partial  : correlation with the other 7 parameters held fixed (the real effect)")
    print("VIF        : > 5 means this parameter is largely explained by the others (gate coupling)")
    print("dX per 1sd : change in xSiO2 for a 1-sigma move of the survivor spread, others fixed")
    print(f"dX across box: change in xSiO2 for a full sweep of the +/-{args.radius*100:.0f}% box, others fixed")
    print("               (extrapolates the linear fit over the whole box, including regions the gates exclude)\n")

    # the W0/v0 pair acts as one parameter: W0 + v0*P at the eutectic pressure
    wp = df["W0"] + df["v0"] * P_EUT
    print(f"W0 + v0*P_eut alone: r = {np.corrcoef(wp, y)[0, 1]:+.3f} "
          f"(W0 alone {np.corrcoef(df['W0'], y)[0, 1]:+.3f}, v0 alone {np.corrcoef(df['v0'], y)[0, 1]:+.3f})\n")

    # added-variable plots
    fig, axes = plt.subplots(2, 4, figsize=(17, 8.5), dpi=200, sharey=True, constrained_layout=True)
    c = df["delta_chi2_total"] if "delta_chi2_total" in df else None
    for ax, p in zip(axes.flatten(), PARAMS):
        rx, ry = resid_pairs[p]
        row = tab[tab.param == p].iloc[0]
        sc = ax.scatter(rx, ry, s=5, c=c if c is not None else "k", cmap="viridis_r", alpha=0.7)
        m = np.polyfit(rx, ry, 1)
        xs = np.array([rx.min(), rx.max()])
        ax.plot(xs, np.polyval(m, xs), "r-", lw=1)
        ax.set_xlabel(f"{LABELS[p]} | others (in sd units)")
        ax.set_title(f"{p}: r_part = {row.r_partial:+.3f} (alone {row.r_alone:+.3f})", fontsize=10)
        ax.grid(True, linestyle=":", alpha=0.6)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$X_{SiO_2}$ residual | others")
    if c is not None:
        fig.colorbar(sc, ax=axes.ravel().tolist(), orientation="horizontal",
                     fraction=0.04, pad=0.04, label="delta_chi2_total")
    fig.suptitle("Partial-regression (added-variable) plots", fontsize=12)
    fig.savefig("partial_regression_grid.png")
    plt.close(fig)

    # bar chart: alone vs partial
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=200)
    order = list(tab.param)
    xx = np.arange(len(order)); w = 0.38
    ax.bar(xx - w / 2, [tab[tab.param == p].r_alone.iloc[0] for p in order], w, label="r alone")
    ax.bar(xx + w / 2, [tab[tab.param == p].r_partial.iloc[0] for p in order], w, label="r partial")
    ax.set_xticks(xx); ax.set_xticklabels(order)
    ax.axhline(0, color="k", lw=0.8); ax.set_ylabel("correlation with eutectic $X_{SiO_2}$")
    ax.set_title("What one-at-a-time plots show vs. each parameter's own effect")
    ax.legend(); ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    fig.tight_layout(); fig.savefig("alone_vs_partial.png"); plt.close(fig)

    print("Wrote: partial_regression_grid.png, alone_vs_partial.png")


if __name__ == "__main__":
    main()
