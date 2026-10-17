#!/usr/bin/env python3
import sys, os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def main():
    csv_file = sys.argv[1] if len(sys.argv) > 1 else "monte_carlo_results.csv"
    if not os.path.exists(csv_file):
        print(f"Error: Could not find '{csv_file}'. Run the C++ code first.")
        sys.exit(1)

    df = pd.read_csv(csv_file)
    has_focus = "focus_param" in df.columns
    print(f"Loaded {len(df)} surviving Monte Carlo samples from {csv_file}.\n")

    params = [
        ("K0", r"$K_0$ (Pa)"), ("K0p", r"$K_0'$"), 
        ("alpha0", r"$\alpha_0$ ($\mathrm{K^{-1}}$)"), 
        ("C0", r"$C_0$"), ("d0", r"$\delta_0$ (Anderson)"),
        ("W0", r"$W_0$ (J/mol)"), ("v0", r"$v_0$ ($\mathrm{m^3/mol}$)"), 
        ("s0", r"$s_0$ (J/mol/K)")
    ]

    print("=" * 74)
    print(f"{'Parameter':<12} | {'Samples':<8} | {'Pearson r':<12} | {'Spearman rho':<12} | {'Impact'}")
    print("=" * 74)
    ranking = []
    for col, label in params:
        sub = df[df["focus_param"] == col] if has_focus else df
        r = sub[col].corr(sub['xSiO2_eut'])
        rho = sub[col].corr(sub['xSiO2_eut'], method='spearman')
        span = sub['xSiO2_eut'].quantile(0.95) - sub['xSiO2_eut'].quantile(0.05)
        ranking.append((col, label, abs(r), r, rho, len(sub), span))

    ranking.sort(key=lambda x: x[6], reverse=True)
    for col, label, abs_r, r, rho, n_pts, span in ranking:
        impact = "HIGH" if abs_r > 0.4 else ("MODERATE" if abs_r > 0.15 else "LOW")
        print(f"{col:<12} | {n_pts:<8d} | {r:+10.4f}   | {rho:+10.4f}   | {impact}")
    print("=" * 74)
    print(f"Largest eutectic range driver: {ranking[0][0]} (|r| = {ranking[0][2]:.4f})\n")

    # 1. Yoshi-Style 2-Panel Plot for Top Driver
    top_col, top_label, _, _, _, _, _ = ranking[0]
    sub_top = df[df["focus_param"] == top_col] if has_focus else df
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), dpi=300)

    ax1.scatter(sub_top[top_col], sub_top['xSiO2_eut'], s=4, color='black', alpha=0.55, rasterized=True)
    ax1.set_xlabel(top_label, fontsize=12)
    ax1.set_ylabel(r"Eutectic $X_{\mathrm{SiO_2}}$ for $\mathrm{MgO-SiO_2}$", fontsize=12)
    ax1.set_title(f"(e) Sensitivity to {top_col}", fontsize=12, loc='right')
    ax1.grid(True, linestyle='--', alpha=0.5)

    chi2_col = 'norm_chi2_total' if 'norm_chi2_total' in df.columns else 'norm_chi2_mixing'
    ax2.scatter(df[chi2_col], df['xSiO2_eut'], s=4, color='black', alpha=0.5, rasterized=True)
    ax2.set_xlabel(r"Normalized $\chi^2$ (Total Cost / Baseline)", fontsize=12)
    ax2.set_ylabel(r"Eutectic $X_{\mathrm{SiO_2}}$ for $\mathrm{MgO-SiO_2}$", fontsize=12)
    ax2.set_title("(f) Cost Distribution", fontsize=12, loc='right')
    ax2.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.savefig("yoshi_replication_plot.png", bbox_inches='tight')
    plt.close()

    # 2. Comprehensive 2x4 Grid (Colored by Normalized Chi^2)
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.5), dpi=300)
    axes = axes.flatten()
    vmin, vmax = df['norm_chi2_total'].min(), df['norm_chi2_total'].max()

    for i, (col, label) in enumerate(params):
        sub = df[df["focus_param"] == col] if has_focus else df
        sc = axes[i].scatter(sub[col], sub['xSiO2_eut'], s=4, c=sub['norm_chi2_total'],
                             cmap='viridis_r', vmin=vmin, vmax=vmax, alpha=0.6, rasterized=True)
        axes[i].set_xlabel(label, fontsize=11)
        if i % 4 == 0:
            axes[i].set_ylabel(r"Eutectic $X_{\mathrm{SiO_2}}$", fontsize=11)
        r_val = sub[col].corr(sub['xSiO2_eut'])
        axes[i].set_title(f"{col} (r = {r_val:+.3f})", fontsize=11)
        axes[i].grid(True, linestyle=':', alpha=0.6)

    plt.subplots_adjust(hspace=0.38, wspace=0.24)
    cbar = fig.colorbar(sc, ax=axes.tolist(), orientation='horizontal', fraction=0.04, pad=0.12)
    cbar.set_label(r"Normalized $\chi^2$", fontsize=11)
    plt.savefig("all_parameters_sensitivity_grid.png", bbox_inches='tight')
    plt.close()

    # 3. Clean Black-Scatter 2x4 Grid (Matching Sample Plot Aesthetic)
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.5), dpi=300)
    axes = axes.flatten()
    for i, (col, label) in enumerate(params):
        sub = df[df["focus_param"] == col] if has_focus else df
        axes[i].scatter(sub[col], sub['xSiO2_eut'], s=4, color='black', alpha=0.55, rasterized=True)
        axes[i].set_xlabel(label, fontsize=11)
        if i % 4 == 0:
            axes[i].set_ylabel(r"Eutectic $X_{\mathrm{SiO_2}}$ for $\mathrm{MgO-SiO_2}$", fontsize=11)
        r_val = sub[col].corr(sub['xSiO2_eut'])
        axes[i].set_title(f"{col} (r = {r_val:+.3f})", fontsize=11)
        axes[i].tick_params(direction='in', top=True, right=True)

    plt.subplots_adjust(hspace=0.38, wspace=0.24)
    plt.savefig("all_parameters_yoshi_style_grid.png", bbox_inches='tight')
    plt.close()

if __name__ == "__main__":
    main()
# open all_parameters_yoshi_style_grid.png all_parameters_sensitivity_grid.png
