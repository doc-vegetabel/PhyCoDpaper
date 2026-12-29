"""Generate Nature Communications Supplementary Figures S2, S3, and S4."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_style import (
    ROOT, DATA_FROZEN, OUT_P2, OUT_P3, FIG_SI, SEEDS, MODELS_6, MODELS_CAUSAL_FIRST,
    MODEL_LABELS, PALETTE, LINESTYLES, COMPARATOR_MAP, FROZEN_MAP,
    apply_nc_rcparams, style_box_axes, add_panel_label, make_bar_legend_handles, save_fig_pair,
)


# =========================================================================
# SUPP. FIG. S2: Per-Seed Aerodynamic OOD Variance Diagnosis (6 models)
# =========================================================================
def build_supp_fig2():
    apply_nc_rcparams()
    df_seed = pd.read_csv(OUT_P2 / "six_model_by_seed.csv")
    df_a = df_seed[df_seed["split"] == "engineering9_A"]
    df_m = df_seed[df_seed["split"] == "main31"]

    fig = plt.figure(figsize=(10.2, 4.3))
    gs = GridSpec(1, 2, figure=fig, wspace=0.25)

    # Panel a: In-distribution (main31) vs Aero OOD per-seed S_XY spread
    ax_a = fig.add_subplot(gs[0, 0])
    xm = np.arange(len(MODELS_CAUSAL_FIRST))
    seed_markers = {20240515: ("o", "Seed 1 (20240515)"), 20240516: ("s", "Seed 2 (20240516)"), 20240517: ("^", "Seed 3 (20240517)")}
    ax_a.axhline(1.0, color=PALETTE["EB"], ls="--", lw=1.0, zorder=1)
    for i, m in enumerate(MODELS_CAUSAL_FIRST):
        sub_m = df_m[df_m["model"] == m]
        sub_a = df_a[df_a["model"] == m]
        # Connect range for Aero OOD
        vals_a = sub_a["u_S_XY"].values
        ax_a.vlines(xm[i] + 0.14, vals_a.min(), vals_a.max(), color=PALETTE[m], lw=2.2, alpha=0.45, zorder=2)
        vals_m = sub_m["u_S_XY"].values
        ax_a.vlines(xm[i] - 0.14, vals_m.min(), vals_m.max(), color=PALETTE[m], lw=2.2, alpha=0.35, zorder=2)
        for s in SEEDS:
            mk, lbl = seed_markers[s]
            vm = float(sub_m[sub_m["seed"] == s]["u_S_XY"].iloc[0])
            va = float(sub_a[sub_a["seed"] == s]["u_S_XY"].iloc[0])
            ax_a.scatter(xm[i] - 0.14, vm, s=34, marker=mk, facecolors="white", edgecolors=PALETTE[m], lw=1.1, zorder=4)
            ax_a.scatter(xm[i] + 0.14, va, s=38, marker=mk, color=PALETTE[m], edgecolors="#111111", lw=0.6,
                         label=lbl if i == 0 else None, zorder=5)
    ax_a.axvline(4.5, color="#333333", ls=":", lw=1.0)
    ax_a.set_xticks(xm)
    ax_a.set_xticklabels([MODEL_LABELS[m] for m in MODELS_CAUSAL_FIRST])
    ax_a.set_ylim(0.05, 1.65)
    ax_a.set_ylabel(r"Seed-level mean displacement $S_{XY}$")
    ax_a.set_title("Per-seed spread: main31 (open) vs aero OOD (filled)")
    ax_a.text(0.04, 0.94, "Even worst PhyCoD OOD seed (0.924)\nbeats EB (1.0) & best RT seed (0.964)",
              transform=ax_a.transAxes, ha="left", va="top", fontsize=7.0, fontweight="bold", color=PALETTE["PhyCoD"],
              bbox=dict(boxstyle="round,pad=0.18", fc="#F2F7FF", ec=PALETTE["PhyCoD"], lw=0.6))
    style_box_axes(ax_a, grid_axis="y")
    ax_a.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CCCCCC", fontsize=7.0)
    add_panel_label(ax_a, "a", dx=-0.12, dy=1.06)

    # Panel b: Aero OOD directional X vs Y seed spread
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.axhline(1.0, color=PALETTE["EB"], ls="--", lw=1.0, zorder=1)
    for i, m in enumerate(MODELS_CAUSAL_FIRST):
        sub_a = df_a[df_a["model"] == m]
        vx = sub_a["u_S_X"].values
        vy = sub_a["u_S_Y"].values
        ax_b.vlines(xm[i] - 0.14, vx.min(), vx.max(), color=PALETTE[m], lw=2.2, alpha=0.50, zorder=2)
        ax_b.vlines(xm[i] + 0.14, vy.min(), vy.max(), color=PALETTE[m], lw=2.2, alpha=0.35, zorder=2)
        for s in SEEDS:
            mk, _ = seed_markers[s]
            ax_b.scatter(xm[i] - 0.14, float(sub_a[sub_a["seed"] == s]["u_S_X"].iloc[0]), s=38, marker=mk,
                         color=PALETTE[m], edgecolors="#111111", lw=0.6, zorder=5)
            ax_b.scatter(xm[i] + 0.14, float(sub_a[sub_a["seed"] == s]["u_S_Y"].iloc[0]), s=34, marker=mk,
                         facecolors="white", edgecolors=PALETTE[m], lw=1.1, zorder=4)
    ax_b.axvline(4.5, color="#333333", ls=":", lw=1.0)
    ax_b.set_xticks(xm)
    ax_b.set_xticklabels([MODEL_LABELS[m] for m in MODELS_CAUSAL_FIRST])
    ax_b.set_ylim(0.20, 2.25)
    ax_b.set_ylabel(r"Seed-level aero OOD $S_X$ (filled) & $S_Y$ (open)")
    ax_b.set_title("Directional source of aero OOD seed variance")
    style_box_axes(ax_b, grid_axis="y")
    add_panel_label(ax_b, "b", dx=-0.12, dy=1.06)

    save_fig_pair(fig, FIG_SI, "FigS2_aero_ood_seed_diagnosis")


# =========================================================================
# SUPP. FIG. S3: IEA 22-MW Zero-Shot Extreme Scale & 4-Blade Off-Diagonal Coupling
# =========================================================================
def build_supp_fig3():
    apply_nc_rcparams()
    df_p3 = pd.read_csv(OUT_P3 / "cross_blade_by_seed.csv")
    df_22 = df_p3[df_p3["blade_id"] == "iea22mw"]

    # Compute exact baseline amplitude ratio RMS(EB)/RMS(Ref) across all 4 blades (tip flapwise X)
    blade_sets = [
        ("NREL 5-MW\n(61.5 m, n=31)", sorted((DATA_FROZEN / "01_main31/phycod/seed_20240517").glob("*_prediction.npz")), "#1F6CA8"),
        ("IEA 10-MW\n(96.8 m, n=20)", sorted((OUT_P3 / "iea10mw/cases").glob("*.npz")), "#008A3B"),
        ("IEA 15-MW\n(117 m, n=20)", sorted((OUT_P3 / "iea15mw/cases").glob("*.npz")), "#D96B27"),
        ("IEA 22-MW\n(138 m, n=20)", sorted((OUT_P3 / "iea22mw/cases").glob("*.npz")), "#9E1A1A"),
    ]
    bias_stats = []
    for blbl, paths, col in blade_sets:
        ratios = []
        for p in paths:
            d = np.load(p)
            ur = d["u_teacher"][:, -6]
            ub = d["u_base_static" if "u_base_static" in d else "u_base"][:, -6]
            ratios.append(float(np.sqrt(np.mean(ub ** 2)) / max(np.sqrt(np.mean(ur ** 2)), 1e-12)))
        bias_stats.append((blbl, np.array(ratios), col))

    fig = plt.figure(figsize=(10.6, 4.5))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.25, 0.95], wspace=0.28)

    # Panel a: IEA 22-MW Zero-Shot u / v / a + rootX
    ax_a = fig.add_subplot(gs[0, 0])
    metrics = [("u_S_XY", "Displacement\n" + r"$\mathbf{u}$ ($S_{XY}$)"),
               ("u_S_Y", "Edgewise\n" + r"$u$ ($S_Y$)"),
               ("v_S_XY", "Velocity\n" + r"$\mathbf{v}$ ($S_{XY}$)"),
               ("a_S_XY", "Acceleration\n" + r"$\mathbf{a}$ ($S_{XY}$)")]
    xg = np.arange(len(metrics))
    w = 0.125
    offs = (np.arange(len(MODELS_6)) - (len(MODELS_6) - 1) / 2.0) * w
    for i, m in enumerate(MODELS_6):
        sub = df_22[df_22["model"] == m]
        means = [sub[c].mean() for c, _ in metrics]
        stds = [sub[c].std(ddof=1) for c, _ in metrics]
        hatch = "//" if m == "1D-FNO" else None
        ax_a.bar(xg + offs[i], means, width=w * 0.90, color=PALETTE[m], edgecolor="#111111",
                 lw=0.55, alpha=0.90, hatch=hatch, label=MODEL_LABELS[m], zorder=3)
        ax_a.errorbar(xg + offs[i], means, yerr=stds, fmt="none", ecolor="#111111", lw=0.85, capsize=2.0, capthick=0.75, zorder=5)
        for j, (c, _) in enumerate(metrics):
            vals = sub[c].values
            jit = np.linspace(-w * 0.14, w * 0.14, len(vals))
            ax_a.scatter(xg[j] + offs[i] + jit, vals, s=4.8, fc="white", ec="#222222", lw=0.45, alpha=0.92, zorder=4)
    ax_a.axhline(1.0, color=PALETTE["EB"], ls="--", lw=1.1, zorder=2)
    ax_a.set_yscale("log")
    ax_a.set_ylim(0.5, 4200)
    ax_a.set_xticks(xg)
    ax_a.set_xticklabels([lbl for _, lbl in metrics])
    ax_a.set_ylabel("Zero-shot MSE ratio (log)")
    ax_a.set_title("IEA 22-MW (137.8 m, -7.0 m prebend) zero-shot constraint")
    ax_a.annotate(
        "PhyCoD constraint:\na = 1.17 vs 569–1,544\n(rootX = 0.21 mm)",
        xy=(3 + offs[0], 1.35), xytext=(1.55, 55.0),
        fontsize=6.9, fontweight="bold", color=PALETTE["PhyCoD"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["PhyCoD"], lw=0.9, connectionstyle="arc3,rad=0.14"),
        bbox=dict(boxstyle="round,pad=0.20", fc="#F2F7FF", ec=PALETTE["PhyCoD"], lw=0.65),
    )
    style_box_axes(ax_a, grid_axis="y")
    ax_a.legend(handles=make_bar_legend_handles(), loc="upper left", ncol=3, frameon=True, facecolor="white",
                framealpha=0.94, edgecolor="#CCCCCC", handlelength=1.45, fontsize=8.2)
    add_panel_label(ax_a, "a", dx=-0.12, dy=1.06)

    # Panel b: Cross-blade baseline discrepancy sign flip RMS(EB)/RMS(Ref)
    ax_b = fig.add_subplot(gs[0, 1])
    xb = np.arange(len(bias_stats))
    ax_b.axhspan(1.0, 1.58, color="#EEF7F1", alpha=0.65, zorder=0)
    ax_b.axhspan(0.72, 1.0, color="#FFF3EE", alpha=0.65, zorder=0)
    ax_b.axhline(1.0, color="#222222", ls="--", lw=1.1, zorder=1)
    rng = np.random.default_rng(7)
    for j, (blbl, vals, col) in enumerate(bias_stats):
        mu, sd = float(vals.mean()), float(vals.std(ddof=1))
        ax_b.bar(xb[j], mu, width=0.50, color=col, alpha=0.80, edgecolor="#111111", lw=0.65, zorder=3)
        ax_b.errorbar(xb[j], mu, yerr=sd, fmt="none", ecolor="#111111", lw=0.9, capsize=2.5, zorder=4)
        jit = rng.uniform(-0.13, 0.13, len(vals))
        ax_b.scatter(xb[j] + jit, vals, s=10, fc="white", ec="#222222", lw=0.55, alpha=0.85, zorder=5)
        y_top = max(mu + sd, float(vals.max())) + 0.018
        ax_b.text(xb[j], y_top, f"{mu:.3f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=col)
    ax_b.text(0.97, 0.96, "EB softer than BeamDyn (>1)\n→ 5-MW stiffening transfers zero-shot",
              transform=ax_b.transAxes, ha="right", va="top", fontsize=6.9, color="#006837", fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#B8DFC6", alpha=0.88, lw=0.5))
    df_geo_s3 = pd.read_csv(ROOT / "metrics" / "mechanism_attribution" / "static_prefix_geometry" / "geometry_swap_ablation.csv")
    ax15_zs = float(df_geo_s3[(df_geo_s3["blade"] == "iea15mw") & (df_geo_s3["geo_mode"] == "target_geo")]["alpha_x_mean"].mean())
    df_ci_s3 = pd.read_csv(ROOT / "metrics" / "sectional_coupling_intervention" / "five_gamma_damped" / "causal_intervention_master_summary.csv")
    ax15_adapt = float(df_ci_s3[df_ci_s3["variant"] == "gp1p00"]["alpha_x_mean"].iloc[0])
    s_zs = f"{ax15_zs:+.3f}".replace("-", "\u2212")
    s_ad = f"{ax15_adapt:+.3f}".replace("-", "\u2212")
    ax_b.text(0.97, 0.04, "EB stiffer than BeamDyn (<1)\n" + rf"$\rightarrow$ sign flip ($\alpha_x$: {s_zs} $\rightarrow$ {s_ad})",
              transform=ax_b.transAxes, ha="right", va="bottom", fontsize=6.8, color="#A52A2A", fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#E8BEB8", alpha=0.90, lw=0.5))
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([x[0] for x in bias_stats], fontsize=7.1)
    ax_b.set_ylim(0.72, 1.58)
    ax_b.set_ylabel("Tip X amplitude ratio RMS(EB) / RMS(Ref)")
    ax_b.set_title("Cross-blade baseline discrepancy sign flip")
    style_box_axes(ax_b, grid_axis="y")
    add_panel_label(ax_b, "b", dx=-0.13, dy=1.06)

    save_fig_pair(fig, FIG_SI, "FigS3_cross_blade_22mw_and_coupling")


# =========================================================================
# SUPP. FIG. S4: 6-Model 240-Epoch Training & Validation Convergence
# =========================================================================
def build_supp_fig4():
    apply_nc_rcparams()
    df_frz = pd.read_csv(DATA_FROZEN / "03_convergence/history.csv")

    train_curves, valid_curves = {}, {}
    ep_tr = np.arange(1, 241)
    ep_va = np.array([1] + list(range(5, 241, 5)))

    for m in ["PhyCoD", "RT", "RL"]:
        fk = FROZEN_MAP[m]
        tr_s, va_s = [], []
        for s in SEEDS:
            sub = df_frz[(df_frz["model"] == fk) & (df_frz["seed"] == s)].sort_values("epoch")
            tr_s.append(sub["training_response_score"].values[:240])
            sub_v = sub[sub["validation_response_score"].notna()].sort_values("epoch")
            va_s.append(sub_v["validation_response_score"].values[:len(ep_va)])
        train_curves[m] = np.stack(tr_s, axis=0)
        valid_curves[m] = np.stack(va_s, axis=0)

    for m in ["1D-FNO", "PhyCNN", "DeepONet"]:
        pk = COMPARATOR_MAP[m]
        tr_s, va_s = [], []
        for s in SEEDS:
            sub = pd.read_csv(OUT_P2 / "runs" / pk / f"seed_{s}" / "training_history.csv").sort_values("epoch")
            tr_s.append(sub["post_train_response_score"].values[:240])
            sub_v = sub[sub["valid_response_score"].notna()].sort_values("epoch")
            va_s.append(sub_v["valid_response_score"].values[:len(ep_va)])
        train_curves[m] = np.stack(tr_s, axis=0)
        valid_curves[m] = np.stack(va_s, axis=0)

    fig = plt.figure(figsize=(10.2, 4.2))
    gs = GridSpec(1, 2, figure=fig, wspace=0.24)

    for j, (curves, eps, title_s, ylim_s) in enumerate([
        (train_curves, ep_tr, "Training convergence (140 cases, 3 seeds)", (0.10, 1.05)),
        (valid_curves, ep_va, "Validation convergence (31 cases, 3 seeds)", (0.12, 1.05)),
    ]):
        ax = fig.add_subplot(gs[0, j])
        for m in ["RL", "DeepONet", "RT", "PhyCNN", "1D-FNO", "PhyCoD"]:
            mu = curves[m].mean(axis=0)
            sd = curves[m].std(axis=0, ddof=1)
            lw = 1.85 if m == "PhyCoD" else 1.25
            z = 5 if m == "PhyCoD" else 3
            ax.fill_between(eps, mu - sd, mu + sd, color=PALETTE[m], alpha=0.14, zorder=z - 1)
            ax.plot(eps, mu, color=PALETTE[m], ls="-" if m == "PhyCoD" else LINESTYLES[m],
                    lw=lw, label=MODEL_LABELS[m], zorder=z)
        ax.set_xlim(1, 240)
        ax.set_ylim(*ylim_s)
        ax.set_xlabel("Training epoch")
        ax.set_ylabel("Common response score")
        ax.set_title(title_s)
        style_box_axes(ax, grid_axis="both")
        if j == 0:
            ax.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", framealpha=0.94,
                      edgecolor="#CCCCCC", fontsize=7.1)
            add_panel_label(ax, "a", dx=-0.12, dy=1.06)
        else:
            add_panel_label(ax, "b", dx=-0.12, dy=1.06)

    save_fig_pair(fig, FIG_SI, "FigS4_training_convergence_6models")


if __name__ == "__main__":
    build_supp_fig2()
    build_supp_fig3()
    build_supp_fig4()
