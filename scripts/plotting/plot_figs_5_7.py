"""Generate Nature Communications Main Figures 5 (Cross-Blade), 7 (Combined Physics), and 8 (Compliance & Efficiency Pareto)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_style import (
    ROOT, DATA_FROZEN, OUT_P1, OUT_P2, OUT_P3, FIG_MAIN, SEEDS, REP_SEED, MODELS_6,
    MODEL_LABELS, PALETTE, LINESTYLES, MARKERS,
    apply_nc_rcparams, style_box_axes, add_panel_label, make_bar_legend_handles,
    load_nrel_prediction, second_deriv, save_fig_pair,
)


# =========================================================================
# MAIN FIG. 4 (file Fig04): Symmetric 3x2 Cross-Blade Generalization (10-, 15-, 22-MW)
# =========================================================================
def build_fig5():
    apply_nc_rcparams()
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    df_p3_seed = pd.read_csv(OUT_P3 / "cross_blade_by_seed.csv")
    df_10_zs = df_p3_seed[df_p3_seed["blade_id"] == "iea10mw"]
    df_15_zs = df_p3_seed[df_p3_seed["blade_id"] == "iea15mw"]
    df_22_zs = df_p3_seed[df_p3_seed["blade_id"] == "iea22mw"]
    df_15_fs = pd.read_csv(OUT_P3 / "iea15mw" / "fewshot_adaptation" / "fewshot_by_seed.csv")
    df_15_20 = df_15_fs[df_15_fs["budget_epochs"] == 20]
    df_22_fs = pd.read_csv(
        ROOT / "metrics" / "cross_blade_iea10_15_22mw" / "iea22mw_fewshot" / "iea22mw_fewshot_by_seed.csv"
    )
    df_15_sc = pd.read_csv(
        ROOT / "metrics" / "mechanism_attribution" / "iea15mw_from_scratch" / "pretrained_vs_scratch_comparison.csv"
    )
    phy_15_sc_u = float(df_15_sc[df_15_sc["model"] == "PhyCoD"]["scratch_u_mean"].iloc[0])
    phy_22_sc_u = float(df_22_fs[df_22_fs["model"] == "PhyCoD_scratch"]["test20__u_S_XY"].mean())

    # Clean, balanced 3x2 symmetric layout with ONE centered shared legend per row
    fig = plt.figure(figsize=(10.8, 10.2))
    gs = GridSpec(3, 2, figure=fig, height_ratios=[1.02, 1.05, 1.00], hspace=0.56, wspace=0.25)

    # =====================================================================
    # ROW 1 (Shared 6-model color legend centered above a & b)
    #   a: IEA 10-MW zero-shot (u, v, a)   |   b: IEA 15 & 22-MW adapted accel (a)
    # =====================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    metrics_10 = [("u_S_XY", "Displacement\n" + r"$\mathbf{u}$ ($S_{XY}$)"),
                  ("v_S_XY", "Velocity\n" + r"$\mathbf{v}$ ($S_{XY}$)"),
                  ("a_S_XY", "Acceleration\n" + r"$\mathbf{a}$ ($S_{XY}$)")]
    xg = np.arange(len(metrics_10))
    w = 0.125
    offs = (np.arange(len(MODELS_6)) - (len(MODELS_6) - 1) / 2.0) * w
    for i, m in enumerate(MODELS_6):
        sub = df_10_zs[df_10_zs["model"] == m]
        means = [sub[c].mean() for c, _ in metrics_10]
        stds = [sub[c].std(ddof=1) for c, _ in metrics_10]
        hatch = "//" if m == "1D-FNO" else None
        ax_a.bar(xg + offs[i], means, width=w * 0.90, color=PALETTE[m], edgecolor="#1F1F1F",
                 lw=0.55, alpha=0.90, hatch=hatch, label=MODEL_LABELS[m], zorder=3)
        ax_a.errorbar(xg + offs[i], means, yerr=stds, fmt="none", ecolor="#111111",
                      elinewidth=0.85, capsize=2.0, capthick=0.75, zorder=5)
        for j, (c, _) in enumerate(metrics_10):
            vals = sub[c].values
            jit = np.linspace(-w * 0.14, w * 0.14, len(vals))
            ax_a.scatter(xg[j] + offs[i] + jit, vals, s=5.0, fc="white",
                         ec="#222222", lw=0.45, alpha=0.92, zorder=4)

    ax_a.axhline(1.0, color=PALETTE["EB"], ls="--", lw=1.1, zorder=2)
    ax_a.text(
        0.50, 1.25, "EB = 1.0", color=PALETTE["EB"], fontsize=8.5, fontweight="bold",
        ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88), zorder=6,
    )
    ax_a.set_yscale("log")
    ax_a.set_ylim(0.42, 2200)
    ax_a.set_xticks(xg)
    ax_a.set_xticklabels([lbl for _, lbl in metrics_10])
    ax_a.set_ylabel("Zero-shot MSE ratio (log)")
    ax_a.set_title("IEA 10-MW (96.8 m) zero-shot transfer (n = 20)", pad=28)
    ax_a.annotate(
        "Only model < 1.0 in u, v, a\n(0.82 / 0.84 / 0.92)",
        xy=(2 + offs[0], 1.08), xytext=(0.72, 48.0),
        ha="center", va="center", fontsize=8.3, fontweight="bold", color=PALETTE["PhyCoD"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["PhyCoD"], lw=0.92, connectionstyle="arc3,rad=0.14"),
        bbox=dict(boxstyle="round,pad=0.20", fc="#F2F7FF", ec=PALETTE["PhyCoD"], lw=0.65),
        zorder=6,
    )
    style_box_axes(ax_a, grid_axis="y")
    add_panel_label(ax_a, "a", dx=-0.14, dy=1.18)

    # Panel b: Adapted acceleration across IEA 15-MW & IEA 22-MW (same 6-model palette!)
    ax_b = fig.add_subplot(gs[0, 1])
    xb2 = np.arange(2)
    w2 = 0.125
    offs2 = (np.arange(len(MODELS_6)) - (len(MODELS_6) - 1) / 2.0) * w2
    for i, m in enumerate(MODELS_6):
        v15 = df_15_20[df_15_20["model"] == m]["test20__a_S_XY"].values
        v22 = df_22_fs[df_22_fs["model"] == m]["test20__a_S_XY"].values
        means = [v15.mean(), v22.mean()]
        stds = [v15.std(ddof=1), v22.std(ddof=1)]
        hatch = "//" if m == "1D-FNO" else None
        ax_b.bar(xb2 + offs2[i], means, width=w2 * 0.90, color=PALETTE[m], edgecolor="#1F1F1F",
                 lw=0.55, alpha=0.90, hatch=hatch, zorder=3)
        ax_b.errorbar(xb2 + offs2[i], means, yerr=stds, fmt="none", ecolor="#111111",
                      elinewidth=0.85, capsize=2.0, capthick=0.75, zorder=5)
        for j, vals in enumerate([v15, v22]):
            jit = np.linspace(-w2 * 0.14, w2 * 0.14, len(vals))
            ax_b.scatter(xb2[j] + offs2[i] + jit, vals, s=5.0, fc="white",
                         ec="#222222", lw=0.45, alpha=0.92, zorder=4)

    ax_b.axhline(1.0, color=PALETTE["EB"], ls="--", lw=1.1, zorder=2)
    ax_b.text(
        1.45, 1.25, "EB = 1.0", color=PALETTE["EB"], fontsize=8.5, fontweight="bold",
        ha="right", va="bottom",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88), zorder=6,
    )
    ax_b.set_yscale("log")
    ax_b.set_ylim(0.30, 5000)
    ax_b.set_xticks(xb2)
    ax_b.set_xticklabels(["IEA 15-MW (117 m)\n24-case adapted", "IEA 22-MW (138 m)\n24-case adapted"])
    ax_b.set_ylabel(r"Adapted acceleration $S_{XY}$ (log)")
    ax_b.set_title("Composite-blade adapted acceleration (n = 20 each)", pad=28)
    p_ci_m = ROOT / "metrics" / "sectional_coupling_intervention" / "five_gamma_damped" / "causal_intervention_master_summary.csv"
    df_ci_tmp = pd.read_csv(p_ci_m)
    phy_15_a_fd = float(df_15_20[df_15_20["model"] == "PhyCoD"]["test20__a_S_XY"].mean())
    phy_22_a_fd = float(df_22_fs[df_22_fs["model"] == "PhyCoD"]["test20__a_S_XY"].mean())
    phy_15_a_nat = float(df_ci_tmp[df_ci_tmp["variant"] == "gp1p00"]["a_nat_S_XY_mean"].iloc[0])
    phy_22_a_nat = float(df_22_fs[df_22_fs["model"] == "PhyCoD"]["test20__a_nat_S_XY"].mean())
    ax_b.annotate(
        f"PhyCoD: {phy_15_a_fd:.2f} & {phy_22_a_fd:.2f}\n(native: {phy_15_a_nat:.2f} & {phy_22_a_nat:.2f})",
        xy=(0 + offs2[0], 0.78), xytext=(0.04, 1750.0),
        ha="center", va="center", fontsize=8.3, fontweight="bold", color=PALETTE["PhyCoD"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["PhyCoD"], lw=0.92, connectionstyle="arc3,rad=0.25"),
        bbox=dict(boxstyle="round,pad=0.20", fc="#F2F7FF", ec=PALETTE["PhyCoD"], lw=0.65),
        zorder=6,
    )
    style_box_axes(ax_b, grid_axis="y")
    add_panel_label(ax_b, "b", dx=-0.14, dy=1.18)

    # Row 1 single shared 6-model legend centered seamlessly across a & b
    ax_a.legend(
        handles=make_bar_legend_handles(), loc="lower center", bbox_to_anchor=(1.125, 1.02), ncol=6,
        frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CCCCCC",
        handlelength=1.45, columnspacing=0.95, borderpad=0.25, fontsize=8.6,
    )

    # =====================================================================
    # ROW 2 (Shared 3-item regime legend centered above c & d)
    #   c: IEA 15-MW disp ZS vs FS   |   d: IEA 22-MW disp ZS vs FS
    # =====================================================================
    REG_COL_ZS = "#B8C5D6"
    REG_COL_20 = "#0066CC"
    xm = np.arange(len(MODELS_6))
    bw = 0.34

    phy_15_zs_m = float(df_15_zs[df_15_zs["model"] == "PhyCoD"]["u_S_XY"].mean())
    phy_15_fs_m = float(df_15_20[df_15_20["model"] == "PhyCoD"]["test20__u_S_XY"].mean())
    phy_22_zs_m = float(df_22_zs[df_22_zs["model"] == "PhyCoD"]["u_S_XY"].mean())
    phy_22_fs_m = float(df_22_fs[df_22_fs["model"] == "PhyCoD"]["test20__u_S_XY"].mean())
    for col_idx, (df_zs_b, df_fs_b, sc_val, title_s, ann_txt, ylim_top, plet) in enumerate([
        (
            df_15_zs, df_15_20, phy_15_sc_u,
            "IEA 15-MW (117 m): zero-shot vs 24-case",
            f"{phy_15_zs_m / phy_15_fs_m:.1f}× drop: {phy_15_zs_m:.2f} → {phy_15_fs_m:.3f}\n" + rf"($\diamond$ from-scratch: {phy_15_sc_u:.3f})",
            4.25, "c",
        ),
        (
            df_22_zs, df_22_fs[df_22_fs["model"].isin(MODELS_6)], phy_22_sc_u,
            "IEA 22-MW (138 m): zero-shot vs 24-case",
            f"{phy_22_zs_m / phy_22_fs_m:.1f}× drop: {phy_22_zs_m:.2f} → {phy_22_fs_m:.3f}\n" + rf"($\diamond$ from-scratch: {phy_22_sc_u:.3f})",
            4.95, "d",
        ),
    ]):
        ax = fig.add_subplot(gs[1, col_idx])
        ax.axvspan(-0.48, 0.48, color="#EDF4FF", alpha=0.95, zorder=0)
        for i, m in enumerate(MODELS_6):
            zs_vals = df_zs_b[df_zs_b["model"] == m]["u_S_XY"].values
            ep20_vals = df_fs_b[df_fs_b["model"] == m]["test20__u_S_XY"].values
            h_m = "//" if m == "1D-FNO" else None

            ax.bar(xm[i] - bw / 2, zs_vals.mean(), width=bw * 0.90, color=REG_COL_ZS,
                   edgecolor="#3F4A59", lw=0.62, hatch=h_m, zorder=3)
            ax.errorbar(xm[i] - bw / 2, zs_vals.mean(), yerr=zs_vals.std(ddof=1), fmt="none",
                        ecolor="#333333", elinewidth=0.75, capsize=1.8, zorder=5)
            ax.scatter(np.full_like(zs_vals, xm[i] - bw / 2) + np.linspace(-0.045, 0.045, 3), zs_vals,
                       s=4.6, fc="white", ec="#333333", lw=0.42, alpha=0.92, zorder=4)

            ax.bar(xm[i] + bw / 2, ep20_vals.mean(), width=bw * 0.90, color=REG_COL_20,
                   edgecolor="#111111", lw=0.68, hatch=h_m, zorder=3)
            ax.errorbar(xm[i] + bw / 2, ep20_vals.mean(), yerr=ep20_vals.std(ddof=1), fmt="none",
                        ecolor="#111111", elinewidth=0.85, capsize=2.0, capthick=0.75, zorder=5)
            ax.scatter(np.full_like(ep20_vals, xm[i] + bw / 2) + np.linspace(-0.045, 0.045, 3), ep20_vals,
                       s=4.6, fc="white", ec="#222222", lw=0.42, alpha=0.92, zorder=4)

        ax.scatter(bw / 2, sc_val, s=30, marker="D", fc="white", ec="#0B3B78", lw=1.05, zorder=7)
        ax.axhline(1.0, color=PALETTE["EB"], ls="--", lw=1.08, zorder=2)
        ax.text(5.48, 1.07, "EB = 1.0", color=PALETTE["EB"], fontsize=8.4, fontweight="bold", ha="right", va="bottom",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88), zorder=6)
        ax.set_xlim(-0.55, 5.55)
        ax.set_ylim(0, ylim_top)
        ax.set_xticks(xm)
        ax.set_xticklabels([MODEL_LABELS[m] for m in MODELS_6])
        ax.get_xticklabels()[0].set_fontweight("bold")
        ax.get_xticklabels()[0].set_color(PALETTE["PhyCoD"])
        ax.set_ylabel(r"Displacement $S_{XY}$ (n = 20)")
        ax.set_title(title_s, pad=28)
        ax.annotate(
            ann_txt,
            xy=(bw / 2, sc_val + 0.14), xytext=(2.15, ylim_top * 0.86),
            ha="center", va="center", fontsize=8.3, fontweight="bold", color=PALETTE["PhyCoD"],
            arrowprops=dict(arrowstyle="->", color=PALETTE["PhyCoD"], lw=0.92, connectionstyle="arc3,rad=0.14"),
            bbox=dict(boxstyle="round,pad=0.20", fc="#F2F7FF", ec=PALETTE["PhyCoD"], lw=0.65),
            zorder=6,
        )
        style_box_axes(ax, grid_axis="y")
        add_panel_label(ax, plet, dx=-0.14, dy=1.18)
        if col_idx == 0:
            reg_handles = [
                Patch(facecolor=REG_COL_ZS, edgecolor="#3F4A59", lw=0.68, label="Zero-shot (5-MW prior)"),
                Patch(facecolor=REG_COL_20, edgecolor="#111111", lw=0.68, label="Few-shot 20 ep (24 cases, matched)"),
                Patch(facecolor="white", edgecolor="#1F1F1F", lw=0.68, hatch="////", label="Non-causal 1D-FNO*"),
            ]
            ax.legend(
                handles=reg_handles, loc="lower center", bbox_to_anchor=(1.125, 1.02), ncol=3,
                frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CCCCCC",
                handlelength=1.45, fontsize=8.6, columnspacing=1.25, borderpad=0.25,
            )

    # =====================================================================
    # ROW 3 (Shared 6-line waveform legend centered above e & f)
    #   e: IEA 10-MW ZS native accel (4.5-8.5 s)   |   f: IEA 15-MW FS native accel (4.5-8.5 s)
    # =====================================================================
    # Panel e: IEA 10-MW Zero-Shot representative sweep tip acceleration
    ax_e = fig.add_subplot(gs[2, 0])
    c10 = "iea10mw_sweep_01_sub_outer_prediction.npz"
    p10_dir = OUT_P3 / "iea10mw" / "predictions_seed20240517"
    d10_phy = np.load(p10_dir / "PhyCoD" / c10)
    t10 = d10_phy["time"]
    sl10 = (t10 >= 4.5) & (t10 <= 8.5)
    t10z = t10[sl10]

    ax_e.axhspan(-35, 35, color="#F4F8FC", alpha=0.90, zorder=0)
    ax_e.axhline(35, color="#94A3B8", ls=":", lw=0.75, zorder=1)
    ax_e.axhline(-35, color="#94A3B8", ls=":", lw=0.75, zorder=1)
    for m, av in [("PhyCNN", 0.25), ("RT", 0.27), ("1D-FNO", 0.30)]:
        dm = np.load(p10_dir / m / c10)
        ax_e.plot(t10z, second_deriv(dm["u_pred"])[:, -6][sl10], color=PALETTE[m], lw=0.68, alpha=av,
                  label=MODEL_LABELS[m], zorder=2)
    ax_e.plot(t10z, second_deriv(d10_phy["u_base_static"])[:, -6][sl10], color=PALETTE["EB"],
              ls=LINESTYLES["EB"], lw=1.15, alpha=0.88, label="EB baseline", zorder=3)
    ax_e.plot(t10z, second_deriv(d10_phy["u_pred"])[:, -6][sl10], color=PALETTE["PhyCoD"],
              ls="-", lw=1.90, alpha=0.95, label="PhyCoD", zorder=4)
    nat10 = np.load(ROOT / "metrics/native_acceleration_audit/cross_blade/iea10mw/iea10mw_sweep_01_sub_outer_native.npz")
    ax_e.plot(t10z, nat10["a_native"][:, -6][sl10], color=PALETTE["Ref"], ls="-", lw=1.30, label="Ref. (BeamDyn)", zorder=6)
    ax_e.set_yscale("symlog", linthresh=35.0, linscale=1.55)
    ax_e.set_xlim(4.5, 8.5)
    ax_e.set_ylim(-1800, 1800)
    ax_e.set_yticks([-1000, -250, -35, 0, 35, 250, 1000])
    ax_e.set_yticklabels(["−1000", "−250", "−35", "0", "35", "250", "1000"])
    ax_e.set_xlabel("Time (s)")
    ax_e.set_ylabel(r"Tip $a_X$ ($\mathrm{m\,s^{-2}}$, symlog)")
    ax_e.set_title("IEA 10-MW zero-shot acceleration (sweep case)", pad=28)
    style_box_axes(ax_e, grid_axis="both")
    add_panel_label(ax_e, "e", dx=-0.14, dy=1.18)

    # Panel f: IEA 15-MW Adapted representative burst tip acceleration
    ax_f = fig.add_subplot(gs[2, 1])
    fs_runs = OUT_P3 / "iea15mw" / "fewshot_adaptation" / "runs"
    c15 = "iea15mw_rand_08_burst_prediction.npz"
    d15_phy = np.load(fs_runs / "phycod_ep20" / f"seed_{REP_SEED}" / "predictions_test20" / c15)
    d15_fno = np.load(fs_runs / "1dfno_ep20" / f"seed_{REP_SEED}" / "predictions_test20" / c15)
    d15_cnn = np.load(fs_runs / "phycnn_ep20" / f"seed_{REP_SEED}" / "predictions_test20" / c15)
    d15_rt = np.load(fs_runs / "rt_ep20" / f"seed_{REP_SEED}" / "predictions_test20" / c15)
    t15 = d15_phy["time"]
    sl15 = (t15 >= 4.5) & (t15 <= 8.5)
    t15z = t15[sl15]

    ax_f.axhspan(-85, 85, color="#F4F8FC", alpha=0.90, zorder=0)
    ax_f.axhline(85, color="#94A3B8", ls=":", lw=0.75, zorder=1)
    ax_f.axhline(-85, color="#94A3B8", ls=":", lw=0.75, zorder=1)
    ax_f.plot(t15z, second_deriv(d15_cnn["u_pred"])[:, -6][sl15], color=PALETTE["PhyCNN"], lw=0.68, alpha=0.25, zorder=2)
    ax_f.plot(t15z, second_deriv(d15_rt["u_pred"])[:, -6][sl15], color=PALETTE["RT"], lw=0.68, alpha=0.27, zorder=2)
    ax_f.plot(t15z, second_deriv(d15_fno["u_pred"])[:, -6][sl15], color=PALETTE["1D-FNO"], lw=0.72, alpha=0.30, zorder=2)
    ax_f.plot(t15z, second_deriv(d15_phy["u_base_static"])[:, -6][sl15], color=PALETTE["EB"], ls=LINESTYLES["EB"], lw=1.15, alpha=0.88, zorder=3)
    ax_f.plot(t15z, second_deriv(d15_phy["u_pred"])[:, -6][sl15], color=PALETTE["PhyCoD"], ls="-", lw=1.90, alpha=0.95, zorder=4)
    nat15 = np.load(ROOT / "metrics/native_acceleration_audit/cross_blade/iea15mw/iea15mw_rand_08_burst_native.npz")
    ax_f.plot(t15z, nat15["a_native"][:, -6][sl15], color=PALETTE["Ref"], ls="-", lw=1.30, zorder=6)
    ax_f.set_yscale("symlog", linthresh=85.0, linscale=1.55)
    ax_f.set_xlim(4.5, 8.5)
    ax_f.set_ylim(-1400, 1400)
    ax_f.set_yticks([-800, -250, -85, 0, 85, 250, 800])
    ax_f.set_yticklabels(["−800", "−250", "−85", "0", "85", "250", "800"])
    ax_f.set_xlabel("Time (s)")
    ax_f.set_ylabel(r"Tip $a_X$ ($\mathrm{m\,s^{-2}}$, symlog)")
    ax_f.set_title("IEA 15-MW 24-case adapted acceleration (burst case)", pad=28)
    style_box_axes(ax_f, grid_axis="both")
    add_panel_label(ax_f, "f", dx=-0.14, dy=1.18)

    # Row 3 single shared 6-line legend centered seamlessly across e & f
    he, le = ax_e.get_legend_handles_labels()
    oe = [5, 4, 3, 0, 1, 2]  # Ref, PhyCoD, EB, PhyCNN, RT, 1D-FNO*
    ax_e.legend(
        [he[k] for k in oe], [le[k] for k in oe],
        loc="lower center", bbox_to_anchor=(1.125, 1.02), ncol=6,
        frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CCCCCC",
        handlelength=1.45, columnspacing=0.95, borderpad=0.25, fontsize=8.6,
    )

    save_fig_pair(fig, FIG_MAIN, "Fig04_cross_blade_generalization")


# =========================================================================
# MAIN FIG. 7: Combined Twist-Coupled Mechanics & Cycle-Aligned Phase Gating
# =========================================================================
def build_fig7():
    apply_nc_rcparams()
    manifest = pd.read_csv(ROOT / "metrics/nrel5mw_core/main31_manifest.csv")
    coords = ("alpha_x", "alpha_y", "alpha_xy")
    clabels = {
        "alpha_x": r"$\alpha_x$ (flap)",
        "alpha_y": r"$\alpha_y$ (edge)",
        "alpha_xy": r"$\alpha_{xy}$ (couple)",
    }
    ccolors = {"alpha_x": "#0066CC", "alpha_y": "#008A3B", "alpha_xy": "#7B3294"}

    # 31-case time means (3-seed averaged)
    rows = []
    for rec in manifest.itertuples(index=False):
        arr = np.stack([
            np.load(DATA_FROZEN / f"01_main31/phycod/seed_{s}/{rec.case_name}_prediction.npz")["theta"].astype(float)
            for s in SEEDS
        ], axis=0)
        for ci, cname in enumerate(coords):
            rows.append({
                "case_name": rec.case_name, "load_family": rec.load_family,
                "coord": cname, "time_mean": float(arr[:, :, ci].mean(axis=1).mean()),
            })
    df_stat = pd.DataFrame(rows)

    # Single-case diagnostics (highamp_20261116_02)
    shared = json.loads((DATA_FROZEN / "00_protocol/illustration_case.json").read_text(encoding="utf-8"))
    case_name = shared["case_name"]
    event_windows = [tuple(w) for w in shared["event_windows_s"]]
    theta_runs = {
        s: {k: v.astype(float) for k, v in np.load(DATA_FROZEN / f"00_protocol/retained_diagnostics/theta/{case_name}/seed_{s}.npz").items()}
        for s in SEEDS
    }
    single = {k: v.astype(float) for k, v in np.load(DATA_FROZEN / "00_protocol/retained_diagnostics/single_case/single_case_mechanism_signals.npz").items()}
    t = single["time"]

    fig = plt.figure(figsize=(10.6, 12.0))
    gs_outer = GridSpec(3, 1, figure=fig, height_ratios=[0.84, 1.52, 0.98], hspace=0.33)
    gs_top = gs_outer[0].subgridspec(1, 2, wspace=0.26)
    gs_bot = gs_outer[1].subgridspec(4, 1, height_ratios=[0.74, 0.94, 1.24, 0.88], hspace=0.22)
    gs_causal = gs_outer[2].subgridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.25)

    # --- Panel a: Nature-style Raincloud (Half-Violin KDE + Strip + Mean±SD) + Polarity Shading ---
    from scipy.stats import gaussian_kde
    ax_a = fig.add_subplot(gs_top[0, 0])
    xc = np.arange(len(coords))

    # Subtle polarity shading: >0 stiffening/positive shift vs <0 softening
    ax_a.axhspan(0.0, 0.088, color="#F0F6FC", alpha=0.65, zorder=0)
    ax_a.axhspan(-0.050, 0.0, color="#FDF4EE", alpha=0.65, zorder=0)
    ax_a.axhline(0.0, color="#222222", ls="--", lw=1.0, zorder=1)

    regimes = [
        ("frequency_sweep", "Sweep (n = 15)", "#1F6CA8", -0.17, -1),
        ("random_nonstationary", "Random (n = 16)", "#D96B27", +0.17, +1),
    ]
    from matplotlib.patches import Patch
    for rkey, rlbl, rcol, dx, side in regimes:
        rng = np.random.default_rng(42 if rkey == "frequency_sweep" else 43)
        for j, c in enumerate(coords):
            vals = df_stat[(df_stat["coord"] == c) & (df_stat["load_family"] == rkey)]["time_mean"].values
            pos = xc[j] + dx
            mu, sd = float(vals.mean()), float(vals.std(ddof=1))

            # Truncated KDE strictly within observed data support [min, max] (cut=0: never crosses y=0!)
            y_grid = np.linspace(vals.min(), vals.max(), 140)
            kde = gaussian_kde(vals, bw_method=0.45 if rkey == "random_nonstationary" else 0.75)
            dens = kde(y_grid)
            dens = dens / max(dens.max(), 1e-12) * 0.165
            x_edge = pos + side * dens
            ax_a.fill_betweenx(y_grid, pos, x_edge, color=rcol, alpha=0.30, edgecolor=rcol, lw=0.85, zorder=2)

            # Individual case strip dots tucked neatly on the inner side of the half-violin
            jit = rng.uniform(0.015, 0.095, len(vals)) * (-side)
            ax_a.scatter(pos + jit, vals, s=11, color=rcol, alpha=0.72, edgecolors="white", lw=0.35, zorder=3)

            # Crisp mean +/- SD summary indicator at center line
            ax_a.errorbar(pos, mu, yerr=sd, fmt="none", ecolor="#111111", elinewidth=1.0, capsize=2.2, capthick=0.85, zorder=5)
            ax_a.scatter(pos, mu, s=26, marker="D", color=rcol, edgecolors="#111111", lw=0.7, zorder=6)

    # Direct 31/31 polarity badges cleanly above/below each coordinate group
    badge_specs = [
        (0, 0.075, r"31/31 $> 0$", "#0066CC"),
        (1, -0.043, r"31/31 $< 0$", "#B84A14"),
        (2, 0.042, r"31/31 $> 0$", "#6A2C91"),
    ]
    for bx, by, btxt, bcol in badge_specs:
        ax_a.text(
            bx, by, btxt, ha="center", va="center", fontsize=8.5, fontweight="bold", color=bcol,
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=bcol, alpha=0.92, lw=0.6), zorder=7,
        )

    ax_a.set_xlim(-0.58, 2.58)
    ax_a.set_xticks(xc)
    ax_a.set_xticklabels([clabels[c] for c in coords])
    ax_a.set_ylim(-0.050, 0.086)
    ax_a.set_yticks([-0.04, -0.02, 0.00, 0.02, 0.04, 0.06, 0.08])
    ax_a.set_ylabel("Case time-mean coordinate")
    ax_a.set_title("Benchmark-wide sign consistency (all 31 cases)")
    style_box_axes(ax_a, grid_axis="y")
    leg_a = [
        Patch(facecolor="#1F6CA8", alpha=0.40, edgecolor="#1F6CA8", lw=0.8, label="Sweep (n = 15)"),
        Patch(facecolor="#D96B27", alpha=0.40, edgecolor="#D96B27", lw=0.8, label="Random (n = 16)"),
    ]
    ax_a.legend(handles=leg_a, loc="upper right", frameon=True, facecolor="white",
                framealpha=0.95, edgecolor="#CCCCCC", fontsize=8.5, borderpad=0.28)
    add_panel_label(ax_a, "a", dx=-0.14, dy=1.06)

    # --- Panel b: Slow vs gated-fast RMS decomposition (3 seeds) ---
    ax_b = fig.add_subplot(gs_top[0, 1])
    slow_m, slow_s, fast_m, fast_s = [], [], [], []
    slow_pts, fast_pts, ratio_m = [], [], []
    for ci, cname in enumerate(coords):
        sv = [float(np.sqrt(np.mean(theta_runs[s]["theta_slow"][:, ci] ** 2))) for s in SEEDS]
        fv = [float(np.sqrt(np.mean(theta_runs[s]["theta_gated_fast"][:, ci] ** 2))) for s in SEEDS]
        slow_m.append(np.mean(sv)); slow_s.append(np.std(sv, ddof=1)); slow_pts.append(sv)
        fast_m.append(np.mean(fv)); fast_s.append(np.std(fv, ddof=1)); fast_pts.append(fv)
        ratio_m.append(float(np.mean([f / s for f, s in zip(fv, sv)]) * 100.0))

    bw2 = 0.30
    ax_b.bar(xc - bw2 / 2, slow_m, width=bw2, color="#007F73", alpha=0.88, edgecolor="#111111", lw=0.6,
             label=r"Slow trend ($\alpha_j^{\mathrm{slow}}$)", zorder=3)
    ax_b.errorbar(xc - bw2 / 2, slow_m, yerr=slow_s, fmt="none", ecolor="#111111", lw=0.85, capsize=2.0, capthick=0.75, zorder=5)
    ax_b.bar(xc + bw2 / 2, fast_m, width=bw2, color="#C2275C", alpha=0.88, edgecolor="#111111", lw=0.6,
             label=r"Gated-fast ($q_\phi \alpha_j^{\mathrm{fast}}$)", zorder=3)
    ax_b.errorbar(xc + bw2 / 2, fast_m, yerr=fast_s, fmt="none", ecolor="#111111", lw=0.85, capsize=2.0, capthick=0.75, zorder=5)
    for j in range(3):
        ax_b.scatter(xc[j] - bw2 / 2 + np.linspace(-0.04, 0.04, 3), slow_pts[j], s=5.5, fc="white", ec="#222222", lw=0.45, alpha=0.92, zorder=4)
        ax_b.scatter(xc[j] + bw2 / 2 + np.linspace(-0.04, 0.04, 3), fast_pts[j], s=5.5, fc="white", ec="#222222", lw=0.45, alpha=0.92, zorder=4)
        ax_b.text(xc[j] + bw2 / 2, fast_m[j] + fast_s[j] + 0.0022, f"{ratio_m[j]:.1f}%",
                  ha="center", va="bottom", fontsize=8.9, fontweight="bold", color="#9E1946")
    ax_b.set_xticks(xc)
    ax_b.set_xticklabels([clabels[c] for c in coords])
    ax_b.set_ylim(0, 0.052)
    ax_b.set_ylabel("Component RMS amplitude")
    ax_b.set_title("Slow vs gated-fast RMS (% = fast/slow, sweep case)")
    style_box_axes(ax_b, grid_axis="y")
    ax_b.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CCCCCC", fontsize=8.7)
    add_panel_label(ax_b, "b", dx=-0.12, dy=1.06)

    # --- Panel c: Full-width 4-track vertically aligned causal mechanism (0-10 s) ---
    ax_c1 = fig.add_subplot(gs_bot[0, 0])
    ax_c2 = fig.add_subplot(gs_bot[1, 0], sharex=ax_c1)
    ax_c3 = fig.add_subplot(gs_bot[2, 0], sharex=ax_c1)
    ax_c4 = fig.add_subplot(gs_bot[3, 0], sharex=ax_c1)

    for ax in (ax_c1, ax_c2, ax_c3, ax_c4):
        for w0, w1 in event_windows:
            ax.axvspan(w0, w1, color="#D5DCE5", alpha=0.65, zorder=0)
        ax.axvspan(8.1, 8.5, color="#FDEBD0", alpha=0.80, zorder=0)

    # Track 1: Normalized load RMS + explicit band labels cleanly above curve
    ax_c1.plot(t, single["load_energy_norm"], color="#263645", lw=1.45, label="Norm. load RMS")
    ax_c1.set_ylim(0, 1.42)
    ax_c1.set_yticks([0.0, 0.5, 1.0])
    ax_c1.set_ylabel("Norm.\nload", fontsize=9.2)
    ax_c1.set_title("Vertically aligned cycle-level mechanism on shared sweep case (0–10 s)", pad=8)
    ax_c1.tick_params(labelbottom=False)
    for wi, (w0, w1) in enumerate(event_windows):
        x_lbl = 0.5 * (w0 + w1) if wi == 0 else 0.5 * (w0 + w1) - 0.16
        ax_c1.text(x_lbl, 1.24, f"High-load crest {wi + 1}", ha="center", va="center",
                   fontsize=8.1, fontweight="bold", color="#3A4A5C")
    ax_c1.text(8.46, 1.24, "Trough", ha="center", va="center",
               fontsize=8.1, fontweight="bold", color="#9E5B12")
    style_box_axes(ax_c1, grid_axis="both")
    add_panel_label(ax_c1, "c", dx=-0.06, dy=1.12)

    # Track 2: Tip error magnitude (expanded headroom so legend never touches curves)
    ax_c2.plot(t, single["base_err_xy"], color="#555555", ls=LINESTYLES["EB"], lw=1.25, label="EB baseline")
    ax_c2.plot(t, single["full_err_xy"], color=PALETTE["PhyCoD"], ls="-", lw=1.65, label="PhyCoD")
    ax_c2.set_ylim(0, 1.65)
    ax_c2.set_yticks([0.0, 0.5, 1.0, 1.5])
    ax_c2.set_ylabel("Tip error\n(m)", fontsize=9.2)
    ax_c2.tick_params(labelbottom=False)
    style_box_axes(ax_c2, grid_axis="both")
    ax_c2.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.95,
                 edgecolor="#CCCCCC", fontsize=8.4, borderpad=0.20, handlelength=1.6)

    # Track 3: Three learned dynamic stiffness coordinates (expanded headroom so legend never covers curves)
    track3_colors = {"alpha_x": "#1E3A8A", "alpha_y": "#B91C1C", "alpha_xy": "#6D28D9"}
    ax_c3.axhline(0.0, color="#555555", ls=":", lw=0.85, zorder=1)
    for cname, ls_c, lbl_s in [("alpha_x", "-", r"$\alpha_x$ (flap)"),
                               ("alpha_y", "--", r"$\alpha_y$ (edge)"),
                               ("alpha_xy", "-.", r"$\alpha_{xy}$ (couple)")]:
        stk = np.stack([theta_runs[s][cname] for s in SEEDS], axis=0)
        mu, sd = stk.mean(axis=0), stk.std(axis=0, ddof=1)
        ax_c3.fill_between(t, mu - sd, mu + sd, color=track3_colors[cname], alpha=0.18, zorder=2)
        ax_c3.plot(t, theta_runs[REP_SEED][cname], color=track3_colors[cname], ls=ls_c, lw=1.45, label=lbl_s, zorder=3)
    ax_c3.set_ylim(-0.072, 0.148)
    ax_c3.set_yticks([-0.05, 0.00, 0.05, 0.10])
    ax_c3.set_ylabel("Stiffness\ncoord.", fontsize=9.2)
    ax_c3.tick_params(labelbottom=False)
    style_box_axes(ax_c3, grid_axis="both")
    ax_c3.legend(loc="upper left", ncol=3, frameon=True, facecolor="white", framealpha=0.95,
                 edgecolor="#CCCCCC", fontsize=8.4, handlelength=1.6, columnspacing=0.9, borderpad=0.20)

    # Track 4: Shared phase gate q_phi (expanded headroom so legend never covers curve/band)
    g_stk = np.stack([theta_runs[s]["g_phase"] for s in SEEDS], axis=0)
    g_mu, g_sd = g_stk.mean(axis=0), g_stk.std(axis=0, ddof=1)
    ax_c4.axhline(0.20, color="#888888", ls=":", lw=0.90, zorder=1)
    ax_c4.fill_between(t, g_mu - g_sd, g_mu + g_sd, color="#C85A17", alpha=0.20, zorder=2)
    ax_c4.plot(t, theta_runs[REP_SEED]["g_phase"], color="#C85A17", lw=1.45, label=r"Shared phase gate $q_\phi$ (3 seeds)")
    ax_c4.set_xlim(0, 10)
    ax_c4.set_ylim(0.05, 0.44)
    ax_c4.set_yticks([0.1, 0.2, 0.3, 0.4])
    ax_c4.set_xlabel("Time (s)")
    ax_c4.set_ylabel("Phase\ngate " + r"$q_\phi$", fontsize=9.2)
    style_box_axes(ax_c4, grid_axis="both")
    ax_c4.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95,
                 edgecolor="#CCCCCC", fontsize=8.4, borderpad=0.20, handlelength=1.6)
    fig.align_ylabels([ax_c1, ax_c2, ax_c3, ax_c4])

    # --- Panel d & e: Controlled Sectional-Coupling Causal Intervention on IEA 15-MW (gamma in [-1, +1]) ---
    p_ci = ROOT / "metrics" / "sectional_coupling_intervention" / "five_gamma_damped"
    df_ci_m = pd.read_csv(p_ci / "causal_intervention_master_summary.csv").sort_values("gamma")
    df_ci_s = pd.read_csv(p_ci / "causal_intervention_by_seed.csv")
    gammas = df_ci_m["gamma"].values
    g_dense = np.linspace(-1.05, 1.05, 200)

    ax_d = fig.add_subplot(gs_causal[0, 0])
    ax_d.axhline(0.0, color="#64748B", ls="--", lw=0.85, zorder=1)
    ax_d.axvline(0.0, color="#94A3B8", ls=":", lw=0.80, zorder=1)
    ax_d.axhspan(0.0, 0.098, color="#F3F0FA", alpha=0.45, zorder=0)
    ax_d.axhspan(-0.172, 0.0, color="#FDF4EE", alpha=0.45, zorder=0)

    # Fit continuum-mechanics laws: odd linear alpha_xy and even Schur-complement quadratic alpha_y
    ax_m = df_ci_m["alpha_x_mean"].values
    ax_sd = df_ci_m["alpha_x_std"].values
    ay_m = df_ci_m["alpha_y_mean"].values
    ay_sd = df_ci_m["alpha_y_std"].values
    axy_m = df_ci_m["alpha_xy_mean"].values
    axy_sd = df_ci_m["alpha_xy_std"].values

    c_lin = np.polyfit(gammas, axy_m, 1)
    r2_axy = 1.0 - float(np.sum((axy_m - np.polyval(c_lin, gammas)) ** 2) / np.sum((axy_m - axy_m.mean()) ** 2))
    X2 = np.column_stack([np.ones_like(gammas), gammas ** 2])
    b_quad, *_ = np.linalg.lstsq(X2, ay_m, rcond=None)
    r2_ay = 1.0 - float(np.sum((ay_m - (b_quad[0] + b_quad[1] * (gammas ** 2))) ** 2) / np.sum((ay_m - ay_m.mean()) ** 2))
    loo_errs = []
    for li in range(len(gammas)):
        lmask = np.arange(len(gammas)) != li
        cl = np.polyfit(gammas[lmask], axy_m[lmask], 1)
        loo_errs.append(abs((axy_m[li] - cl[1]) / cl[0] - gammas[li]))
    loo_mae = float(np.mean(loo_errs))
    zero_cross = float(-c_lin[1] / c_lin[0])

    # Theory fit lines (unique line styles) paired cleanly with data markers + errorbars (no competing solid polyline!)
    ax_d.plot(g_dense, np.polyval(c_lin, g_dense), color="#6D28D9", ls="--", lw=1.65, alpha=0.92, zorder=3)
    ax_d.plot(g_dense, b_quad[0] + b_quad[1] * (g_dense ** 2), color="#B91C1C", ls=":", lw=1.75, alpha=0.95, zorder=3)

    ax_d.errorbar(gammas, axy_m, yerr=axy_sd, fmt="o", color="#6D28D9", ms=5.8,
                  capsize=2.6, capthick=0.85, mfc="white", mew=1.45, zorder=5)
    ax_d.errorbar(gammas, ay_m, yerr=ay_sd, fmt="s", color="#B91C1C", ms=5.4,
                  capsize=2.6, capthick=0.85, mfc="white", mew=1.40, zorder=4)
    ax_d.errorbar(gammas, ax_m, yerr=ax_sd, fmt="^-", color="#1E3A8A", lw=1.45, ms=5.2,
                  capsize=2.4, capthick=0.80, mfc="white", mew=1.25, zorder=3)

    ax_d.text(-0.98, 0.079, "20/20 > 0", fontsize=8.0, fontweight="bold", color="#6D28D9", ha="left", va="center",
              bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#6D28D9", lw=0.55, alpha=0.92), zorder=6)
    ax_d.text(0.98, -0.015, "20/20 < 0", fontsize=8.0, fontweight="bold", color="#6D28D9", ha="right", va="center",
              bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#6D28D9", lw=0.55, alpha=0.92), zorder=6)
    ax_d.annotate(
        r"Zero crossing ($\rho = -1.00$)" + "\n" + rf"LOO inverse $\gamma$ MAE = {loo_mae:.3f}",
        xy=(zero_cross, 0.001), xytext=(0.48, 0.060),
        ha="center", va="center", fontsize=7.9, fontweight="bold", color="#5B21B6",
        arrowprops=dict(arrowstyle="->", color="#5B21B6", lw=0.85, connectionstyle="arc3,rad=0.14"),
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#6D28D9", lw=0.55, alpha=0.94),
        zorder=6,
    )
    ax_d.set_xlim(-1.12, 1.12)
    ax_d.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax_d.set_ylim(-0.170, 0.096)
    ax_d.set_yticks([-0.16, -0.12, -0.08, -0.04, 0.00, 0.04, 0.08])
    ax_d.set_xlabel(r"Sectional off-diagonal coupling scale $\gamma$")
    ax_d.set_ylabel("Learned mean coordinate (20 cases)")
    ax_d.set_title("Controlled causal intervention on IEA 15-MW (3 seeds)")
    style_box_axes(ax_d, grid_axis="both")
    from matplotlib.lines import Line2D
    leg_d = [
        Line2D([0], [0], color="#6D28D9", ls="--", lw=1.65, marker="o", ms=5.4, mfc="white", mew=1.35,
               label=rf"$\bar{{\alpha}}_{{xy}}(\gamma)$: linear fit ($R^2={r2_axy:.3f}$)"),
        Line2D([0], [0], color="#B91C1C", ls=":", lw=1.75, marker="s", ms=5.0, mfc="white", mew=1.30,
               label=rf"$\bar{{\alpha}}_y(\gamma)$: quadratic $-\gamma^2$ Schur fit ($R^2={r2_ay:.3f}$)"),
        Line2D([0], [0], color="#1E3A8A", ls="-", lw=1.45, marker="^", ms=4.8, mfc="white", mew=1.20,
               label=r"$\bar{\alpha}_x(\gamma)$: near-constant baseline"),
    ]
    ax_d.legend(handles=leg_d, loc="lower left", frameon=True, facecolor="white", framealpha=0.95,
                edgecolor="#CCCCCC", fontsize=7.6, borderpad=0.24, handlelength=2.6)
    add_panel_label(ax_d, "d", dx=-0.12, dy=1.06)

    # Panel e: Held-out 20-case accuracy across all 5 gamma variants (adapted u & a_hp vs 5-MW ZS)
    ax_e = fig.add_subplot(gs_causal[0, 1])
    a_hp_col = "test20__a_hp_diff_S_XY" if "test20__a_hp_diff_S_XY" in df_ci_s.columns else "test20__a_S_XY"
    g_stats = df_ci_s.groupby("gamma")[["test20__u_S_XY", a_hp_col]].agg(["mean", "std"]).reindex(gammas)
    u_m = g_stats[("test20__u_S_XY", "mean")].values
    u_s = g_stats[("test20__u_S_XY", "std")].values
    a_m = g_stats[(a_hp_col, "mean")].values
    a_s = g_stats[(a_hp_col, "std")].values
    zs_u = df_ci_m["zs5mw_u_S_XY"].values

    ax_e.axhline(1.0, color=PALETTE["EB"], ls="--", lw=1.15, zorder=1)
    ax_e.plot(gammas, zs_u, "D:", color="#64748B", lw=1.35, ms=4.8, mfc="white", mew=1.1, zorder=3)
    ax_e.errorbar(gammas, a_m, yerr=a_s, fmt="s--", color="#D97706", lw=1.55, ms=5.2,
                  capsize=2.4, capthick=0.80, mfc="white", mew=1.25, zorder=4)
    ax_e.errorbar(gammas, u_m, yerr=u_s, fmt="o-", color=PALETTE["PhyCoD"], lw=1.80, ms=5.6,
                  capsize=2.6, capthick=0.85, mfc="white", mew=1.35, zorder=5)

    ax_e.set_xlim(-1.12, 1.12)
    ax_e.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax_e.set_ylim(0.0, 2.75)
    ax_e.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    ax_e.set_xlabel(r"Sectional off-diagonal coupling scale $\gamma$")
    ax_e.set_ylabel(r"Held-out MSE ratio ($S_{XY}$)")
    ax_e.set_title("Held-out accuracy across coupling sweep")
    style_box_axes(ax_e, grid_axis="both")
    leg_e = [
        Line2D([0], [0], color="#64748B", ls=":", lw=1.45, marker="D", ms=4.6, mfc="white", mew=1.1,
               label=r"5-MW zero-shot $\mathbf{u}$"),
        Line2D([0], [0], color="#D97706", ls="--", lw=1.55, marker="s", ms=4.8, mfc="white", mew=1.2,
               label=r"Adapted $\mathbf{a}_{\mathrm{hp}}$"),
        Line2D([0], [0], color=PALETTE["PhyCoD"], ls="-", lw=1.80, marker="o", ms=5.0, mfc="white", mew=1.3,
               label=r"Adapted $\mathbf{u}$"),
        Line2D([0], [0], color=PALETTE["EB"], ls="--", lw=1.25, label="EB baseline (1.0)"),
    ]
    ax_e.legend(handles=leg_e, loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.95,
                edgecolor="#CCCCCC", fontsize=7.6, borderpad=0.22, handlelength=2.4, columnspacing=0.9,
                bbox_to_anchor=(0.50, 0.985))
    add_panel_label(ax_e, "e", dx=-0.14, dy=1.06)

    save_fig_pair(fig, FIG_MAIN, "Fig06_physics_mechanism_combined")


# =========================================================================
# MAIN FIG. 8: Spatial Compliance, Roughness & Accuracy-Efficiency Pareto Fronts
# =========================================================================
def build_fig8():
    apply_nc_rcparams()
    df_seed = pd.read_csv(OUT_P2 / "six_model_by_seed.csv")
    df_m = df_seed[df_seed["split"] == "main31"]
    df_a = df_seed[df_seed["split"] == "engineering9_A"]
    manifest = pd.read_csv(ROOT / "metrics/nrel5mw_core/main31_manifest.csv")
    case_names = manifest["case_name"].tolist()

    # Compute exact 48-station spanwise X RMSE profiles AND exact correction-field Y roughness (Methods def!)
    s_norm = pd.read_csv(ROOT / "configs/blades/nrel5mw_blade_49stations.csv")["station_eta"].to_numpy(dtype=float)[1:]
    x_cols = np.arange(0, 288, 6)
    y_cols = np.arange(1, 288, 6)
    aero_names = [f"eng_U{u}_TIA_w0{w}" for u in ("08p0", "11p4", "16p0") for w in (1, 2, 3)]

    def _corr_rough(arr, cols):
        u = arr[:, cols]
        d2 = np.diff(u, n=2, axis=1)
        return float(np.sqrt(np.mean(d2 ** 2)) / max(np.sqrt(np.mean(u ** 2)), 1e-12))

    ref_ry_main = float(np.mean([
        _corr_rough(load_nrel_prediction("main31", "PhyCoD", SEEDS[0], c)["u_ref"]
                    - load_nrel_prediction("main31", "PhyCoD", SEEDS[0], c)["u_eb"], y_cols)
        for c in case_names
    ]))
    ref_ry_aero = float(np.mean([
        _corr_rough(load_nrel_prediction("engineering9_A", "PhyCoD", SEEDS[0], c)["u_ref"]
                    - load_nrel_prediction("engineering9_A", "PhyCoD", SEEDS[0], c)["u_eb"], y_cols)
        for c in aero_names
    ]))

    span_rmse = {}
    corr_ry_main, corr_ry_aero = {}, {}
    eb_accum = []
    for m in MODELS_6:
        per_run, m_ry_seeds, a_ry_seeds = [], [], []
        for s in SEEDS:
            c_rmses, c_rys = [], []
            for cname in case_names:
                d = load_nrel_prediction("main31", m, s, cname)
                err = d["u_pred"][:, x_cols] - d["u_ref"][:, x_cols]
                c_rmses.append(np.sqrt(np.mean(err ** 2, axis=0)))
                c_rys.append(_corr_rough(d["u_pred"] - d["u_eb"], y_cols))
                if m == "PhyCoD" and s == SEEDS[0]:
                    eb_err = d["u_eb"][:, x_cols] - d["u_ref"][:, x_cols]
                    eb_accum.append(np.sqrt(np.mean(eb_err ** 2, axis=0)))
            per_run.append(np.mean(c_rmses, axis=0))
            m_ry_seeds.append(float(np.mean(c_rys)) / ref_ry_main)

            a_rys = []
            for cname in aero_names:
                d = load_nrel_prediction("engineering9_A", m, s, cname)
                a_rys.append(_corr_rough(d["u_pred"] - d["u_eb"], y_cols))
            a_ry_seeds.append(float(np.mean(a_rys)) / ref_ry_aero)
        span_rmse[m] = np.mean(per_run, axis=0)
        corr_ry_main[m] = np.array(m_ry_seeds)
        corr_ry_aero[m] = np.array(a_ry_seeds)
    span_rmse["EB"] = np.mean(eb_accum, axis=0)

    # Measured 10-s single/batched latencies (ms)
    lat_single_ms = {
        "OpenFAST–BeamDyn": 3365.7,
        "EB": 702.6,
        "PhyCoD (A800 single)": 591.0,
        "PhyCoD (A800 batched)": 54.4,
        "1D-FNO": 11.02,
        "PhyCNN": 14.39,
        "RT": 9.26,
        "DeepONet": 15.53,
        "RL": 7.91,
    }

    fig = plt.figure(figsize=(9.6, 7.55))
    gs_top = GridSpec(1, 2, figure=fig, left=0.072, right=0.985, top=0.945, bottom=0.580, wspace=0.25)
    gs_bot = GridSpec(1, 1, figure=fig, left=0.055, right=0.975, top=0.470, bottom=0.025)

    # --- Panel a: Full-span X RMSE + Clamped-root leakage inset bar ---
    ax_a = fig.add_subplot(gs_top[0, 0])
    ax_a.plot(s_norm, span_rmse["EB"], color=PALETTE["EB"], ls=LINESTYLES["EB"], lw=1.25, label="EB baseline", zorder=2)
    for m in ["RL", "DeepONet", "RT", "PhyCNN", "1D-FNO"]:
        ax_a.plot(s_norm, span_rmse[m], color=PALETTE[m], ls=LINESTYLES[m], lw=1.15, alpha=0.88, label=MODEL_LABELS[m], zorder=3)
    ax_a.plot(s_norm, span_rmse["PhyCoD"], color=PALETTE["PhyCoD"], ls="-", lw=1.90, label="PhyCoD", zorder=5)
    ax_a.set_xlim(0, 1.0)
    ax_a.set_ylim(0, 1.48)
    ax_a.set_xlabel(r"Normalized span $s/L$")
    ax_a.set_ylabel("Mean flapwise X RMSE (m)")
    ax_a.set_title("Full-span error & near-root accuracy (31 cases)")
    style_box_axes(ax_a, grid_axis="both")
    ha, la = ax_a.get_legend_handles_labels()
    # Unified causal-first order: PhyCoD, PhyCNN, RT, DeepONet, RL, 1D-FNO*, EB baseline
    oa = [6, 4, 3, 2, 1, 5, 0]
    ax_a.legend([ha[k] for k in oa], [la[k] for k in oa], loc="upper left", ncol=2, frameon=True,
                facecolor="white", framealpha=0.94, edgecolor="#CCCCCC", handlelength=1.4,
                columnspacing=0.7, borderpad=0.25, fontsize=8.3)

    # Inset: Root station X RMSE (mm) across all 6 models (full readable model names!)
    ax_ins = ax_a.inset_axes([0.13, 0.35, 0.45, 0.33])
    root_vals = [df_m[df_m["model"] == m]["root_rmse_X_mm"].mean() for m in MODELS_6]
    bars_ins = ax_ins.bar(np.arange(len(MODELS_6)), root_vals, color=[PALETTE[m] for m in MODELS_6],
                          edgecolor="#111111", lw=0.5, width=0.68)
    for m, b_obj in zip(MODELS_6, bars_ins):
        if m == "1D-FNO":
            b_obj.set_hatch("//")
    ax_ins.set_yscale("log")
    ax_ins.set_ylim(0.03, 60)
    ax_ins.set_xticks(np.arange(len(MODELS_6)))
    ax_ins.set_xticklabels([MODEL_LABELS[m] for m in MODELS_6], fontsize=7.1, rotation=32, ha="right")
    ax_ins.set_ylabel("Near-root X (mm)", fontsize=7.6)
    ax_ins.set_title("First free station (0.07 vs 22.18 mm)", fontsize=7.9, pad=2)
    ax_ins.tick_params(labelsize=7.3, direction="in", top=True, right=True)
    ax_ins.grid(True, axis="y", color="#E5E5E5", lw=0.45)
    ax_ins.set_facecolor("#FCFCFD")
    add_panel_label(ax_a, "a", dx=-0.12, dy=1.06)

    # --- Panel b: Displacement-correction Y roughness ratio (exact Methods definition!) ---
    ax_b = fig.add_subplot(gs_top[0, 1])
    xg = np.arange(2)
    w = 0.125
    offs = (np.arange(len(MODELS_6)) - (len(MODELS_6) - 1) / 2.0) * w
    for i, m in enumerate(MODELS_6):
        m_main = corr_ry_main[m]
        m_aero = corr_ry_aero[m]
        means = [m_main.mean(), m_aero.mean()]
        stds = [m_main.std(ddof=1), m_aero.std(ddof=1)]
        hatch = "//" if m == "1D-FNO" else None
        ax_b.bar(xg + offs[i], means, width=w * 0.90, color=PALETTE[m], edgecolor="#111111",
                 lw=0.55, alpha=0.90, hatch=hatch, label=MODEL_LABELS[m], zorder=3)
        ax_b.errorbar(xg + offs[i], means, yerr=stds, fmt="none", ecolor="#111111", lw=0.85, capsize=2.0, capthick=0.75, zorder=5)
        for j, vals in enumerate([m_main, m_aero]):
            jit = np.linspace(-w * 0.14, w * 0.14, 3)
            ax_b.scatter(xg[j] + offs[i] + jit, vals, s=5.2, fc="white", ec="#222222", lw=0.45, alpha=0.92, zorder=4)

    ax_b.axhline(1.0, color="#222222", ls="--", lw=1.05, zorder=2)
    ax_b.text(1.44, 1.07, "Ref. = 1.0", color="#222222", fontsize=8.4, fontweight="bold", ha="right", va="bottom",
              bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.90), zorder=6)
    ax_b.set_xticks(xg)
    ax_b.set_xticklabels(["Prescribed loads\n(n = 31 cases)", "Turbulent aero OOD\n(IEC A, n = 9 cases)"])
    ax_b.set_ylim(0.0, 3.65)
    ax_b.set_ylabel("Correction-field Y roughness ratio")
    ax_b.set_title("Spanwise smoothness of learned correction")
    style_box_axes(ax_b, grid_axis="y")
    ax_b.legend(handles=make_bar_legend_handles(), loc="upper right", ncol=3, frameon=True, facecolor="white", framealpha=0.94,
                edgecolor="#CCCCCC", handlelength=1.45, columnspacing=0.65, borderpad=0.26, fontsize=8.4)
    add_panel_label(ax_b, "b", dx=-0.12, dy=1.06)

    # --- Panel c: Ultra-Clean Nature Communications (2026) Style-1 Heptagonal Error Radar ---
    from matplotlib.patches import Polygon
    from matplotlib.lines import Line2D

    ax_c = fig.add_subplot(gs_bot[0, 0])
    ax_c.set_aspect("equal", adjustable="box")
    ax_c.axis("off")

    # Exact 3-seed means directly from archived CSVs
    df_cont = df_seed[df_seed["split"] == "continuation20s_10_20s"]
    df_p3_all = pd.read_csv(OUT_P3 / "cross_blade_by_seed.csv")
    df_10_zs = df_p3_all[df_p3_all["blade_id"] == "iea10mw"]
    df_fs20 = pd.read_csv(OUT_P3 / "iea15mw" / "fewshot_adaptation" / "fewshot_by_seed.csv")
    df_fs20 = df_fs20[df_fs20["budget_epochs"] == 20]
    df_22_fs = pd.read_csv(
        ROOT / "metrics" / "cross_blade_iea10_15_22mw" / "iea22mw_fewshot" / "iea22mw_fewshot_by_seed.csv"
    )

    row_models = ["PhyCoD", "PhyCNN", "RT", "DeepONet", "RL", "1D-FNO"]
    col_specs = [
        ("Disp. u\n(5-MW ID)", df_m, "u_S_XY"),
        ("Acc. a\n(5-MW ID)", df_m, "a_S_XY"),
        ("20-s u\n(OOD)", df_cont, "u_S_XY"),
        ("Aero u\n(IEC A)", df_a, "u_S_XY"),
        ("10-MW\nZS u", df_10_zs, "u_S_XY"),
        ("15-MW\nFS u", df_fs20, "test20__u_S_XY"),
        ("22-MW\nFS u", df_22_fs, "test20__u_S_XY"),
    ]
    mat = np.zeros((len(row_models), len(col_specs)))
    for i, m in enumerate(row_models):
        for j, (_, df_b, col_name) in enumerate(col_specs):
            mat[i, j] = float(df_b[df_b["model"] == m][col_name].mean())

    n_axes = len(col_specs)
    angles = np.pi / 2.0 - np.linspace(0, 2 * np.pi, n_axes, endpoint=False)

    # Regular heptagonal spider web (smaller = lower error; EB = 1.0 dashed polygon; >1.5 capped)
    r_cap = 1.50
    ring_radii = [0.50, 1.00, 1.50]
    ring_labels = ["0.5", "1.0 (EB)", "≥1.5"]
    pts_outer = np.column_stack([r_cap * np.cos(angles), r_cap * np.sin(angles)])
    pts_eb = np.column_stack([1.00 * np.cos(angles), 1.00 * np.sin(angles)])
    pts_inner = np.column_stack([0.50 * np.cos(angles), 0.50 * np.sin(angles)])

    # Soft blush degradation band outside EB = 1.0; crisp white interior inside EB = 1.0
    ax_c.add_patch(Polygon(pts_outer, closed=True, facecolor="#FDF2F2", edgecolor="#D4B4B4", lw=0.85, zorder=0.2))
    ax_c.add_patch(Polygon(pts_eb, closed=True, facecolor="#FFFFFF", edgecolor="none", zorder=0.4))
    ax_c.add_patch(Polygon(pts_inner, closed=True, facecolor="none", edgecolor="#DCE3EC", lw=0.65, zorder=1.0))
    ax_c.add_patch(Polygon(pts_eb, closed=True, facecolor="none", edgecolor="#C0392B", lw=1.20, ls="--", zorder=2.2))
    for ang in angles:
        ax_c.plot([0, r_cap * np.cos(ang)], [0, r_cap * np.sin(ang)], color="#D5DDE8", lw=0.70, zorder=1.2)

    tick_ang = angles[0] - 0.16
    for r_val, rlbl in zip(ring_radii, ring_labels):
        ax_c.text(r_val * np.cos(tick_ang), r_val * np.sin(tick_ang), rlbl,
                  ha="left", va="center", fontsize=7.6,
                  color="#A93226" if "EB" in rlbl else "#64748B",
                  fontweight="bold" if "EB" in rlbl else "normal",
                  bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.78), zorder=7)

    # Axis labels neatly spaced outside the heptagon
    for ang, (lbl, _, _) in zip(angles, col_specs):
        x = r_cap * 1.13 * np.cos(ang)
        y = r_cap * 1.13 * np.sin(ang)
        ca, sa = np.cos(ang), np.sin(ang)
        ha = "center" if abs(ca) < 0.22 else ("left" if ca > 0 else "right")
        va = "bottom" if sa > 0.75 else ("top" if sa < -0.65 else "center")
        ax_c.text(x, y, lbl, ha=ha, va=va, fontsize=8.8, fontweight="bold", color="#1E293B", linespacing=1.10)

    # Soft translucent Nature-style polygons (worst/largest behind, PhyCoD crisp blue core on top)
    draw_order = ["RL", "DeepONet", "RT", "PhyCNN", "1D-FNO", "PhyCoD"]
    soft_fills = {
        "RL": ("#D4A72C", 0.14),
        "DeepONet": ("#2A9D8F", 0.14),
        "RT": ("#E05A47", 0.15),
        "PhyCNN": ("#E67E22", 0.16),
        "1D-FNO": ("#8E67B3", 0.15),
        "PhyCoD": ("#0066CC", 0.30),
    }
    for m in draw_order:
        idx = row_models.index(m)
        vals = mat[idx, :]
        r_vals = np.where(vals >= 10.0, r_cap, np.minimum(vals, r_cap))
        xs = r_vals * np.cos(angles)
        ys = r_vals * np.sin(angles)
        pts = np.column_stack([xs, ys])
        fc, falpha = soft_fills[m]
        is_phy = (m == "PhyCoD")
        is_nc = (m == "1D-FNO")
        ec = PALETTE[m]
        lw = 2.30 if is_phy else (1.40 if is_nc else 1.10)
        ls = "--" if is_nc else "-"
        z_poly = 5.5 if is_phy else (4.2 if is_nc else 3.0)

        ax_c.add_patch(Polygon(pts, closed=True, facecolor=fc, edgecolor="none", alpha=falpha, zorder=z_poly))
        ax_c.add_patch(Polygon(pts, closed=True, facecolor="none", edgecolor=ec, lw=lw, ls=ls,
                               alpha=0.96 if is_phy else 0.82, zorder=z_poly + 0.3))
        ax_c.scatter(xs, ys, s=30 if is_phy else 15, color=ec if is_phy else "white",
                     edgecolors=ec, linewidths=1.15 if is_phy else 0.95, zorder=z_poly + 0.5)

    # Ultra-clean, lightweight frameless-style legend placed gracefully to the right (matching NC 2026 Fig. 8)
    leg_handles = []
    for idx, m in enumerate(row_models):
        is_phy = (m == "PhyCoD")
        is_nc = (m == "1D-FNO")
        cnt = int(np.sum(mat[idx, :] < 1.0))
        lbl = f"{MODEL_LABELS[m]} ({cnt}/7)"
        leg_handles.append(
            Line2D([0], [0], color=PALETTE[m], lw=2.3 if is_phy else 1.4,
                   ls="--" if is_nc else "-", marker="o", ms=5.0 if is_phy else 3.8,
                   mfc=PALETTE[m] if is_phy else "white", mec=PALETTE[m], label=lbl)
        )
    leg = ax_c.legend(
        handles=leg_handles, loc="center left", bbox_to_anchor=(0.94, 0.50),
        frameon=False, fontsize=9.0, handlelength=2.1, labelspacing=0.72,
    )
    for txt in leg.get_texts():
        if txt.get_text().startswith("PhyCoD"):
            txt.set_fontweight("bold")
            txt.set_color(PALETTE["PhyCoD"])
        elif txt.get_text().startswith("1D-FNO"):
            txt.set_color("#5E3C99")
        else:
            txt.set_color("#1E293B")

    ax_c.set_xlim(-2.30, 2.55)
    ax_c.set_ylim(-1.82, 2.02)
    ax_c.set_title("Seven-benchmark error profile (smaller = better)", fontsize=10.2, fontweight="bold", pad=8)

    fig.text(0.018, 0.468, "c", fontsize=12.8, fontweight="bold", ha="left", va="bottom")

    save_fig_pair(fig, FIG_MAIN, "Fig07_regularization_benchmark_summary")


if __name__ == "__main__":
    build_fig5()
    build_fig7()
    build_fig8()
