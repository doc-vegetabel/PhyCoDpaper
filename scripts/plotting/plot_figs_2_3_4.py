"""Generate upgraded 6-model Nature Communications Main Figures 2, 3, and 4."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, PowerNorm
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_style import (
    DATA_FROZEN, OUT_P2, FIG_MAIN, SEEDS, REP_SEED, MODELS_6, MODELS_CAUSAL_FIRST,
    MODEL_LABELS, PALETTE, LINESTYLES,
    apply_nc_rcparams, style_box_axes, add_panel_label, make_bar_legend_handles,
    load_nrel_prediction, second_deriv, save_fig_pair,
)


def calc_window_sxy(pred: np.ndarray, ref: np.ndarray, base: np.ndarray, sl: slice) -> float:
    p, r, b = pred[sl], ref[sl], base[sl]
    sx = sy = 0.0
    for axis, offset in (("X", 0), ("Y", 1)):
        cols = np.arange(offset, 288, 6)
        mf = float(np.mean((p[:, cols] - r[:, cols]) ** 2)) / max(float(np.mean((b[:, cols] - r[:, cols]) ** 2)), 1e-18)
        ml = float(np.mean((p[:, cols[-5:]] - r[:, cols[-5:]]) ** 2)) / max(float(np.mean((b[:, cols[-5:]] - r[:, cols[-5:]]) ** 2)), 1e-18)
        mt = float(np.mean((p[:, cols[-1]] - r[:, cols[-1]]) ** 2)) / max(float(np.mean((b[:, cols[-1]] - r[:, cols[-1]]) ** 2)), 1e-18)
        val = 0.4 * mf + 0.4 * ml + 0.2 * mt
        if axis == "X":
            sx = val
        else:
            sy = val
    return 0.6 * sx + 0.4 * sy


# =========================================================================
# MAIN FIG. 2: NREL 5-MW main31 (6 models) + Kinematic Fidelity (u, v, a) + Spanwise Error
# =========================================================================
def build_fig2():
    apply_nc_rcparams()
    df_seed = pd.read_csv(OUT_P2 / "six_model_by_seed.csv")
    df_m = df_seed[df_seed["split"] == "main31"]

    case = "highamp_20261116_02"
    preds = {m: load_nrel_prediction("main31", m, REP_SEED, case) for m in MODELS_6}
    t = preds["PhyCoD"]["time"]
    u_ref = preds["PhyCoD"]["u_ref"]
    u_eb = preds["PhyCoD"]["u_eb"]

    fig = plt.figure(figsize=(10.6, 10.0))
    gs_outer = GridSpec(3, 1, figure=fig, height_ratios=[1.18, 1.50, 0.94], hspace=0.40)
    gs_top = gs_outer[0].subgridspec(1, 2, wspace=0.25)
    gs_mid = gs_outer[1].subgridspec(2, 3, hspace=0.26, wspace=0.10)
    gs_bot = gs_outer[2].subgridspec(1, 2, wspace=0.24)

    # --- Panel a: 6-model u, v, a grouped log bar chart (top-left) ---
    ax_a = fig.add_subplot(gs_top[0, 0])
    metrics = [("u_S_XY", "Displacement\n" + r"$\mathbf{u}$ ($S_{XY}$)"),
               ("v_S_XY", "Velocity\n" + r"$\mathbf{v}$ ($S_{XY}$)"),
               ("a_S_XY", "Acceleration\n" + r"$\mathbf{a}$ ($S_{XY}$)")]
    x_grp = np.arange(len(metrics))
    w = 0.125
    offsets = (np.arange(len(MODELS_6)) - (len(MODELS_6) - 1) / 2.0) * w

    for i, m in enumerate(MODELS_6):
        sub = df_m[df_m["model"] == m]
        means = [sub[col].mean() for col, _ in metrics]
        stds = [sub[col].std(ddof=1) for col, _ in metrics]
        hatch = "//" if m == "1D-FNO" else None
        ax_a.bar(
            x_grp + offsets[i], means, width=w * 0.90,
            color=PALETTE[m], edgecolor="#1F1F1F", linewidth=0.55, alpha=0.90,
            hatch=hatch, label=MODEL_LABELS[m], zorder=3,
        )
        ax_a.errorbar(
            x_grp + offsets[i], means, yerr=stds, fmt="none",
            ecolor="#111111", elinewidth=0.85, capsize=2.0, capthick=0.75, zorder=5,
        )
        for j, (col, _) in enumerate(metrics):
            vals = sub[col].values
            jitter = np.linspace(-w * 0.14, w * 0.14, len(vals))
            ax_a.scatter(
                x_grp[j] + offsets[i] + jitter, vals,
                s=5.2, facecolors="white", edgecolors="#222222", linewidths=0.45, alpha=0.92, zorder=4,
            )

    ax_a.axhline(1.0, color=PALETTE["EB"], linestyle="--", linewidth=1.1, zorder=2)
    ax_a.text(
        0.50, 1.25, "EB = 1.0", color=PALETTE["EB"], fontsize=8.8, fontweight="bold",
        ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85), zorder=6,
    )
    ax_a.set_yscale("log")
    ax_a.set_ylim(0.08, 1600)
    ax_a.set_xticks(x_grp)
    ax_a.set_xticklabels([lbl for _, lbl in metrics])
    ax_a.set_ylabel("Weighted MSE ratio (log scale)")
    ax_a.set_title("Prescribed-load benchmark (31 cases, 3 seeds)")
    # Highlight 484x-1211x acceleration gap cleanly in open white space
    ax_a.annotate(
        "PhyCoD: 0.38\n(484×–1,211× lower)",
        xy=(2 + offsets[0], 0.44), xytext=(1.22, 16.0),
        fontsize=8.8, fontweight="bold", color=PALETTE["PhyCoD"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["PhyCoD"], lw=0.95, connectionstyle="arc3,rad=0.14"),
        bbox=dict(boxstyle="round,pad=0.22", fc="#F2F7FF", ec=PALETTE["PhyCoD"], lw=0.7),
        zorder=6,
    )
    style_box_axes(ax_a, grid_axis="y", minor_grid=False)
    ax_a.legend(handles=make_bar_legend_handles(), loc="upper left", ncol=3, frameon=True, facecolor="white", framealpha=0.94,
                edgecolor="#CCCCCC", handlelength=1.45, columnspacing=0.8, borderpad=0.32, fontsize=8.7)
    add_panel_label(ax_a, "a", dx=-0.12, dy=1.05)

    # --- Panel b: Tip Acceleration X zoom (5.5-8.5 s) with symlog y-axis (zero clipping!) ---
    ax_b = fig.add_subplot(gs_top[0, 1])
    sl = (t >= 5.5) & (t <= 8.5)
    t_z = t[sl]
    # Use native high-precision BeamDyn nodal acceleration (ES20.12E3, free of 2.5 m/s^2 ASCII quantization)
    hp_p = ROOT / "trajectories_native_accel_12digit" / "nrel5mw_main31" / f"{case}_hp.npz"
    a_ref_x = np.load(hp_p)["a_native"][:, -6][sl]
    a_eb_x = second_deriv(u_eb)[:, -6][sl]
    a_phy_x_chk = second_deriv(preds["PhyCoD"]["u_pred"])[:, -6][sl]
    print(f"[Fig 2b native Ref] range=[{a_ref_x.min():.1f}, {a_ref_x.max():.1f}], RMS={np.sqrt(np.mean(a_ref_x**2)):.1f} | "
          f"EB=[{a_eb_x.min():.1f}, {a_eb_x.max():.1f}], RMS={np.sqrt(np.mean(a_eb_x**2)):.1f} | "
          f"PhyCoD=[{a_phy_x_chk.min():.1f}, {a_phy_x_chk.max():.1f}], RMS={np.sqrt(np.mean(a_phy_x_chk**2)):.1f}")

    # Subtle shaded linear core [-120, +120] m/s^2 so viewer sees linear vs log wings immediately
    ax_b.axhspan(-120, 120, color="#F6F9FC", alpha=0.85, zorder=0)
    ax_b.axhline(120, color="#999999", ls=":", lw=0.75, zorder=1)
    ax_b.axhline(-120, color="#999999", ls=":", lw=0.75, zorder=1)

    for m, alpha_v, lw in [("PhyCNN", 0.24, 0.68), ("RT", 0.26, 0.68), ("1D-FNO", 0.30, 0.72)]:
        am = second_deriv(preds[m]["u_pred"])[:, -6][sl]
        ax_b.plot(t_z, am, color=PALETTE[m], lw=lw, alpha=alpha_v, label=MODEL_LABELS[m], zorder=2)
    ax_b.plot(t_z, a_eb_x, color=PALETTE["EB"], ls=LINESTYLES["EB"], lw=1.15, alpha=0.88, label="EB baseline", zorder=3)
    a_phy_x = second_deriv(preds["PhyCoD"]["u_pred"])[:, -6][sl]
    ax_b.plot(t_z, a_phy_x, color=PALETTE["PhyCoD"], ls="-", lw=1.95, alpha=0.95, label="PhyCoD", zorder=4)
    ax_b.plot(t_z, a_ref_x, color=PALETTE["Ref"], ls="-", lw=1.35, label="Ref. (BeamDyn)", zorder=6)

    ax_b.set_yscale("symlog", linthresh=120.0, linscale=1.55)
    ax_b.set_xlim(5.5, 8.5)
    ax_b.set_ylim(-2600, 12000)
    ax_b.set_yticks([-1500, -500, -120, -60, 0, 60, 120, 500, 1500])
    ax_b.set_yticklabels(["−1500", "−500", "−120", "−60", "0", "60", "120", "500", "1500"])
    ax_b.set_xlabel("Time (s)")
    ax_b.set_ylabel(r"Tip $a_X$ ($\mathrm{m\,s^{-2}}$, symlog)")
    ax_b.set_title("Tip acceleration fidelity (sweep case, 5.5–8.5 s)")
    style_box_axes(ax_b, grid_axis="both")
    ax_b.legend(loc="upper right", ncol=3, frameon=True, facecolor="white", framealpha=0.95,
                edgecolor="#CCCCCC", handlelength=1.4, columnspacing=0.75, borderpad=0.26, fontsize=8.4)
    add_panel_label(ax_b, "b", dx=-0.12, dy=1.05)

    # --- Panel c: Spanwise absolute X error heatmaps (2x3 grid covering ALL 6 models!) ---
    hm_models = MODELS_6  # ["PhyCoD", "1D-FNO", "PhyCNN", "RT", "DeepONet", "RL"]
    x_cols = np.arange(0, 288, 6)
    s_norm = pd.read_csv(ROOT / "configs/blades/nrel5mw_blade_49stations.csv")["station_eta"].to_numpy(dtype=float)[1:]
    errs = {m: np.abs(preds[m]["u_pred"][:, x_cols] - u_ref[:, x_cols]) for m in hm_models}
    vmax = max(float(np.percentile(e, 99.8)) for e in errs.values())
    vmax = np.ceil(vmax * 5.0) / 5.0

    hm_axes = []
    for k, m in enumerate(hm_models):
        r_idx, c_idx = divmod(k, 3)
        ax = fig.add_subplot(gs_mid[r_idx, c_idx])
        im = ax.pcolormesh(
            t, s_norm, errs[m].T,
            cmap="magma_r", norm=PowerNorm(gamma=0.50, vmin=0.0, vmax=vmax),
            shading="auto", rasterized=True,
        )
        peak_rmse = float(np.sqrt(np.mean(errs[m] ** 2, axis=1)).max())
        mean_rmse = float(np.sqrt(np.mean(errs[m] ** 2, axis=1)).mean())
        ax.set_title(
            f"{MODEL_LABELS[m]}  (mean {mean_rmse:.3f} / peak {peak_rmse:.3f} m)",
            fontsize=9.3, pad=3.5, color=PALETTE[m] if m == "PhyCoD" else "#111111",
        )
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 1)
        ax.set_xticks([0, 2, 4, 6, 8, 10])
        if r_idx == 1:
            ax.set_xlabel("Time (s)")
        else:
            ax.set_xticklabels([])
        ax.set_yticks([0.0, 0.5, 1.0])
        if c_idx == 0:
            ax.set_ylabel(r"Norm. span $s/L$")
            if r_idx == 0:
                add_panel_label(ax, "c", dx=-0.18, dy=1.08)
        else:
            ax.set_yticklabels([])
        style_box_axes(ax, grid_axis="")
        hm_axes.append(ax)

    # Shared slim colorbar spanning both rows of Panel c
    fig.canvas.draw()
    pos_tr = hm_axes[2].get_position()
    pos_br = hm_axes[5].get_position()
    cax = fig.add_axes([pos_tr.x1 + 0.014, pos_br.y0, 0.013, pos_tr.y1 - pos_br.y0])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(r"$|u_X - u_{X,\mathrm{ref}}|$ (m, $\sqrt{\cdot}$ scale)", fontsize=9.3)
    cb.ax.tick_params(labelsize=8.9)

    # --- Panel d: Instantaneous 48-station full-span RMSE (X left, Y right) with single centered shared legend bar ---
    y_cols = np.arange(1, 288, 6)
    d_axes = []
    for j, (cols, lbl, ylim_max, yticks) in enumerate([
        (x_cols, "Full-span X RMSE (m)", 1.25, [0.00, 0.25, 0.50, 0.75, 1.00, 1.25]),
        (y_cols, "Full-span Y RMSE (m)", 0.25, [0.00, 0.05, 0.10, 0.15, 0.20, 0.25]),
    ]):
        ax = fig.add_subplot(gs_bot[0, j])
        eb_rmse = np.sqrt(np.mean((u_eb[:, cols] - u_ref[:, cols]) ** 2, axis=1))
        ax.plot(t, eb_rmse, color=PALETTE["EB"], ls=LINESTYLES["EB"], lw=1.0, alpha=0.72, label="EB baseline", zorder=2)
        for m in ["RL", "DeepONet", "RT", "PhyCNN", "1D-FNO"]:
            rm = np.sqrt(np.mean((preds[m]["u_pred"][:, cols] - u_ref[:, cols]) ** 2, axis=1))
            ax.plot(t, rm, color=PALETTE[m], ls=LINESTYLES[m], lw=0.95, alpha=0.70, label=MODEL_LABELS[m], zorder=3)
        phy_rm = np.sqrt(np.mean((preds["PhyCoD"]["u_pred"][:, cols] - u_ref[:, cols]) ** 2, axis=1))
        ax.plot(t, phy_rm, color=PALETTE["PhyCoD"], ls="-", lw=1.65, label="PhyCoD", zorder=5)
        ax.set_xlim(0, 10)
        ax.set_ylim(0, ylim_max)
        ax.set_yticks(yticks)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel(lbl)
        style_box_axes(ax, grid_axis="both")
        d_axes.append(ax)

    # Single centered 7-column shared legend bar above Panel d
    handles_d, labels_d = d_axes[0].get_legend_handles_labels()
    # Reorder to match unified causal-first order: PhyCoD, PhyCNN, RT, DeepONet, RL, 1D-FNO*, EB
    order_d = [6, 4, 3, 2, 1, 5, 0]
    d_axes[0].legend(
        [handles_d[k] for k in order_d], [labels_d[k] for k in order_d],
        loc="lower center", bbox_to_anchor=(1.12, 1.04), ncol=7,
        frameon=True, facecolor="white", framealpha=0.95,
        edgecolor="#CCCCCC", handlelength=1.5, columnspacing=0.95, borderpad=0.28, fontsize=8.8,
    )
    add_panel_label(d_axes[0], "d", dx=-0.12, dy=1.10)

    save_fig_pair(fig, FIG_MAIN, "Fig02_main31_kinematics_spanwise")


# =========================================================================
# MAIN FIG. 3: 20-s Extended-Duration Generalization (6 models)
# =========================================================================
def build_fig3():
    apply_nc_rcparams()
    df_seed = pd.read_csv(OUT_P2 / "six_model_by_seed.csv")
    df_c = df_seed[df_seed["split"] == "continuation20s_10_20s"]

    # Load all 5 continuation cases across 3 seeds for 1-s sliding windows
    sweep_cases = ["highamp_20261116_01", "highamp_20261116_02", "highamp_20261116_10"]
    rand_cases = ["rand_nominal_high_0172_burst_fullspan_linear", "rand_nominal_high_0180_burst_fullspan_linear"]
    win_centers = np.arange(0.5, 20.0, 1.0)
    win_slices = [slice(i * 100, (i + 1) * 100 + 1) for i in range(20)]

    def group_window_curves(case_list):
        means, per_case = {}, {}
        for m in MODELS_6:
            vals = np.zeros((len(SEEDS), len(case_list), 20), dtype=float)
            for si, seed in enumerate(SEEDS):
                for ci, cname in enumerate(case_list):
                    d = load_nrel_prediction("continuation20s", m, seed, cname)
                    for wi, sl in enumerate(win_slices):
                        vals[si, ci, wi] = calc_window_sxy(d["u_pred"], d["u_ref"], d["u_eb"], sl)
            means[m] = vals.mean(axis=(0, 1))
            per_case[m] = vals.mean(axis=0)  # (n_cases, 20): 3-seed average per individual case
        return means, per_case

    sw_win, sw_cases_win = group_window_curves(sweep_cases)
    rd_win, rd_cases_win = group_window_curves(rand_cases)

    # Shared sweep case histories (seed 20240517)
    rep_case = "highamp_20261116_02"
    rep_d = {m: load_nrel_prediction("continuation20s", m, REP_SEED, rep_case) for m in MODELS_6}
    t20 = rep_d["PhyCoD"]["time"]
    u_ref = rep_d["PhyCoD"]["u_ref"]
    u_eb = rep_d["PhyCoD"]["u_eb"]

    fig = plt.figure(figsize=(10.6, 8.8))
    gs = GridSpec(3, 2, figure=fig, height_ratios=[1.05, 0.98, 1.05], hspace=0.52, wspace=0.26)

    # --- Panel a: 0-20 s Tip X (left) & Tip Y (right) histories (ALL 6 models + Ref + EB!) ---
    a_axes = []
    for j, (col, ylabel, title_s, ylims) in enumerate([
        (-6, "Tip flapwise X (m)", "Tip flapwise trajectory (0–20 s)", (-11.8, 12.2)),
        (-5, "Tip edgewise Y (m)", "Tip edgewise trajectory (0–20 s)", (-1.70, 1.55)),
    ]):
        ax = fig.add_subplot(gs[0, j])
        ax.axvspan(0, 10, color="#EEF4FA", zorder=0)
        ax.axvspan(10, 20, color="#FEFBF6", zorder=0)
        ax.axvline(10.0, color="#475569", ls="--", lw=1.05, zorder=1)
        ax.plot(t20, u_eb[:, col], color=PALETTE["EB"], ls=LINESTYLES["EB"], lw=0.90, alpha=0.62, label="EB", zorder=2)
        for m in ["RL", "DeepONet", "RT", "PhyCNN", "1D-FNO"]:
            ax.plot(t20, rep_d[m]["u_pred"][:, col], color=PALETTE[m], ls=LINESTYLES[m], lw=0.88, alpha=0.68, label=MODEL_LABELS[m], zorder=3)
        ax.plot(t20, rep_d["PhyCoD"]["u_pred"][:, col], color=PALETTE["PhyCoD"], ls="-", lw=1.70, label="PhyCoD", zorder=4)
        ax.plot(t20, u_ref[:, col], color=PALETTE["Ref"], ls="-", lw=1.20, label="Ref. (BeamDyn)", zorder=6)
        ax.set_xlim(0, 20)
        ax.set_ylim(*ylims)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel(ylabel)
        ax.set_title(title_s, pad=27)
        ax.text(5.0, 0.96, "0–10 s (training window)", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=8.5, fontweight="bold", color="#245580")
        ax.text(15.0, 0.96, "10–20 s (post-horizon)", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=8.5, fontweight="bold", color="#8C4A19")
        style_box_axes(ax, grid_axis="both")
        a_axes.append(ax)

    ha, la = a_axes[0].get_legend_handles_labels()
    oa = [7, 6, 4, 3, 2, 1, 5, 0]  # Ref, PhyCoD, PhyCNN, RT, DeepONet, RL, 1D-FNO*, EB
    a_axes[0].legend(
        [ha[k] for k in oa], [la[k] for k in oa],
        loc="lower center", bbox_to_anchor=(1.13, 1.02), ncol=8,
        frameon=True, facecolor="white", framealpha=0.95,
        edgecolor="#CCCCCC", handlelength=1.35, columnspacing=0.75, borderpad=0.24, fontsize=8.4,
    )
    add_panel_label(a_axes[0], "a", dx=-0.12, dy=1.14)

    # --- Panel b: 1-s sliding window S_XY (Sweep left, Random right; clean mean curves) ---
    sw_peak = max(float(v.max()) for v in sw_win.values())
    sw_ymax = max(2.0, np.ceil((sw_peak + 0.20) * 5.0) / 5.0)
    b_axes = []
    for j, (curves, title_s, ymax) in enumerate([
        (sw_win, "1-s window error: frequency sweeps (n = 3 cases)", sw_ymax),
        (rd_win, "1-s window error: random/nonstationary (n = 2 cases)", 1.38),
    ]):
        ax = fig.add_subplot(gs[1, j])
        ax.axvspan(0, 10, color="#EEF4FA", zorder=0)
        ax.axvspan(10, 20, color="#FEFBF6", zorder=0)
        ax.axvline(10.0, color="#475569", ls="--", lw=1.05, zorder=1)
        ax.axhline(1.0, color=PALETTE["EB"], ls=LINESTYLES["EB"], lw=1.1, label="EB baseline", zorder=1)
        for m in ["1D-FNO", "RL", "DeepONet", "RT", "PhyCNN"]:
            lw = 1.45 if m == "1D-FNO" else 1.10
            ax.plot(win_centers, curves[m], color=PALETTE[m], ls=LINESTYLES[m], lw=lw,
                    alpha=0.88, label=MODEL_LABELS[m], zorder=3)
        ax.plot(win_centers, curves["PhyCoD"], color=PALETTE["PhyCoD"], ls="-", lw=1.80,
                label="PhyCoD", zorder=5)
        ax.set_xlim(0, 20)
        ax.set_ylim(0, ymax)
        ax.set_xlabel("Window center time (s)")
        ax.set_ylabel(r"Window $S_{XY}$")
        ax.set_title(title_s, pad=27)
        style_box_axes(ax, grid_axis="both")
        if j == 0:
            ax.annotate(
                "1D-FNO* FFT-grid collapse\n(post-10s mean 0.963)",
                xy=(2.5, curves["1D-FNO"][2]), xytext=(5.6, sw_ymax * 0.78),
                fontsize=8.3, fontweight="bold", color=PALETTE["1D-FNO"],
                arrowprops=dict(arrowstyle="->", color=PALETTE["1D-FNO"], lw=0.90, connectionstyle="arc3,rad=-0.10"),
                bbox=dict(boxstyle="round,pad=0.18", fc="#FAF4FF", ec=PALETTE["1D-FNO"], lw=0.6),
                zorder=6,
            )
        b_axes.append(ax)

    hb, lb = b_axes[0].get_legend_handles_labels()
    # Order: PhyCoD, PhyCNN, RT, DeepONet, RL, 1D-FNO*, EB baseline (consistent causal-first order!)
    ob = [6, 5, 4, 3, 2, 1, 0]
    b_axes[0].legend(
        [hb[k] for k in ob], [lb[k] for k in ob],
        loc="lower center", bbox_to_anchor=(1.13, 1.02), ncol=7,
        frameon=True, facecolor="white", framealpha=0.95,
        edgecolor="#CCCCCC", handlelength=1.5, columnspacing=0.95, borderpad=0.25, fontsize=8.7,
    )
    add_panel_label(b_axes[0], "b", dx=-0.12, dy=1.14)

    # --- Panel c: Post-horizon (10-20 s) 6-model u, v, a bar chart (full bottom row) ---
    ax_c = fig.add_subplot(gs[2, :])
    metrics = [
        ("u_S_X", "Flapwise\n" + r"$u_X$ ($S_X$)"),
        ("u_S_Y", "Edgewise\n" + r"$u_Y$ ($S_Y$)"),
        ("u_S_XY", "Combined\n" + r"$\mathbf{u}$ ($S_{XY}$)"),
        ("v_S_XY", "Velocity\n" + r"$\mathbf{v}$ ($S_{XY}$)"),
        ("a_S_XY", "Acceleration\n" + r"$\mathbf{a}$ ($S_{XY}$)"),
    ]
    xg = np.arange(len(metrics))
    w = 0.125
    offs = (np.arange(len(MODELS_6)) - (len(MODELS_6) - 1) / 2.0) * w
    for i, m in enumerate(MODELS_6):
        sub = df_c[df_c["model"] == m]
        means = [sub[c].mean() for c, _ in metrics]
        stds = [sub[c].std(ddof=1) for c, _ in metrics]
        hatch = "//" if m == "1D-FNO" else None
        ax_c.bar(xg + offs[i], means, width=w * 0.90, color=PALETTE[m], edgecolor="#1F1F1F",
                 linewidth=0.55, alpha=0.90, hatch=hatch, label=MODEL_LABELS[m], zorder=3)
        ax_c.errorbar(xg + offs[i], means, yerr=stds, fmt="none", ecolor="#111111",
                      elinewidth=0.85, capsize=2.0, capthick=0.75, zorder=5)
        for j, (c, _) in enumerate(metrics):
            vals = sub[c].values
            jit = np.linspace(-w * 0.14, w * 0.14, len(vals))
            ax_c.scatter(xg[j] + offs[i] + jit, vals, s=5.2, facecolors="white",
                         edgecolors="#222222", linewidths=0.45, alpha=0.92, zorder=4)

    ax_c.axhline(1.0, color=PALETTE["EB"], ls="--", lw=1.1, zorder=2)
    ax_c.text(
        2.50, 1.32, "EB = 1.0", color=PALETTE["EB"], fontsize=8.9, fontweight="bold",
        ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85), zorder=6,
    )
    ax_c.set_yscale("log")
    ax_c.set_ylim(0.20, 300)
    ax_c.set_xticks(xg)
    ax_c.set_xticklabels([lbl for _, lbl in metrics])
    ax_c.set_ylabel("Post-horizon (10–20 s) MSE ratio (log)")
    ax_c.set_title("Post-horizon 10–20 s summary across all 5 continuation cases (3 seeds)")
    style_box_axes(ax_c, grid_axis="y")
    ax_c.legend(handles=make_bar_legend_handles(), loc="upper left", ncol=6, frameon=True, facecolor="white", framealpha=0.92,
                edgecolor="#CCCCCC", handlelength=1.45, columnspacing=0.9, borderpad=0.3, fontsize=8.9)
    add_panel_label(ax_c, "c", dx=-0.075, dy=1.08)

    save_fig_pair(fig, FIG_MAIN, "Fig03_extended_duration_6models")


# =========================================================================
# MAIN FIG. 4: Zero-Shot Turbulent Aerodynamic Inflow (6 models, IEC A)
# =========================================================================
def build_fig4():
    apply_nc_rcparams()
    df_w = pd.read_csv(OUT_P2 / "six_model_aero_by_wind.csv")
    df_seed = pd.read_csv(OUT_P2 / "six_model_by_seed.csv")
    df_a = df_seed[df_seed["split"] == "engineering9_A"]

    # Order: 5 strictly causal models first, separated by dashed line from non-causal 1D-FNO*
    row_order = MODELS_CAUSAL_FIRST  # ["PhyCoD", "RT", "PhyCNN", "DeepONet", "RL", "1D-FNO"]
    winds = [8.0, 11.4, 16.0]

    fig = plt.figure(figsize=(10.6, 8.2))
    gs_outer = GridSpec(2, 1, figure=fig, height_ratios=[1.12, 1.05], hspace=0.46)
    gs_top = gs_outer[0].subgridspec(1, 3, wspace=0.14)
    gs_bot = gs_outer[1].subgridspec(1, 2, wspace=0.25)

    # --- Panel a: 3 shared-colorscale heatmaps (S_X, S_Y, S_XY) ---
    norm = TwoSlopeNorm(vmin=0.20, vcenter=1.0, vmax=3.65)
    cmap = plt.get_cmap("RdBu_r")
    hm_axes = []
    for k, (col, title_s) in enumerate([("u_S_X_mean", r"Flapwise $S_X$"),
                                        ("u_S_Y_mean", r"Edgewise $S_Y$"),
                                        ("u_S_XY_mean", r"Combined $S_{XY}$")]):
        ax = fig.add_subplot(gs_top[0, k])
        mat = np.zeros((len(row_order), len(winds)), float)
        for r_i, m in enumerate(row_order):
            for c_i, wv in enumerate(winds):
                mat[r_i, c_i] = float(df_w[(df_w["model"] == m) & (df_w["wind_mps"] == wv)][col].iloc[0])
        im = ax.imshow(mat, cmap=cmap, norm=norm, aspect="auto")
        # Uniform bolding rule across ALL rows: bold strictly iff val < 1.0 (beats EB)
        for r_i in range(len(row_order)):
            for c_i in range(len(winds)):
                val = mat[r_i, c_i]
                txt_col = "white" if (val < 0.48 or val > 2.35) else "#111111"
                fw = "bold" if (val < 1.0) else "normal"
                ax.text(c_i, r_i, f"{val:.3f}", ha="center", va="center", color=txt_col, fontsize=9.3, fontweight=fw)
        # Clear separator between strictly causal (rows 0-4) and non-causal 1D-FNO* (row 5)
        ax.axhline(4.5, color="#111111", linestyle="--", linewidth=1.35)
        ax.set_xticks(range(len(winds)))
        ax.set_xticklabels(["8.0", "11.4", "16.0"])
        ax.set_xlabel("Mean wind speed (m/s)")
        ax.set_yticks(range(len(row_order)))
        if k == 0:
            y_lbls = [MODEL_LABELS[m] if m != "1D-FNO" else "1D-FNO*\n(non-causal)" for m in row_order]
            ax.set_yticklabels(y_lbls)
            ax.get_yticklabels()[0].set_fontweight("bold")
            ax.get_yticklabels()[0].set_color(PALETTE["PhyCoD"])
            ax.get_yticklabels()[5].set_color(PALETTE["1D-FNO"])
            add_panel_label(ax, "a", dx=-0.32, dy=1.06)
        else:
            ax.set_yticklabels([])
        ax.set_title(title_s)
        style_box_axes(ax, grid_axis="")
        ax.tick_params(top=False, right=False)
        hm_axes.append(ax)

    fig.canvas.draw()
    pos_r = hm_axes[-1].get_position()
    cax = fig.add_axes([pos_r.x1 + 0.012, pos_r.y0, 0.012, pos_r.height])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("MSE ratio (diverging, EB = 1.0)", fontsize=9.2)
    cb.set_ticks([0.3, 0.6, 1.0, 2.0, 3.0, 3.6])
    cb.ax.tick_params(labelsize=8.8)

    # --- Panel b: 9-case overall u, v, a with individual seed dots (left half of bottom row) ---
    ax_b = fig.add_subplot(gs_bot[0, 0])
    metrics = [("u_S_XY", "Displacement\n" + r"$\mathbf{u}$ ($S_{XY}$)"),
               ("v_S_XY", "Velocity\n" + r"$\mathbf{v}$ ($S_{XY}$)"),
               ("a_S_XY", "Acceleration\n" + r"$\mathbf{a}$ ($S_{XY}$)")]
    xg = np.arange(len(metrics))
    w = 0.125
    offs = (np.arange(len(row_order)) - (len(row_order) - 1) / 2.0) * w
    for i, m in enumerate(row_order):
        sub = df_a[df_a["model"] == m]
        means = [sub[c].mean() for c, _ in metrics]
        stds = [sub[c].std(ddof=1) for c, _ in metrics]
        hatch = "//" if m == "1D-FNO" else None
        ax_b.bar(xg + offs[i], means, width=w * 0.90, color=PALETTE[m], edgecolor="#1F1F1F",
                 linewidth=0.55, alpha=0.88, hatch=hatch, label=MODEL_LABELS[m], zorder=3)
        ax_b.errorbar(xg + offs[i], means, yerr=stds, fmt="none", ecolor="#111111",
                      elinewidth=0.85, capsize=2.0, capthick=0.75, zorder=5)
        for j, (c, _) in enumerate(metrics):
            vals = sub[c].values
            jit = np.linspace(-w * 0.14, w * 0.14, len(vals))
            ax_b.scatter(xg[j] + offs[i] + jit, vals, s=5.2, facecolors="white",
                         edgecolors="#222222", linewidths=0.45, alpha=0.92, zorder=4)

    ax_b.axhline(1.0, color=PALETTE["EB"], ls="--", lw=1.1, zorder=2)
    ax_b.text(
        1.52, 1.32, "EB = 1.0", color=PALETTE["EB"], fontsize=8.4, fontweight="bold",
        ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92), zorder=6,
    )
    ax_b.set_yscale("log")
    ax_b.set_ylim(0.28, 650)
    ax_b.set_xticks(xg)
    ax_b.set_xticklabels([lbl for _, lbl in metrics])
    ax_b.set_ylabel("9-case aero OOD MSE ratio (log)")
    ax_b.set_title("Overall aerodynamic OOD kinematics (3 seeds)")
    ax_b.annotate(
        "All 3 PhyCoD seeds < 1.0\n(0.41–0.92)",
        xy=(0 + offs[0], 0.98), xytext=(-0.38, 12.0),
        fontsize=8.4, fontweight="bold", color=PALETTE["PhyCoD"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["PhyCoD"], lw=0.85),
        bbox=dict(boxstyle="round,pad=0.18", fc="#F2F7FF", ec=PALETTE["PhyCoD"], lw=0.6),
    )
    style_box_axes(ax_b, grid_axis="y")
    ax_b.legend(loc="upper left", ncol=3, frameon=True, facecolor="white", framealpha=0.94,
                edgecolor="#CCCCCC", handlelength=1.2, columnspacing=0.7, borderpad=0.28, fontsize=8.5)
    add_panel_label(ax_b, "b", dx=-0.13, dy=1.06)

    # --- Panel c: Median 11.4 m/s aerodynamic tip X history (ALL 6 models + Ref + EB!) ---
    ax_c = fig.add_subplot(gs_bot[0, 1])
    rep_aero = "eng_U11p4_TIA_w02"
    ad = {m: load_nrel_prediction("engineering9_A", m, REP_SEED, rep_aero) for m in MODELS_6}
    ta = ad["PhyCoD"]["time"]
    ax_c.plot(ta, ad["PhyCoD"]["u_eb"][:, -6], color=PALETTE["EB"], ls=LINESTYLES["EB"], lw=0.95, alpha=0.65, label="EB", zorder=2)
    for m in ["1D-FNO", "RL", "DeepONet", "RT", "PhyCNN"]:
        ax_c.plot(ta, ad[m]["u_pred"][:, -6], color=PALETTE[m], ls=LINESTYLES[m], lw=0.92, alpha=0.70, label=MODEL_LABELS[m], zorder=3)
    ax_c.plot(ta, ad["PhyCoD"]["u_pred"][:, -6], color=PALETTE["PhyCoD"], ls="-", lw=1.75, label="PhyCoD", zorder=4)
    ax_c.plot(ta, ad["PhyCoD"]["u_ref"][:, -6], color=PALETTE["Ref"], ls="-", lw=1.25, label="Ref. (BeamDyn)", zorder=6)
    ax_c.set_xlim(0, 10)
    ax_c.set_ylim(-2.5, 14.8)
    ax_c.set_xlabel("Time (s)")
    ax_c.set_ylabel("Tip flapwise displacement X (m)")
    ax_c.set_title("Representative 11.4 m/s turbulent inflow", pad=32)
    style_box_axes(ax_c, grid_axis="both")
    hc, lc = ax_c.get_legend_handles_labels()
    # Order: Ref., PhyCoD, PhyCNN, RT, DeepONet, RL, 1D-FNO*, EB
    oc = [7, 6, 5, 4, 3, 2, 1, 0]
    ax_c.legend([hc[k] for k in oc], [lc[k] for k in oc],
                loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=4,
                frameon=True, facecolor="white", framealpha=0.95,
                edgecolor="#CCCCCC", handlelength=1.25, columnspacing=0.65, borderpad=0.22, fontsize=8.1)
    add_panel_label(ax_c, "c", dx=-0.12, dy=1.14)

    save_fig_pair(fig, FIG_MAIN, "Fig04_aerodynamic_transfer_6models")


if __name__ == "__main__":
    build_fig2()
    build_fig3()
    build_fig4()
