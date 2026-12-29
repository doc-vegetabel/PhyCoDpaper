"""Generate unified Nature Communications Main Figure 5 (Coordinate Ablation & Mechanism Attribution)."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_style import (
    ROOT, DATA_FROZEN, FIG_MAIN, REP_SEED, PALETTE,
    apply_nc_rcparams, style_box_axes, add_panel_label, save_fig_pair,
)


def _load_attribution_metrics() -> list[dict]:
    """Load verified mechanism-attribution attribution benchmarks on Main31 (full 0-10 s)."""
    p_attr = ROOT / "metrics" / "mechanism_attribution"

    # 1. 3-POD-RT (no Newmark integrator, 3 POD modes = 99.98% disp variance)
    df_pod = pd.read_csv(p_attr / "pod3_rt_and_summary" / "pod3_rt_master_summary.csv")
    r_pod = df_pod[df_pod["model"] == "pod3_rt"].iloc[0]

    # 2. Static-3Coord (global constant theta* inside Newmark)
    df_st = pd.read_csv(p_attr / "static_prefix_geometry" / "static_3coord_by_case.csv")
    df_st_m = df_st[df_st["split"] == "main31"]

    # 3. Prefix-Frozen 2.0 s (per-case frozen mean inside Newmark, full 0-10 s)
    df_pf = pd.read_csv(p_attr / "static_prefix_geometry" / "prefix_frozen_vs_dynamic.csv")
    pf_s = df_pf[df_pf["split"] == "main31_full"].groupby("seed").mean(numeric_only=True)

    # 4. Strict Force-Modal-NM (exact 1:1 parity inside Newmark, fixed 3-mode force basis)
    df_fm = pd.read_csv(p_attr / "force_modal_nm" / "strict_force_modal_by_seed.csv")

    # 5. Dynamic PhyCoD (full 0-10 s, native accel)
    phy_u = pf_s["dyn_u"].values
    phy_anat = pf_s["dyn_anat"].values

    return [
        {
            "label": "3-POD-RT\n(no solver)",
            "u_mean": float(r_pod["main31__u_S_XY_mean"]),
            "u_std": float(r_pod["main31__u_S_XY_std"]),
            "u_pts": None,
            "a_mean": float(r_pod["main31__a_nat_S_XY_mean"]),
            "a_std": float(r_pod["main31__a_nat_S_XY_std"]),
            "a_pts": None,
            "color": "#C25B4A",
            "hatch": "...",
        },
        {
            "label": "Static\n3-Coord",
            "u_mean": float(df_st_m["u_S_XY"].mean()),
            "u_std": 0.0,
            "u_pts": None,
            "a_mean": float(df_st_m["a_native_S_XY"].mean()),
            "a_std": 0.0,
            "a_pts": None,
            "color": "#94A3B8",
            "hatch": None,
        },
        {
            "label": "Prefix\nFrozen",
            "u_mean": float(pf_s["pref_u"].mean()),
            "u_std": float(pf_s["pref_u"].std(ddof=1)),
            "u_pts": pf_s["pref_u"].values,
            "a_mean": float(pf_s["pref_anat"].mean()),
            "a_std": float(pf_s["pref_anat"].std(ddof=1)),
            "a_pts": pf_s["pref_anat"].values,
            "color": "#6488AA",
            "hatch": None,
        },
        {
            "label": "Force-Modal\n(1:1 NM)",
            "u_mean": float(df_fm["main31__u_S_XY"].mean()),
            "u_std": float(df_fm["main31__u_S_XY"].std(ddof=1)),
            "u_pts": df_fm["main31__u_S_XY"].values,
            "a_mean": float(df_fm["main31__a_nat_fd_S_XY"].mean()),
            "a_std": float(df_fm["main31__a_nat_fd_S_XY"].std(ddof=1)),
            "a_pts": df_fm["main31__a_nat_fd_S_XY"].values,
            "color": "#D97706",
            "hatch": None,
        },
        {
            "label": "PhyCoD\n(dynamic " + r"$\mathbf{K}$" + ")",
            "u_mean": float(phy_u.mean()),
            "u_std": float(phy_u.std(ddof=1)),
            "u_pts": phy_u,
            "a_mean": float(phy_anat.mean()),
            "a_std": float(phy_anat.std(ddof=1)),
            "a_pts": phy_anat,
            "color": PALETTE["PhyCoD"],
            "hatch": None,
        },
    ]


def build_fig6():
    apply_nc_rcparams()
    df = pd.read_csv(ROOT / "metrics/nrel5mw_core/statistics/main31_seed_scores.csv")

    variants = ["alpha_x_only", "no_alpha_xy", "no_alpha_y", "phycod"]
    v_labels = {
        "alpha_x_only": r"$\alpha_x$ only",
        "no_alpha_xy": r"No-$\alpha_{xy}$",
        "no_alpha_y": r"No-$\alpha_y$",
        "phycod": "PhyCoD",
    }
    v_colors = {
        "alpha_x_only": "#94A3B8",
        "no_alpha_xy": "#5A8BB5",
        "no_alpha_y": "#1D9A8A",
        "phycod": PALETTE["PhyCoD"],
    }
    v_styles = {
        "alpha_x_only": (0, (2.4, 1.5)),
        "no_alpha_xy": (0, (4.8, 1.5, 1.2, 1.5)),
        "no_alpha_y": (0, (1.2, 1.3)),
        "phycod": "-",
    }

    # Load shared sweep case predictions (seed 20240517) from frozen archive
    case = "highamp_20261116_02"
    preds = {}
    for v in variants:
        d = np.load(ROOT / f"metrics/nrel5mw_core/main31/{v}/seed_{REP_SEED}/{case}_prediction.npz")
        preds[v] = {
            "time": np.asarray(d["time"], float),
            "u_pred": np.asarray(d["u_pred"], float),
            "u_ref": np.asarray(d["u_teacher"], float),
        }
    t = preds["phycod"]["time"]
    u_ref = preds["phycod"]["u_ref"]

    # Load 3-POD-RT per-seed points for panel d
    p_attr = ROOT / "metrics" / "mechanism_attribution"
    df_p2b_s = pd.read_csv(p_attr / "pod3_rt_and_summary" / "pod3_rt_by_seed.csv")
    pod_s = df_p2b_s[df_p2b_s["model"] == "pod3_rt"]
    attr_items = _load_attribution_metrics()
    attr_items[0]["u_pts"] = pod_s["main31__u_S_XY"].values
    attr_items[0]["a_pts"] = pod_s["main31__a_nat_S_XY"].values

    fig = plt.figure(figsize=(10.5, 10.2))
    gs_outer = GridSpec(3, 1, figure=fig, height_ratios=[0.96, 1.02, 1.12], hspace=0.52)
    gs_top = gs_outer[0].subgridspec(1, 3, wspace=0.25)
    gs_mid = gs_outer[1].subgridspec(1, 3, width_ratios=[1.0, 1.15, 1.15], wspace=0.27)
    gs_bot = gs_outer[2].subgridspec(1, 2, wspace=0.24)

    # --- Panel a: 3-column bar charts (S_X, S_Y, S_XY) ---
    xv = np.arange(len(variants))
    for k, (col, title_s) in enumerate([("S_X", r"Flapwise ($S_X$)"),
                                        ("S_Y", r"Edgewise ($S_Y$, % vs $\alpha_x$ only)"),
                                        ("S_XY", r"Combined ($S_{XY}$)")]):
        ax = fig.add_subplot(gs_top[0, k])
        base_m = df[df["model"] == "alpha_x_only"][col].mean()
        means, stds = [], []
        for i, v in enumerate(variants):
            vals = df[df["model"] == v][col].values
            mu, sd = float(vals.mean()), float(vals.std(ddof=1))
            means.append(mu); stds.append(sd)
            ax.bar(xv[i], mu, width=0.56, color=v_colors[v], edgecolor="#1F1F1F",
                   lw=0.65, alpha=0.92, zorder=3)
            ax.errorbar(xv[i], mu, yerr=sd, fmt="none", ecolor="#111111",
                        elinewidth=0.85, capsize=2.2, capthick=0.75, zorder=5)
            jit = np.linspace(-0.08, 0.08, len(vals))
            ax.scatter(xv[i] + jit, vals, s=5.2, fc="white", ec="#222222", lw=0.45, alpha=0.92, zorder=4)
            if col == "S_Y" and i > 0:
                pct = 100.0 * (mu - base_m) / base_m
                ax.text(xv[i], mu + sd + 0.022, f"{pct:.1f}%", ha="center", va="bottom",
                        fontsize=8.8, fontweight="bold", color=v_colors[v])
        if col == "S_XY":
            pct_xy = 100.0 * (means[-1] - base_m) / base_m
            ax.annotate(
                f"{pct_xy:.1f}%\nvs " + r"$\alpha_x$ only",
                xy=(3.0, means[-1] + stds[-1] + 0.02), xytext=(2.05, 0.45),
                ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=PALETTE["PhyCoD"],
                arrowprops=dict(arrowstyle="->", color=PALETTE["PhyCoD"], lw=0.95, connectionstyle="arc3,rad=-0.15"),
                bbox=dict(boxstyle="round,pad=0.18", fc="#F2F7FF", ec=PALETTE["PhyCoD"], lw=0.65),
                zorder=6,
            )
        ax.set_xticks(xv)
        ax.set_xticklabels([v_labels[v] for v in variants], rotation=16, ha="right")
        ax.get_xticklabels()[-1].set_fontweight("bold")
        ax.get_xticklabels()[-1].set_color(PALETTE["PhyCoD"])
        ax.set_ylim(0, 0.64)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6])
        if k == 0:
            ax.set_ylabel("Weighted MSE ratio (vs EB)")
            add_panel_label(ax, "a", dx=-0.22, dy=1.06)
        ax.set_title(title_s)
        style_box_axes(ax, grid_axis="y")

    # --- Panel b (Tip Y 0-10 s & 6.5-10 s zoom) & Panel c (Full-span Y RMSE) ---
    ax_b1 = fig.add_subplot(gs_mid[0, 0])
    ax_b2 = fig.add_subplot(gs_mid[0, 1])
    ax_c = fig.add_subplot(gs_mid[0, 2])

    for ax, xlims, ylims, yticks, title_s, show_box in [
        (ax_b1, (0.0, 10.0), (-1.65, 1.60), [-1.5, -0.75, 0.0, 0.75, 1.5], "Tip Y overview (0–10 s)", True),
        (ax_b2, (6.5, 10.0), (-1.22, 0.85), [-1.2, -0.6, 0.0, 0.6], "Late-cycle Y (6.5–10 s)", False),
    ]:
        for v in ["alpha_x_only", "no_alpha_xy", "no_alpha_y"]:
            ax.plot(t, preds[v]["u_pred"][:, -5], color=v_colors[v], ls=v_styles[v],
                    lw=1.10, alpha=0.88, label=v_labels[v], zorder=3)
        ax.plot(t, preds["phycod"]["u_pred"][:, -5], color=v_colors["phycod"], ls="-",
                lw=1.75, label="PhyCoD", zorder=4)
        ax.plot(t, u_ref[:, -5], color=PALETTE["Ref"], ls="-", lw=1.20, label="Ref. (BeamDyn)", zorder=6)
        if show_box:
            rect = Rectangle((6.5, -1.20), 3.5, 2.00, fill=False, edgecolor="#333333", lw=0.80, ls="-", zorder=6)
            ax.add_patch(rect)
        ax.set_xlim(*xlims)
        ax.set_ylim(*ylims)
        ax.set_yticks(yticks)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Tip edgewise Y (m)")
        ax.set_title(title_s, pad=28)
        style_box_axes(ax, grid_axis="both")

    y_cols = np.arange(1, 288, 6)
    for v in ["alpha_x_only", "no_alpha_xy", "no_alpha_y"]:
        rm = np.sqrt(np.mean((preds[v]["u_pred"][:, y_cols] - u_ref[:, y_cols]) ** 2, axis=1))
        ax_c.plot(t, rm, color=v_colors[v], ls=v_styles[v], lw=1.10, alpha=0.86, zorder=3)
    phy_rm = np.sqrt(np.mean((preds["phycod"]["u_pred"][:, y_cols] - u_ref[:, y_cols]) ** 2, axis=1))
    ax_c.plot(t, phy_rm, color=v_colors["phycod"], ls="-", lw=1.75, zorder=5)
    ax_c.set_xlim(0, 10)
    ax_c.set_ylim(0, 0.19)
    ax_c.set_yticks([0.0, 0.06, 0.12, 0.18])
    ax_c.set_xlabel("Time (s)")
    ax_c.set_ylabel("Full-span Y RMSE (m)")
    ax_c.set_title("Full-span Y error (48 stations)", pad=28)
    style_box_axes(ax_c, grid_axis="both")

    hb, lb = ax_b1.get_legend_handles_labels()
    ob = [4, 3, 2, 1, 0]
    ax_b2.legend(
        [hb[k] for k in ob], [lb[k] for k in ob],
        loc="lower center", bbox_to_anchor=(0.30, 1.02), ncol=5,
        frameon=True, facecolor="white", framealpha=0.95,
        edgecolor="#CCCCCC", handlelength=1.45, columnspacing=0.90, borderpad=0.22, fontsize=8.5,
    )
    add_panel_label(ax_b1, "b", dx=-0.22, dy=1.18)
    add_panel_label(ax_c, "c", dx=-0.18, dy=1.18)

    # --- Panel d: Mechanism Attribution on Main31 (Displacement & Native Acceleration) ---
    xa = np.arange(len(attr_items))
    ax_d1 = fig.add_subplot(gs_bot[0, 0])
    ax_d2 = fig.add_subplot(gs_bot[0, 1])

    # Subtle blue backdrop highlighting PhyCoD hero column
    for ax in (ax_d1, ax_d2):
        ax.axvspan(3.52, 4.48, color="#EDF4FF", alpha=0.95, zorder=0)
        ax.axhline(1.0, color=PALETTE["EB"], ls="--", lw=1.05, zorder=2)

    for i, item in enumerate(attr_items):
        # Left: Displacement u(S_XY) linear
        ax_d1.bar(xa[i], item["u_mean"], width=0.58, color=item["color"], edgecolor="#1F1F1F",
                  lw=0.65, alpha=0.92, hatch=item["hatch"], zorder=3)
        if item["u_std"] > 0:
            ax_d1.errorbar(xa[i], item["u_mean"], yerr=item["u_std"], fmt="none", ecolor="#111111",
                           elinewidth=0.85, capsize=2.2, capthick=0.75, zorder=5)
        if item["u_pts"] is not None:
            jit = np.linspace(-0.08, 0.08, len(item["u_pts"]))
            ax_d1.scatter(xa[i] + jit, item["u_pts"], s=5.2, fc="white", ec="#222222", lw=0.45, alpha=0.92, zorder=4)
        y_txt = item["u_mean"] + item["u_std"] + 0.025
        ax_d1.text(xa[i], y_txt, f"{item['u_mean']:.3f}", ha="center", va="bottom",
                   fontsize=8.6, fontweight="bold" if i == 4 else "normal",
                   color=PALETTE["PhyCoD"] if i == 4 else "#222222")

        # Right: Native acceleration a_nat(S_XY) log
        ax_d2.bar(xa[i], item["a_mean"], width=0.58, color=item["color"], edgecolor="#1F1F1F",
                  lw=0.65, alpha=0.92, hatch=item["hatch"], zorder=3)
        if item["a_std"] > 0:
            ax_d2.errorbar(xa[i], item["a_mean"], yerr=item["a_std"], fmt="none", ecolor="#111111",
                           elinewidth=0.85, capsize=2.2, capthick=0.75, zorder=5)
        if item["a_pts"] is not None:
            jit = np.linspace(-0.08, 0.08, len(item["a_pts"]))
            ax_d2.scatter(xa[i] + jit, item["a_pts"], s=5.2, fc="white", ec="#222222", lw=0.45, alpha=0.92, zorder=4)
        a_lbl = f"{item['a_mean']:.0f}" if item["a_mean"] >= 10 else f"{item['a_mean']:.3f}"
        y_atxt = (item["a_mean"] + item["a_std"]) * (1.22 if item["a_mean"] >= 10 else 1.18)
        ax_d2.text(xa[i], y_atxt, a_lbl, ha="center", va="bottom",
                   fontsize=8.6, fontweight="bold" if i == 4 else "normal",
                   color=PALETTE["PhyCoD"] if i == 4 else "#222222")

    ax_d1.text(4.44, 1.02, "EB = 1.0", color=PALETTE["EB"], fontsize=8.3, fontweight="bold",
               ha="right", va="bottom", bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88), zorder=6)
    ax_d1.annotate(
        "3.9× lower than Force-Modal\n(" + r"$p = 4.66\times 10^{-9}$" + ", 29/31 wins)",
        xy=(4.0, 0.28), xytext=(2.68, 0.88),
        ha="center", va="center", fontsize=8.2, fontweight="bold", color=PALETTE["PhyCoD"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["PhyCoD"], lw=0.95, connectionstyle="arc3,rad=-0.22"),
        bbox=dict(boxstyle="round,pad=0.20", fc="#F2F7FF", ec=PALETTE["PhyCoD"], lw=0.65),
        zorder=6,
    )
    ax_d1.set_xlim(-0.55, 4.55)
    ax_d1.set_ylim(0.0, 1.15)
    ax_d1.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_d1.set_xticks(xa)
    ax_d1.set_xticklabels([it["label"] for it in attr_items], fontsize=8.4)
    ax_d1.get_xticklabels()[-1].set_fontweight("bold")
    ax_d1.get_xticklabels()[-1].set_color(PALETTE["PhyCoD"])
    ax_d1.set_ylabel(r"Displacement $S_{XY}$ (Main31)")
    ax_d1.set_title("Mechanism attribution: displacement (n = 31 cases)")
    style_box_axes(ax_d1, grid_axis="y")
    add_panel_label(ax_d1, "d", dx=-0.13, dy=1.06)

    ax_d2.set_yscale("log")
    ax_d2.set_xlim(-0.55, 4.55)
    ax_d2.set_ylim(0.18, 1400)
    ax_d2.set_yticks([0.2, 0.5, 1.0, 10, 100, 1000])
    ax_d2.text(4.44, 1.18, "EB = 1.0", color=PALETTE["EB"], fontsize=8.3, fontweight="bold",
               ha="right", va="bottom", bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88), zorder=6)
    ax_d2.annotate(
        "Solver removes >200× spike;\nstiffness space cuts a further 41.5%",
        xy=(4.0, 0.82), xytext=(2.55, 62.0),
        ha="center", va="center", fontsize=8.2, fontweight="bold", color=PALETTE["PhyCoD"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["PhyCoD"], lw=0.95, connectionstyle="arc3,rad=0.14"),
        bbox=dict(boxstyle="round,pad=0.20", fc="#F2F7FF", ec=PALETTE["PhyCoD"], lw=0.65),
        zorder=6,
    )
    ax_d2.set_xticks(xa)
    ax_d2.set_xticklabels([it["label"] for it in attr_items], fontsize=8.4)
    ax_d2.get_xticklabels()[-1].set_fontweight("bold")
    ax_d2.get_xticklabels()[-1].set_color(PALETTE["PhyCoD"])
    ax_d2.set_ylabel(r"Native acceleration $S_{XY}$ (log)")
    ax_d2.set_title("Mechanism attribution: native acceleration (n = 31 cases)")
    style_box_axes(ax_d2, grid_axis="y")

    save_fig_pair(fig, FIG_MAIN, "Fig05_coordinate_ablation_unified")


if __name__ == "__main__":
    build_fig6()

