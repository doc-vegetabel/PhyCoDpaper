"""Main Fig. 8: 500-Case Engineering Load Evaluation & Critical Load-Case Screening.

Four-panel 2x2 Nature Communications publication figure (strictly the same 6 models + EB):
  a, Representative high-load screening case (scr_sweep_154, 4.5-10.0 s) dynamic root
     flapwise bending moment My(t) on symlog scale: native BeamDyn RootMyr, PhyCoD,
     EB baseline, and matched direct residual Transformer (RT).
  b, 500-case engineering load and fatigue accuracy across EB, PhyCoD, and all five
     direct comparators (log scale): root My RMSE (MN*m), extreme peak My error (%),
     and ASTM rainflow fatigue DEL error (%, m=10).
  c, Critical load-case screening recall curve for the Top-50 (10%) most extreme My
     cases out of 500 candidates vs. high-fidelity BeamDyn verification budget K.
  d, High-fidelity BeamDyn verification budget required for 100% zero-miss capture of
     the true Top-50 extreme My and Top-50 fatigue DEL cases (with ideal oracle K=50).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for _p in (Path(__file__).resolve().parent, ROOT / "scripts" / "benchmarks"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from plot_style import (
    FIG_MAIN,
    PALETTE,
    MODEL_LABELS,
    MODELS_6,
    SEEDS,
    apply_nc_rcparams,
    style_box_axes,
    add_panel_label,
    save_fig_pair,
    make_bar_legend_handles,
)

P7_DIR = ROOT / "metrics" / "engineering_screening_500"


def build_fig8_screening():
    apply_nc_rcparams()

    w = np.load(P7_DIR / "fig8a_representative_wave.npz")
    df_sum = pd.read_csv(P7_DIR / "screening500_summary_table.csv").set_index("model")
    df_cur = pd.read_csv(P7_DIR / "screening500_recall_curves.csv")
    df_pred = pd.read_csv(P7_DIR / "screening500_all_predictions_metrics.csv")
    df_truth = pd.read_csv(P7_DIR / "screening500_truth_and_eb.csv")

    fig = plt.figure(figsize=(9.8, 7.65))
    gs = GridSpec(2, 2, figure=fig, left=0.078, right=0.985, top=0.938, bottom=0.072, wspace=0.26, hspace=0.35)

    # =====================================================================
    # Panel a: Representative screening case dynamic root bending moment My(t)
    # =====================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    t = w["time"]
    mask = (t >= 4.5) & (t <= 10.0)
    tm = t[mask]

    rm_ref = w["rm_y_ref"][mask] / 1e6
    rm_eb = w["rm_y_eb"][mask] / 1e6
    rm_phy = w["rm_y_phy"][mask] / 1e6
    rm_rt = w["rm_y_rt"][mask] / 1e6

    linthresh = 35.0
    ax_a.axhspan(-linthresh, linthresh, color="#F4F7FA", alpha=0.85, zorder=0)
    ax_a.axhline(linthresh, color="#CBD5E1", ls=":", lw=0.75, zorder=1)
    ax_a.axhline(-linthresh, color="#CBD5E1", ls=":", lw=0.75, zorder=1)

    ax_a.plot(tm, rm_rt, color=PALETTE["RT"], lw=0.78, alpha=0.58, label="RT (peak 277 MN·m)", zorder=2)
    ax_a.plot(tm, rm_eb, color=PALETTE["EB"], ls="--", lw=1.35, alpha=0.95, label="EB baseline", zorder=3.5)
    ax_a.plot(tm, rm_ref, color=PALETTE["Ref"], ls="-", lw=1.80, label="Ref. (native RootMyr)", zorder=4)
    ax_a.plot(tm, rm_phy, color=PALETTE["PhyCoD"], ls="-", lw=1.60, label="PhyCoD", zorder=5)

    ax_a.set_yscale("symlog", linthresh=linthresh, linscale=1.35)
    ax_a.set_xlim(4.5, 10.0)
    ax_a.set_ylim(-420, 1280)
    ax_a.set_yticks([-300, -100, -30, 0, 30, 100, 300])
    ax_a.set_yticklabels(["−300", "−100", "−30", "0", "30", "100", "300"])
    ax_a.set_xlabel("Time $t$ (s)")
    ax_a.set_ylabel(r"Root flapwise moment $M_y$ (MN$\cdot$m, symlog)")
    ax_a.set_title("Dynamic root bending moment (representative case)")
    style_box_axes(ax_a, grid_axis="both")
    ax_a.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.96,
                edgecolor="#CCCCCC", fontsize=7.4, handlelength=1.60, columnspacing=0.95,
                borderpad=0.25, bbox_to_anchor=(0.50, 0.985))
    add_panel_label(ax_a, "a", dx=-0.14, dy=1.06)

    # =====================================================================
    # Panel b: 500-case engineering load & fatigue errors (strictly 7 models)
    # =====================================================================
    ax_b = fig.add_subplot(gs[0, 1])
    models_7 = ["EB"] + list(MODELS_6)
    metrics_b = [
        ("my_rmse_mnm", "Root $M_y$ RMSE\n(MN·m)"),
        ("my_max_rel_pct", "Peak $M_y$\nerror (%)"),
        ("del_rel_pct", "Fatigue DEL\nerror (%, $m=10$)"),
    ]
    xg = np.arange(len(metrics_b))
    w_bar = 0.112
    offs = (np.arange(len(models_7)) - (len(models_7) - 1) / 2.0) * w_bar

    for i, m in enumerate(models_7):
        means = [float(df_sum.loc[m, f"{mk}_mean"]) for mk, _ in metrics_b]
        stds = [float(df_sum.loc[m, f"{mk}_std"]) for mk, _ in metrics_b]
        hatch = "////" if m == "1D-FNO" else None
        fc = PALETTE[m]
        ax_b.bar(xg + offs[i], means, width=w_bar * 0.90, color=fc, edgecolor="#111111",
                 lw=0.50, alpha=0.90, hatch=hatch, zorder=3)
        if m != "EB":
            ax_b.errorbar(xg + offs[i], means, yerr=stds, fmt="none", ecolor="#111111",
                          lw=0.75, capsize=1.6, capthick=0.65, zorder=5)

    # Highlight PhyCoD values crisply above its bars (compact to avoid touching neighbors)
    phy_vals_b = [float(df_sum.loc["PhyCoD", f"{mk}_mean"]) for mk, _ in metrics_b]
    phy_stds_b = [float(df_sum.loc["PhyCoD", f"{mk}_std"]) for mk, _ in metrics_b]
    for j, (pv, ps) in enumerate(zip(phy_vals_b, phy_stds_b)):
        lbl_v = f"{pv:.2f}" if j == 0 else f"{pv:.1f}%"
        y_pos = (pv + ps) * 1.18
        ax_b.text(xg[j] + offs[1], y_pos, lbl_v, ha="center", va="bottom",
                  fontsize=6.5, fontweight="bold", color="#0A3A70",
                  bbox=dict(boxstyle="round,pad=0.04", fc="white", ec="none", alpha=0.85), zorder=8)

    ax_b.set_yscale("log")
    ax_b.set_ylim(0.8, 15000)
    ax_b.set_yticks([1, 10, 100, 1000])
    ax_b.set_yticklabels(["1", "10", "100", "1,000"])
    ax_b.set_xticks(xg)
    ax_b.set_xticklabels([ml for _, ml in metrics_b])
    ax_b.set_ylabel("500-case mean error (log scale)")
    ax_b.set_title("500-case engineering load & fatigue accuracy")
    style_box_axes(ax_b, grid_axis="y")

    leg_b = [Patch(facecolor=PALETTE["EB"], edgecolor="#111111", lw=0.55, label="EB")] + make_bar_legend_handles()
    ax_b.legend(handles=leg_b, loc="upper left", ncol=4, frameon=True, facecolor="white", framealpha=0.95,
                edgecolor="#CCCCCC", fontsize=7.1, handlelength=1.25, columnspacing=0.60, borderpad=0.24)
    add_panel_label(ax_b, "b", dx=-0.14, dy=1.06)

    # =====================================================================
    # Panel c: 500-case Top-50 Extreme My Screening Recall vs. Budget K
    # (Computed at EVERY integer K = 0..160 directly from exact case rankings)
    # =====================================================================
    ax_c = fig.add_subplot(gs[1, 0])
    top50_my = set(df_truth.nlargest(50, "truth_my_max_mnm")["case_id"].tolist())
    k_grid = np.arange(0, 161, dtype=int)

    # Ideal oracle curve: recall = min(K / 50, 1.0) * 100
    r_oracle = np.minimum(k_grid / 50.0, 1.0) * 100.0
    oracle_ls = (0, (2.4, 1.8))
    ax_c.plot(k_grid, r_oracle, color="#1E293B", ls=oracle_ls, lw=1.70, label="Ideal oracle", zorder=5.8)
    ax_c.axvline(50, color="#64748B", ls="--", lw=0.85, alpha=0.72, zorder=1.5)

    def _get_exact_curve(m_key: str):
        if m_key == "EB":
            ranked = df_truth.sort_values("eb_my_max_mnm", ascending=False)["case_id"].tolist()
            hits = np.concatenate(([0], np.cumsum([1 if c in top50_my else 0 for c in ranked[:160]])))
            rec = hits / 50.0 * 100.0
            return k_grid, rec, np.zeros_like(rec)
        sub_m = df_pred[df_pred["model"] == m_key]
        recs = []
        for _, g in sub_m.groupby("seed"):
            ranked = g.sort_values("my_max_mnm", ascending=False)["case_id"].tolist()
            hits = np.concatenate(([0], np.cumsum([1 if c in top50_my else 0 for c in ranked[:160]])))
            recs.append(hits / 50.0 * 100.0)
        arr = np.vstack(recs)
        return k_grid, arr.mean(axis=0), arr.std(axis=0, ddof=1)

    # Shaded envelope + individual thin exact-K curves for the 5 direct neural comparators
    raw_curves = []
    for m in ("PhyCNN", "RT", "DeepONet", "RL", "1D-FNO"):
        ks, ms, _ = _get_exact_curve(m)
        raw_curves.append(ms)
        ax_c.plot(ks, ms, color=PALETTE[m], ls="--" if m == "1D-FNO" else "-", lw=1.05, alpha=0.82, zorder=2.5)
    raw_arr = np.vstack(raw_curves)
    ax_c.fill_between(k_grid, raw_arr.min(axis=0), raw_arr.max(axis=0), color="#FCA5A5", alpha=0.14, zorder=1.8)

    # EB baseline (exact every integer K)
    ks_eb, ms_eb, _ = _get_exact_curve("EB")
    ax_c.plot(ks_eb, ms_eb, color=PALETTE["EB"], ls="--", lw=1.65, label="EB baseline (90.0%)", zorder=4)

    # PhyCoD hero curve with 3-seed band (exact every integer K)
    ks_p, ms_p, ss_p = _get_exact_curve("PhyCoD")
    k_all_100 = int(ks_p[np.where(ms_p >= 100.0 - 1e-12)[0][0]])
    mean_k100 = float(df_sum.loc["PhyCoD", "extreme_my__budget100_mean"])
    std_k100 = float(df_sum.loc["PhyCoD", "extreme_my__budget100_std"])
    ax_c.fill_between(ks_p, np.clip(ms_p - ss_p, 0, 100), np.clip(ms_p + ss_p, 0, 100),
                      color=PALETTE["PhyCoD"], alpha=0.18, zorder=4.5)
    marker_ks = [10, 20, 30, 40, 50, k_all_100, 100, 125]
    ax_c.plot(ks_p, ms_p, color=PALETTE["PhyCoD"], ls="-", lw=2.25, marker="o", ms=3.8,
              markevery=marker_ks, label="PhyCoD (94.7%)", zorder=5)

    # Exact annotation pointing strictly to the verified (k_all_100, 100%) vertex
    ax_c.annotate(f"All 3 seeds 100% at $K = {k_all_100}$\n(mean $K_{{100}} = {mean_k100:.0f} \\pm {std_k100:.0f}$)",
                  xy=(k_all_100, 100.0), xytext=(89, 82.0), ha="left", va="top",
                  fontsize=7.3, fontweight="bold", color="#0A3A70",
                  arrowprops=dict(arrowstyle="->", color="#0A3A70", lw=0.95, shrinkA=1, shrinkB=3),
                  bbox=dict(boxstyle="round,pad=0.16", fc="#EDF5FD", ec="#93C5FD", lw=0.65), zorder=7)
    ax_c.text(52.5, 42.0, "10% budget\n($K = 50$)", fontsize=7.3, color="#475569", ha="left", va="center")

    ax_c.set_xlim(0, 160)
    ax_c.set_ylim(0, 106)
    ax_c.set_xticks([0, 25, 50, 75, 100, 125, 150])
    ax_c.set_yticks([0, 20, 40, 60, 80, 100])
    ax_c.set_xlabel("High-fidelity BeamDyn verification budget $K$ (of 500 cases)")
    ax_c.set_ylabel("Recall of true Top-50 extreme $M_y$ (%)")
    ax_c.set_title("Critical load-case screening recall curve")
    style_box_axes(ax_c, grid_axis="both")

    leg_c = [
        Line2D([0], [0], color=PALETTE["PhyCoD"], lw=2.2, marker="o", ms=3.8, label="PhyCoD (94.7%)"),
        Line2D([0], [0], color=PALETTE["EB"], lw=1.65, ls="--", label="EB baseline (90.0%)"),
        Line2D([0], [0], color=PALETTE["RT"], lw=1.15, ls="-", alpha=0.85, label="5 direct NNs (68.0–79.3%)"),
        Line2D([0], [0], color="#1E293B", lw=1.65, ls=oracle_ls, label="Ideal oracle (100%)"),
    ]
    leg_obj_c = ax_c.legend(handles=leg_c, title="Recall at $K = 50$ (10% budget)",
                            title_fontsize=7.1, loc="lower right", frameon=True, facecolor="white",
                            framealpha=0.95, edgecolor="#CCCCCC", fontsize=7.2,
                            handlelength=1.65, borderpad=0.28)
    leg_obj_c.get_title().set_color("#334155")
    leg_obj_c.get_title().set_fontweight("bold")
    add_panel_label(ax_c, "c", dx=-0.14, dy=1.06)

    # =====================================================================
    # Panel d: Zero-miss (100% recall) BeamDyn verification budget for Top-50
    # =====================================================================
    ax_d = fig.add_subplot(gs[1, 1])
    tasks_d = [
        ("extreme_my__budget100", "Extreme root $M_y$\n(100% of Top-50)"),
        ("fatigue_del__budget100", "Fatigue DEL, $m=10$\n(100% of Top-50)"),
    ]
    xd = np.array([0.0, 1.16])
    wd = 0.104
    off_d = (np.arange(len(models_7)) - (len(models_7) - 1) / 2.0) * wd

    ax_d.axhline(50.0, color="#334155", ls=oracle_ls, lw=1.35, zorder=1.5)
    ax_d.text(0.58, 43.0, "Ideal oracle\n($K = 50$)", ha="center", va="top", fontsize=6.8,
              color="#334155", style="italic",
              bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.90), zorder=6)

    for i, m in enumerate(models_7):
        means = [float(df_sum.loc[m, f"{tk}_mean"]) for tk, _ in tasks_d]
        stds = [float(df_sum.loc[m, f"{tk}_std"]) for tk, _ in tasks_d]
        hatch = "////" if m == "1D-FNO" else None
        ax_d.bar(xd + off_d[i], means, width=wd * 0.88, color=PALETTE[m], edgecolor="#111111",
                 lw=0.50, alpha=0.90, hatch=hatch, zorder=3)
        if m != "EB":
            ax_d.errorbar(xd + off_d[i], means, yerr=stds, fmt="none", ecolor="#111111",
                          lw=0.75, capsize=1.5, capthick=0.65, zorder=5)

    # Annotate EB (cleanly inside bar) and PhyCoD (in open whitespace above EB+PhyCoD with crisp arrow)
    callout_y = [126.0, 118.0]
    for j, (tk, _) in enumerate(tasks_d):
        eb_v = float(df_sum.loc["EB", f"{tk}_mean"])
        ax_d.text(xd[j] + off_d[0], eb_v - 4.0, f"{eb_v:.0f}", ha="center", va="top",
                  fontsize=6.8, color="white", fontweight="bold", zorder=8)
        pv = float(df_sum.loc["PhyCoD", f"{tk}_mean"])
        ps = float(df_sum.loc["PhyCoD", f"{tk}_std"])
        saved = (1.0 - pv / 500.0) * 100.0
        x_phy = xd[j] + off_d[1]
        x_txt = xd[j] + (off_d[0] + off_d[1]) * 0.50
        ax_d.annotate(f"{pv:.0f} (−{saved:.0f}%)",
                      xy=(x_phy, pv + ps + 2.5), xytext=(x_txt, callout_y[j]),
                      ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#0A3A70",
                      arrowprops=dict(arrowstyle="->", color="#0A3A70", lw=0.90, shrinkA=1, shrinkB=2),
                      bbox=dict(boxstyle="round,pad=0.14", fc="#EDF5FD", ec="#93C5FD", lw=0.60), zorder=8)

    ax_d.set_xlim(-0.48, 1.64)
    ax_d.set_ylim(0, 226)
    ax_d.set_yticks([0, 50, 100, 150, 200])
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([tl for _, tl in tasks_d])
    ax_d.set_ylabel("BeamDyn runs for 100% Top-50 capture")
    ax_d.set_title("High-fidelity verification cost for zero-miss screening")
    style_box_axes(ax_d, grid_axis="y")
    ax_d.legend(handles=leg_b, loc="upper left", ncol=4, frameon=True, facecolor="white", framealpha=0.95,
                edgecolor="#CCCCCC", fontsize=7.0, handlelength=1.25, columnspacing=0.55, borderpad=0.24)
    add_panel_label(ax_d, "d", dx=-0.14, dy=1.06)

    save_fig_pair(fig, FIG_MAIN, "Fig08_engineering_decision_screening")
    print("Built Fig08_engineering_decision_screening successfully!")


if __name__ == "__main__":
    build_fig8_screening()
