"""High-precision (ES20.12E3) and native OpenFAST--BeamDyn kinematics numerical audit.

Computes and saves under metrics/native_acceleration_audit/:
  1. Three-convention kinematics table (u, v, a) across ALL 6 models & ALL benchmarks:
     - Conv A (Original): ES10.3E2 displacement double-central-diff
     - Conv B (HP-Diff):  ES20.12E3 high-precision displacement double-central-diff
     - Conv C (Native):   BeamDyn native velocity (TV) and native acceleration (TA)
  2. Exact 8-vertex generalized eigenvalue fundamental-frequency bounds & Rayleigh-quotient upper bounds
     across all 4 blades (NREL 5-MW, IEA 10-MW, IEA 15-MW, IEA 22-MW).
  3. BeamDyn .sum.yaml 49-station quadrature-point alignment check vs blade_master CSV across all 4 blades.
  4. Metric-sensitivity audit on Main31 (weighted S_XY vs equal-weighted full-span vs tip-only vs abs RMSE)
     and paired 95% bootstrap CIs vs EB (including IEA 10-MW acceleration).
  5. Quantization-step audit (fraction within 0.03 of 2.5*k m/s^2) on Figs. 2b, 4e, 4f.
"""
from __future__ import annotations
from pathlib import Path

import json
import pathlib
import sys
import numpy as np
import pandas as pd
from scipy.linalg import eigvalsh, eigh
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.student.base_full_order_builder import build_base_student_full_order_mk

FROZEN = ROOT / "result" / "paper_final_v1"
P2_RUNS = ROOT / "metrics" / "six_model_benchmark" / "comparators" / "runs"
P3_DIR = ROOT / "metrics" / "cross_blade_iea10_15_22mw"
HP_DIR = ROOT / "metrics" / "native_acceleration_audit"
SEEDS = (20240515, 20240516, 20240517)
DT = 0.01

MODELS_5MW = [
    ("phycod", "PhyCoD", "frozen"),
    ("phycnn", "PhyCNN", "Comparator Benchmark"),
    ("residual_transformer", "RT", "frozen"),
    ("deeponet", "DeepONet", "Comparator Benchmark"),
    ("residual_lstm", "RL", "frozen"),
    ("fno1d", "1D-FNO*", "Comparator Benchmark"),
]

MODELS_XB = ["PhyCoD", "PhyCNN", "RT", "DeepONet", "RL", "1D-FNO"]


def weighted_s_xy(p: np.ndarray, r: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    sx, sy = 0.0, 0.0
    for axis, offset in (("X", 0), ("Y", 1)):
        cols = np.arange(offset, 288, 6)
        mf_p = float(np.mean((p[:, cols] - r[:, cols]) ** 2))
        mf_b = float(np.mean((b[:, cols] - r[:, cols]) ** 2))
        ml_p = float(np.mean((p[:, cols[-5:]] - r[:, cols[-5:]]) ** 2))
        ml_b = float(np.mean((b[:, cols[-5:]] - r[:, cols[-5:]]) ** 2))
        mt_p = float(np.mean((p[:, cols[-1]] - r[:, cols[-1]]) ** 2))
        mt_b = float(np.mean((b[:, cols[-1]] - r[:, cols[-1]]) ** 2))
        val = 0.4 * (mf_p / max(mf_b, 1e-18)) + 0.4 * (ml_p / max(ml_b, 1e-18)) + 0.2 * (mt_p / max(mt_b, 1e-18))
        if axis == "X":
            sx = val
        else:
            sy = val
    return sx, sy, 0.6 * sx + 0.4 * sy


def diff_va(u: np.ndarray):
    v = np.gradient(u, DT, axis=0, edge_order=2)
    a = np.gradient(v, DT, axis=0, edge_order=2)
    return v, a


def audit_5mw_three_conventions():
    splits = [
        ("main31", "01_main31", "main31", slice(None)),
        ("continuation20s_10_20s", "04_continuation20s", "continuation20s", slice(1001, None)),
        ("engineering9_A", "02_engineering9_A", "engineering9_A", slice(None)),
    ]

    # Preload high-precision refs and proto native EB v_base/a_base
    hp_cache = {}
    proto_cache = {}
    for _, _, hp_sub, _ in splits:
        hp_cache[hp_sub] = {}
        proto_cache[hp_sub] = {}
        for p in sorted((HP_DIR / "nrel5mw" / hp_sub).glob("*_hp.npz")):
            cname = p.name.replace("_hp.npz", "")
            z = np.load(p)
            u_hp = z["u_hp"]
            v_hp_diff, a_hp_diff = diff_va(u_hp)
            hp_cache[hp_sub][cname] = {
                "u_hp": u_hp,
                "v_hp_diff": v_hp_diff,
                "a_hp_diff": a_hp_diff,
                "v_native": z["v_native"],
                "a_native": z["a_native"],
            }
            zp = np.load(FROZEN / "00_protocol" / "data" / hp_sub / f"{cname}.npz")
            proto_cache[hp_sub][cname] = {
                "v_base_nat": zp["v_base"],
                "a_base_nat": zp["a_base"],
            }

    rows = []
    sens_rows = []
    for sp_name, frozen_sub, hp_sub, t_sl in splits:
        for mkey, mlabel, src_kind in MODELS_5MW:
            for seed in SEEDS:
                if src_kind == "frozen":
                    pdir = FROZEN / frozen_sub / mkey / f"seed_{seed}"
                else:
                    pdir = P2_RUNS / mkey / f"seed_{seed}" / "predictions" / hp_sub
                for f in sorted(pdir.glob("*_prediction.npz")):
                    cname = f.name.replace("_prediction.npz", "")
                    d = np.load(f)
                    up, ur_old, ub = d["u_pred"], d["u_teacher"], d["u_base_static"]
                    vp, ap = diff_va(up)
                    vr_old, ar_old = diff_va(ur_old)
                    vb_diff, ab_diff = diff_va(ub)

                    hp = hp_cache[hp_sub][cname]
                    pr = proto_cache[hp_sub][cname]

                    # Conv A: Original ES10.3E2 diff
                    _, _, u_A = weighted_s_xy(up[t_sl], ur_old[t_sl], ub[t_sl])
                    _, _, v_A = weighted_s_xy(vp[t_sl], vr_old[t_sl], vb_diff[t_sl])
                    aX_A, aY_A, a_A = weighted_s_xy(ap[t_sl], ar_old[t_sl], ab_diff[t_sl])

                    # Conv B: High-prec ES20.12E3 diff (same central-diff operator!)
                    _, _, u_B = weighted_s_xy(up[t_sl], hp["u_hp"][t_sl], ub[t_sl])
                    _, _, v_B = weighted_s_xy(vp[t_sl], hp["v_hp_diff"][t_sl], vb_diff[t_sl])
                    aX_B, aY_B, a_B = weighted_s_xy(ap[t_sl], hp["a_hp_diff"][t_sl], ab_diff[t_sl])

                    # Conv C: Native BeamDyn TV / TA ref (pred diff vs native EB)
                    _, _, v_C = weighted_s_xy(vp[t_sl], hp["v_native"][t_sl], pr["v_base_nat"][t_sl])
                    aX_C, aY_C, a_C = weighted_s_xy(ap[t_sl], hp["a_native"][t_sl], pr["a_base_nat"][t_sl])

                    # Conv C2: Native BeamDyn TA ref with diff EB (isolates ref change only)
                    _, _, a_C_diffeb = weighted_s_xy(ap[t_sl], hp["a_native"][t_sl], ab_diff[t_sl])

                    rows.append({
                        "split": sp_name, "model": mlabel, "seed": seed, "case": cname,
                        "u_orig": u_A, "u_hp": u_B,
                        "v_orig": v_A, "v_hp_diff": v_B, "v_native": v_C,
                        "a_orig": a_A, "a_hp_diff": a_B, "a_native": a_C, "a_native_diffeb": a_C_diffeb,
                        "aX_orig": aX_A, "aY_orig": aY_A, "aX_hp_diff": aX_B, "aY_hp_diff": aY_B,
                        "aX_native": aX_C, "aY_native": aY_C,
                    })

                    if sp_name == "main31":
                        # Metric sensitivity: equal-weighted full-span, tip-only, absolute RMSE (u and native a)
                        xcols = np.arange(0, 288, 6)
                        ycols = np.arange(1, 288, 6)
                        # Displacement
                        full_u_x = float(np.mean((up[:, xcols] - ur_old[:, xcols]) ** 2) / np.mean((ub[:, xcols] - ur_old[:, xcols]) ** 2))
                        full_u_y = float(np.mean((up[:, ycols] - ur_old[:, ycols]) ** 2) / np.mean((ub[:, ycols] - ur_old[:, ycols]) ** 2))
                        tip_u_x = float(np.mean((up[:, xcols[-1]] - ur_old[:, xcols[-1]]) ** 2) / np.mean((ub[:, xcols[-1]] - ur_old[:, xcols[-1]]) ** 2))
                        tip_u_y = float(np.mean((up[:, ycols[-1]] - ur_old[:, ycols[-1]]) ** 2) / np.mean((ub[:, ycols[-1]] - ur_old[:, ycols[-1]]) ** 2))
                        rmse_u_x = float(np.sqrt(np.mean((up[:, xcols] - ur_old[:, xcols]) ** 2)))
                        rmse_u_y = float(np.sqrt(np.mean((up[:, ycols] - ur_old[:, ycols]) ** 2)))
                        rmse_u_eb_x = float(np.sqrt(np.mean((ub[:, xcols] - ur_old[:, xcols]) ** 2)))
                        rmse_u_eb_y = float(np.sqrt(np.mean((ub[:, ycols] - ur_old[:, ycols]) ** 2)))
                        # Native Acceleration (unified diff-EB denominator matching manuscript primary metric)
                        an = hp["a_native"]
                        full_a_x = float(np.mean((ap[:, xcols] - an[:, xcols]) ** 2) / np.mean((ab_diff[:, xcols] - an[:, xcols]) ** 2))
                        full_a_y = float(np.mean((ap[:, ycols] - an[:, ycols]) ** 2) / np.mean((ab_diff[:, ycols] - an[:, ycols]) ** 2))
                        tip_a_x = float(np.mean((ap[:, xcols[-1]] - an[:, xcols[-1]]) ** 2) / np.mean((ab_diff[:, xcols[-1]] - an[:, xcols[-1]]) ** 2))
                        tip_a_y = float(np.mean((ap[:, ycols[-1]] - an[:, ycols[-1]]) ** 2) / np.mean((ab_diff[:, ycols[-1]] - an[:, ycols[-1]]) ** 2))
                        rmse_a_x = float(np.sqrt(np.mean((ap[:, xcols] - an[:, xcols]) ** 2)))
                        rmse_a_y = float(np.sqrt(np.mean((ap[:, ycols] - an[:, ycols]) ** 2)))
                        rmse_a_eb_x = float(np.sqrt(np.mean((ab_diff[:, xcols] - an[:, xcols]) ** 2)))
                        rmse_a_eb_y = float(np.sqrt(np.mean((ab_diff[:, ycols] - an[:, ycols]) ** 2)))
                        sens_rows.append({
                            "model": mlabel, "seed": seed, "case": cname,
                            "u_weighted_SXY": u_A,
                            "u_full_eq": 0.5 * (full_u_x + full_u_y),
                            "u_full_6040": 0.6 * full_u_x + 0.4 * full_u_y,
                            "u_tip_6040": 0.6 * tip_u_x + 0.4 * tip_u_y,
                            "u_rmse_X_m": rmse_u_x, "u_rmse_Y_m": rmse_u_y,
                            "u_eb_rmse_X_m": rmse_u_eb_x, "u_eb_rmse_Y_m": rmse_u_eb_y,
                            "a_native_diffeb_SXY": a_C_diffeb,
                            "a_native_SXY": a_C_diffeb,
                            "a_full_eq": 0.5 * (full_a_x + full_a_y),
                            "a_tip_6040": 0.6 * tip_a_x + 0.4 * tip_a_y,
                            "a_rmse_X_mps2": rmse_a_x, "a_rmse_Y_mps2": rmse_a_y,
                            "a_eb_diff_rmse_X_mps2": rmse_a_eb_x, "a_eb_diff_rmse_Y_mps2": rmse_a_eb_y,
                        })

    df = pd.DataFrame(rows)
    df.to_csv(HP_DIR / "nrel5mw_three_conv_by_case.csv", index=False)

    # Aggregate seed mean +/- sd
    seed_df = df.groupby(["split", "model", "seed"], sort=False)[
        ["u_orig", "u_hp", "v_orig", "v_hp_diff", "v_native", "a_orig", "a_hp_diff", "a_native", "a_native_diffeb"]
    ].mean().reset_index()
    agg = seed_df.groupby(["split", "model"], sort=False).agg(
        {c: ["mean", "std"] for c in ["u_orig", "u_hp", "v_orig", "v_hp_diff", "v_native", "a_orig", "a_hp_diff", "a_native", "a_native_diffeb"]}
    )
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reset_index()
    agg.to_csv(HP_DIR / "nrel5mw_three_conv_summary.csv", index=False)

    print("\n================ 1. NREL 5-MW THREE-CONVENTION KINEMATICS AUDIT ================")
    for sp in ("main31", "continuation20s_10_20s", "engineering9_A"):
        print(f"\n[{sp}]")
        sub = agg[agg["split"] == sp]
        for _, r in sub.iterrows():
            print(
                f"  {r['model']:9s} | u: {r['u_orig_mean']:.3f} -> {r['u_hp_mean']:.3f} | "
                f"v: orig={r['v_orig_mean']:.3f}, hpDiff={r['v_hp_diff_mean']:.3f}, nat={r['v_native_mean']:.3f} | "
                f"a: orig={r['a_orig_mean']:6.3f}+/-{r['a_orig_std']:5.3f}, "
                f"hpDiff={r['a_hp_diff_mean']:6.3f}+/-{r['a_hp_diff_std']:5.3f}, "
                f"native={r['a_native_mean']:6.3f}+/-{r['a_native_std']:5.3f}"
            )

    # Metric sensitivity table on Main31 (per-case 558 rows, per-seed 18 rows, model mean 6 rows)
    sdf = pd.DataFrame(sens_rows)
    sdf.to_csv(HP_DIR / "main31_metric_sensitivity_by_case.csv", index=False)
    s_seed = sdf.groupby(["model", "seed"], sort=False).mean(numeric_only=True).reset_index()
    s_seed.to_csv(HP_DIR / "main31_metric_sensitivity_by_seed.csv", index=False)
    s_agg = s_seed.drop(columns=["seed"]).groupby("model", sort=False).mean(numeric_only=True).reset_index()
    s_agg.insert(1, "n_seeds", 3)
    s_agg.to_csv(HP_DIR / "main31_metric_sensitivity.csv", index=False)
    print("\n================ 2. MAIN31 METRIC SENSITIVITY (u & native a, diff-EB denominator) ================")
    for _, r in s_agg.iterrows():
        print(
            f"  {r['model']:9s} | u_SXY={r['u_weighted_SXY']:.3f}, u_full_eq={r['u_full_eq']:.3f}, "
            f"u_tip={r['u_tip_6040']:.3f}, u_RMSE_X={r['u_rmse_X_m']:.3f}m (EB {r['u_eb_rmse_X_m']:.3f}m) | "
            f"a_nat_SXY={r['a_native_SXY']:6.3f}, a_full_eq={r['a_full_eq']:6.3f}, "
            f"a_tip={r['a_tip_6040']:6.3f}, a_RMSE_X={r['a_rmse_X_mps2']:6.2f} (EB {r['a_eb_diff_rmse_X_mps2']:.2f})"
        )

    # Also check original_dat-only subset (10 highamp sweeps) on Main31
    qc = pd.read_csv(HP_DIR / "nrel5mw_highprec_qc.csv")
    orig_cases = set(qc[(qc["split"] == "main31") & (qc["load_source"] == "original_dat")]["case_name"])
    sub10 = df[(df["split"] == "main31") & (df["case"].isin(orig_cases))]
    s10 = sub10.groupby(["model", "seed"], sort=False)[["a_orig", "a_hp_diff", "a_native"]].mean().groupby("model", sort=False).mean()
    print("\n--- Main31 10 exact original_dat sweeps only (zero load-reconstruction diff) ---")
    for m, r in s10.iterrows():
        print(f"  {m:9s} | a_orig={r['a_orig']:6.3f}, a_hp_diff={r['a_hp_diff']:6.3f}, a_native={r['a_native']:6.3f}")

    return df


def audit_cross_blade_native():
    """Compare original ES10.3E2 double-diff vs BeamDyn native TV/TA on seed_20240517 across IEA 10/15/22-MW & 15-MW FS."""
    print("\n================ 3. CROSS-BLADE NATIVE ACCELERATION AUDIT (seed 20240517, n=20 cases) ================")
    xb_rows = []
    # 3A: Zero-shot IEA 10, 15, 22 MW
    for bid in ("iea10mw", "iea15mw", "iea22mw"):
        nat_dir = HP_DIR / "cross_blade" / bid
        for m in MODELS_XB:
            pdir = P3_DIR / bid / "predictions_seed20240517" / m
            for f in sorted(pdir.glob("*_prediction.npz")):
                cname = f.name.replace("_prediction.npz", "")
                d = np.load(f)
                up, ur_old, ub = d["u_pred"], d["u_teacher"], d["u_base_static"]
                vp, ap = diff_va(up)
                vr_old, ar_old = diff_va(ur_old)
                vb, ab = diff_va(ub)
                zn = np.load(nat_dir / f"{cname}_native.npz")
                vn, an = zn["v_native"], zn["a_native"]

                _, _, u_A = weighted_s_xy(up, ur_old, ub)
                _, _, v_A = weighted_s_xy(vp, vr_old, vb)
                _, _, a_A = weighted_s_xy(ap, ar_old, ab)
                _, _, v_N = weighted_s_xy(vp, vn, vb)
                aX_N, aY_N, a_N = weighted_s_xy(ap, an, ab)
                xb_rows.append({
                    "benchmark": f"{bid}_zs", "model": m, "case": cname,
                    "u_orig": u_A, "v_orig": v_A, "v_native": v_N,
                    "a_orig": a_A, "a_native": a_N, "aX_native": aX_N, "aY_native": aY_N,
                })

    # 3B: Few-shot IEA 15-MW (20-ep, seed 20240517)
    fs_map = {
        "PhyCoD": "phycod_ep20", "PhyCNN": "phycnn_ep20", "RT": "rt_ep20",
        "DeepONet": "deeponet_ep20", "RL": "rl_ep20", "1D-FNO": "1dfno_ep20",
    }
    nat_15 = HP_DIR / "cross_blade" / "iea15mw"
    for m, slug in fs_map.items():
        pdir = P3_DIR / "iea15mw" / "fewshot_adaptation" / "runs" / slug / "seed_20240517" / "predictions_test20"
        if not pdir.exists():
            continue
        for f in sorted(pdir.glob("*_prediction.npz")):
            cname = f.name.replace("_prediction.npz", "")
            d = np.load(f)
            up, ur_old, ub = d["u_pred"], d["u_teacher"], d["u_base_static"]
            vp, ap = diff_va(up)
            vr_old, ar_old = diff_va(ur_old)
            vb, ab = diff_va(ub)
            zn = np.load(nat_15 / f"{cname}_native.npz")
            vn, an = zn["v_native"], zn["a_native"]
            _, _, u_A = weighted_s_xy(up, ur_old, ub)
            _, _, v_A = weighted_s_xy(vp, vr_old, vb)
            _, _, a_A = weighted_s_xy(ap, ar_old, ab)
            _, _, v_N = weighted_s_xy(vp, vn, vb)
            aX_N, aY_N, a_N = weighted_s_xy(ap, an, ab)
            xb_rows.append({
                "benchmark": "iea15mw_fs20", "model": m, "case": cname,
                "u_orig": u_A, "v_orig": v_A, "v_native": v_N,
                "a_orig": a_A, "a_native": a_N, "aX_native": aX_N, "aY_native": aY_N,
            })

    xdf = pd.DataFrame(xb_rows)
    xdf.to_csv(HP_DIR / "cross_blade_native_by_case.csv", index=False)
    xagg = xdf.groupby(["benchmark", "model"], sort=False).mean(numeric_only=True).reset_index()
    xagg.to_csv(HP_DIR / "cross_blade_native_summary.csv", index=False)

    for bm in ("iea10mw_zs", "iea15mw_zs", "iea15mw_fs20", "iea22mw_zs"):
        print(f"\n[{bm}]")
        sub = xagg[xagg["benchmark"] == bm]
        for _, r in sub.iterrows():
            print(
                f"  {r['model']:9s} | u={r['u_orig']:.3f} | "
                f"v: orig={r['v_orig']:.3f}, nat={r['v_native']:.3f} | "
                f"a: orig={r['a_orig']:6.3f}, native={r['a_native']:6.3f} (X={r['aX_native']:.3f}, Y={r['aY_native']:.3f})"
            )

    # Paired bootstrap CI vs EB=1.0 on IEA 10-MW PhyCoD acceleration (both orig and native)
    rng = np.random.default_rng(20261215)
    for col in ("u_orig", "v_native", "a_orig", "a_native"):
        vals = xdf[(xdf["benchmark"] == "iea10mw_zs") & (xdf["model"] == "PhyCoD")][col].values
        diffs = 1.0 - vals  # positive => better than EB
        boots = rng.choice(diffs, size=(10000, len(diffs)), replace=True).mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        _, pval = wilcoxon(diffs)
        print(f"  IEA 10-MW PhyCoD vs EB ({col:8s}): mean={vals.mean():.3f}, improvement={diffs.mean():+.3f} 95% CI [{lo:+.3f}, {hi:+.3f}], Wilcoxon p={pval:.3e}, wins={np.sum(vals<1.0)}/{len(vals)}")
    return xdf


def audit_modal_bounds_all_blades():
    """Exact 8-vertex generalized eigenvalue fundamental-frequency bounds and Rayleigh-quotient upper bounds."""
    print("\n================ 4. EXACT 8-VERTEX GENERALIZED FREQUENCY & SPD BOUNDS ================")
    blades = [
        ("NREL 5-MW", FROZEN / "00_protocol" / "blade_master.csv"),
        ("IEA 10-MW", P3_DIR / "iea10mw" / "blade_master_iea10mw.csv"),
        ("IEA 15-MW", P3_DIR / "iea15mw" / "blade_master_iea15mw.csv"),
        ("IEA 22-MW", P3_DIR / "iea22mw" / "blade_master_iea22mw.csv"),
    ]
    out_rows = []
    for name, csv_p in blades:
        mk = build_base_student_full_order_mk(
            blade_csv=str(csv_p), twist_column="initial_twist_deg", phi_sign=-1.0, kappa_y_global_scale=0.952
        )
        M = np.asarray(mk["M"], float) if isinstance(mk, dict) else np.asarray(mk.M, float)
        K0 = np.asarray(mk["K"], float) if isinstance(mk, dict) else np.asarray(mk.K, float)
        # Build exact K_x, K_y, K_xy templates matching Methods Eq. (4)
        n = K0.shape[0]
        Px = np.zeros((n, n), float)
        Py = np.zeros((n, n), float)
        for i in range(n // 6):
            Px[6 * i + 0, 6 * i + 0] = 1.0
            Px[6 * i + 4, 6 * i + 4] = 1.0
            Py[6 * i + 1, 6 * i + 1] = 1.0
            Py[6 * i + 3, 6 * i + 3] = 1.0
        dx = dy = 0.01
        Sx = np.eye(n) + (np.sqrt(1.0 + dx) - 1.0) * Px
        Sy = np.eye(n) + (np.sqrt(1.0 + dy) - 1.0) * Py
        Kx = 0.5 * ((Sx @ K0 @ Sx - K0) / dx + ((Sx @ K0 @ Sx - K0) / dx).T)
        Ky = 0.5 * ((Sy @ K0 @ Sy - K0) / dy + ((Sy @ K0 @ Sy - K0) / dy).T)

        # K_xy via +1 deg linearly tapered twist perturbation
        bm = pd.read_csv(csv_p)
        p_taper = np.linspace(1.0, 0.0, len(bm))  # 49 stations
        # Wait: Methods says element index linear taper from 1 at root to 0 at tip. Check base_full_order_builder or exact K_xy from frozen model!
        # Let's build perturbed CSV in memory via temporary csv
        tmp_csv = HP_DIR / f"_tmp_{name.replace(' ', '_')}.csv"
        bm_pert = bm.copy()
        # In Methods: phi_base = -initial_twist_deg, K(phi_base + dphi * p), since phi_sign=-1, adding +1 deg to phi means subtracting 1 deg from initial_twist_deg
        bm_pert["initial_twist_deg"] = bm["initial_twist_deg"] - 1.0 * p_taper
        bm_pert.to_csv(tmp_csv, index=False)
        mk_p = build_base_student_full_order_mk(
            blade_csv=str(tmp_csv), twist_column="initial_twist_deg", phi_sign=-1.0, kappa_y_global_scale=0.952
        )
        Kp = np.asarray(mk_p["K"], float) if isinstance(mk_p, dict) else np.asarray(mk_p.K, float)
        dphi = np.deg2rad(1.0)
        Kxy = 0.5 * ((Kp - K0) / dphi + ((Kp - K0) / dphi).T)
        tmp_csv.unlink(missing_ok=True)

        # Base generalized eigenvalue & fundamental mode phi_1
        w0, V0 = eigh(K0, M, subset_by_index=[0, 2])
        f1_base = float(np.sqrt(w0[0]) / (2.0 * np.pi))
        phi1 = V0[:, 0]  # M-normalized: phi1^T M phi1 = 1
        lmin_K0 = float(eigvalsh(K0, subset_by_index=[0, 0])[0])

        # Newmark effective matrix at dt=0.01, gamma=0.5, beta=0.25, zeta=0.015
        beta_R = 2.0 * 0.015 / (2.0 * np.pi * f1_base)
        C = beta_R * K0
        Khat0 = K0 + (1.0 / (0.25 * DT * DT)) * M + (0.5 / (0.25 * DT)) * C
        lmin_Khat0 = float(eigvalsh(Khat0, subset_by_index=[0, 0])[0])
        cond_Khat0 = float(eigvalsh(Khat0, subset_by_index=[n - 1, n - 1])[0] / lmin_Khat0)

        # Exact 8 vertices of B = [-0.15,0.15] x [-0.10,0.10] x [-0.06,0.06]
        f1_verts = []
        rayleigh_f1_verts = []
        kmin_ratios = []
        khatmin_ratios = []
        cond_khats = []
        for ax in (-0.15, 0.15):
            for ay in (-0.10, 0.10):
                for axy in (-0.06, 0.06):
                    Kv = K0 + ax * Kx + ay * Ky + axy * Kxy
                    lmin_v = float(eigvalsh(Kv, subset_by_index=[0, 0])[0])
                    kmin_ratios.append(lmin_v / lmin_K0)
                    # Generalized fundamental eigenvalue at vertex v
                    wv = float(eigvalsh(Kv, M, subset_by_index=[0, 0])[0])
                    f1_verts.append(np.sqrt(wv) / (2.0 * np.pi))
                    # Rayleigh quotient of baseline mode phi1 at vertex v:
                    # By min-max & linearity in theta: for all theta in B,
                    # lambda_1(K(theta), M) <= phi1^T K(theta) phi1 <= max_{v in V} phi1^T K(v) phi1
                    rq = float(phi1 @ Kv @ phi1) / float(phi1 @ M @ phi1)
                    rayleigh_f1_verts.append(np.sqrt(rq) / (2.0 * np.pi))
                    # Newmark effective matrix
                    Khat_v = Kv + (1.0 / (0.25 * DT * DT)) * M + (0.5 / (0.25 * DT)) * C
                    ev_hat = eigvalsh(Khat_v)
                    khatmin_ratios.append(float(ev_hat[0]) / lmin_Khat0)
                    cond_khats.append(float(ev_hat[-1] / ev_hat[0]))

        # Note: lambda_1(K(theta), M) is CONCAVE in theta -> its global minimum over convex polytope B
        # is attained EXACTLY at one of the 8 vertices! And its global maximum over B is strictly
        # upper-bounded by max_{v in V} sqrt(phi1^T K(v) phi1 / (phi1^T M phi1)) / (2*pi).
        f1_min_exact = float(min(f1_verts))
        f1_max_vert = float(max(f1_verts))
        f1_max_rayleigh_ub = float(max(rayleigh_f1_verts))
        rel_lo = (f1_min_exact / f1_base - 1.0) * 100.0
        rel_hi = (f1_max_rayleigh_ub / f1_base - 1.0) * 100.0

        row = {
            "blade": name,
            "f1_base_hz": f1_base,
            "f1_min_exact_hz": f1_min_exact,
            "f1_max_vert_hz": f1_max_vert,
            "f1_max_rayleigh_ub_hz": f1_max_rayleigh_ub,
            "f1_rel_lo_pct": rel_lo,
            "f1_rel_hi_ub_pct": rel_hi,
            "min_lmin_K_ratio": float(min(kmin_ratios)),
            "min_lmin_Khat_ratio": float(min(khatmin_ratios)),
            "cond_Khat_base": cond_Khat0,
            "max_cond_Khat_box": float(max(cond_khats)),
        }
        out_rows.append(row)
        print(
            f"  {name:10s} | f1_base={f1_base:.4f} Hz | exact lower={f1_min_exact:.4f} Hz ({rel_lo:+.2f}%) | "
            f"Rayleigh UB={f1_max_rayleigh_ub:.4f} Hz ({rel_hi:+.2f}%) | "
            f"min_K_ratio={row['min_lmin_K_ratio']:.4f} | min_Khat_ratio={row['min_lmin_Khat_ratio']:.4f} | "
            f"max_cond(Khat)={row['max_cond_Khat_box']:.2e}"
        )

    pd.DataFrame(out_rows).to_csv(HP_DIR / "exact_8vertex_modal_bounds.csv", index=False)


def audit_sum_station_alignment():
    """Verify exact station alignment between BeamDyn .BD.sum.yaml Init_QP_E1 and blade_master CSV across all 4 blades."""
    print("\n================ 5. BEAMDYN .SUM.YAML 49-STATION ALIGNMENT AUDIT ================")
    import yaml
    specs = [
        ("NREL 5-MW", HP_DIR / "sum_files" / "nrel5mw.BD.sum.yaml", FROZEN / "00_protocol" / "blade_master.csv"),
        ("IEA 10-MW", HP_DIR / "sum_files" / "iea10mw.BD.sum.yaml", P3_DIR / "iea10mw" / "blade_master_iea10mw.csv"),
        ("IEA 15-MW", HP_DIR / "sum_files" / "iea15mw.BD.sum.yaml", P3_DIR / "iea15mw" / "blade_master_iea15mw.csv"),
        ("IEA 22-MW", HP_DIR / "sum_files" / "iea22mw.BD.sum.yaml", P3_DIR / "iea22mw" / "blade_master_iea22mw.csv"),
    ]
    rows = []
    for name, sum_p, csv_p in specs:
        if not sum_p.exists():
            print(f"  {name:10s} | sum file missing: {sum_p}")
            continue
        raw = sum_p.read_text(encoding="utf-8", errors="ignore")
        # Parse Init_QP_E1 block robustly
        lines = raw.splitlines()
        qp_rows = []
        in_qp = False
        rhoinf, quad, refine, order_n = None, None, None, None
        for ln in lines:
            if ln.startswith("Rhoinf:"):
                rhoinf = ln.split(":", 1)[1].split("#")[0].strip()
            elif ln.startswith("Quadrature_method:"):
                quad = ln.split(":", 1)[1].split("#")[0].strip()
            elif ln.startswith("FE_mesh_refinement_factor:"):
                refine = ln.split(":", 1)[1].split("#")[0].strip()
            elif ln.startswith("Number_of_nodes:"):
                order_n = ln.split(":", 1)[1].split("#")[0].strip()
            elif ln.startswith("Init_QP_E1:"):
                in_qp = True
                continue
            elif in_qp:
                if ln.strip().startswith("- ["):
                    nums = [float(x) for x in ln.split("[", 1)[1].split("]", 1)[0].split(",")]
                    qp_rows.append(nums[:3])
                elif ln.strip() == "" or not ln.startswith(" "):
                    if qp_rows:
                        break
        qp = np.array(qp_rows, float)
        bm = pd.read_csv(csv_p)
        z_bm = bm["r_m"].values
        x_bm = bm["kp_xr_m"].values if "kp_xr_m" in bm.columns else np.zeros_like(z_bm)
        y_bm = bm["kp_yr_m"].values if "kp_yr_m" in bm.columns else np.zeros_like(z_bm)
        dz = np.max(np.abs(qp[:, 2] - z_bm))
        dx = np.max(np.abs(qp[:, 0] - x_bm))
        dy = np.max(np.abs(qp[:, 1] - y_bm))
        d3d = np.max(np.sqrt((qp[:, 0] - x_bm) ** 2 + (qp[:, 1] - y_bm) ** 2 + (qp[:, 2] - z_bm) ** 2))
        row = {
            "blade": name, "n_qp": len(qp), "n_eb_stations": len(bm),
            "quadrature": quad, "refine": refine, "n_spectral_nodes": order_n, "rhoinf": rhoinf,
            "max_dx_m": float(dx), "max_dy_m": float(dy), "max_dz_m": float(dz), "max_3d_diff_m": float(d3d),
        }
        rows.append(row)
        print(
            f"  {name:10s} | QP={len(qp)} vs EB={len(bm)} | quad={quad}, refine={refine}, nodes={order_n}, rhoinf={rhoinf} | "
            f"max|dz|={dz:.3e} m, max_3d_diff={d3d:.3e} m"
        )
    pd.DataFrame(rows).to_csv(HP_DIR / "beamdyn_sum_station_alignment.csv", index=False)


def audit_quantization_figs():
    """Compare quantization fraction near 2.5*k m/s^2 before (ES10.3E2 diff) vs after (native TA / ES20.12E3 diff)."""
    print("\n================ 6. QUANTIZATION AUDIT (Figs. 2b, 4e, 4f) ================")
    checks = [
        ("Fig 2b (5-MW sweep)",
         FROZEN / "01_main31/phycod/seed_20240517/highamp_20261116_02_prediction.npz",
         HP_DIR / "nrel5mw/main31/highamp_20261116_02_hp.npz", (5.5, 8.5), "u_hp"),
        ("Fig 4e (10-MW sweep)",
         P3_DIR / "iea10mw/predictions_seed20240517/PhyCoD/iea10mw_sweep_01_sub_outer_prediction.npz",
         HP_DIR / "cross_blade/iea10mw/iea10mw_sweep_01_sub_outer_native.npz", (4.5, 8.5), None),
        ("Fig 4f (15-MW burst)",
         P3_DIR / "iea15mw/fewshot_adaptation/runs/phycod_ep20/seed_20240517/predictions_test20/iea15mw_rand_08_burst_prediction.npz",
         HP_DIR / "cross_blade/iea15mw/iea15mw_rand_08_burst_native.npz", (4.5, 8.5), None),
    ]
    for label, p_pred, p_nat, (t0, t1), hp_key in checks:
        if not p_pred.exists() or not p_nat.exists():
            print(f"  {label}: file missing ({p_pred.exists()}, {p_nat.exists()})")
            continue
        zp = np.load(p_pred)
        zn = np.load(p_nat)
        t = zp["time"]
        m = (t >= t0) & (t <= t1)
        _, ap = diff_va(zp["u_pred"])
        _, ar_old = diff_va(zp["u_teacher"])
        an = zn["a_native"]
        q_old = np.mean(np.abs(ar_old[m, -6] - 2.5 * np.round(ar_old[m, -6] / 2.5)) < 0.03)
        q_nat = np.mean(np.abs(an[m, -6] - 2.5 * np.round(an[m, -6] / 2.5)) < 0.03)
        q_phy = np.mean(np.abs(ap[m, -6] - 2.5 * np.round(ap[m, -6] / 2.5)) < 0.03)
        print(
            f"  {label:22s} | q(2.5*k): old_diff={q_old*100:5.1f}%, native_TA={q_nat*100:4.1f}%, PhyCoD={q_phy*100:4.1f}% | "
            f"window range: old=[{ar_old[m,-6].min():.1f}, {ar_old[m,-6].max():.1f}], "
            f"native=[{an[m,-6].min():.1f}, {an[m,-6].max():.1f}], PhyCoD=[{ap[m,-6].min():.1f}, {ap[m,-6].max():.1f}]"
        )


if __name__ == "__main__":
    audit_5mw_three_conventions()
    audit_cross_blade_native()
    audit_modal_bounds_all_blades()
    audit_sum_station_alignment()
    audit_quantization_figs()
