"""Sectional-Coupling Intervention: Full Controlled Sectional-Coupling Causal Intervention on IEA 15-MW.

Fixes blade geometry (49 stations, 4-m prebend, initial twist), 6x6 mass matrices, damping,
linear EB baseline matrices (K0, M0, C0, Kx, Ky, Kxy), and all 50 applied load time series
(24 train / 6 valid / 20 held-out test) identically, while varying ONLY the off-diagonal
entries of the 49-station 6x6 BeamDyn sectional stiffness matrices:
    K_sec(gamma) = diag(K_sec) + gamma * offdiag(K_sec),
across 5 symmetric levels: gamma in {-1.00, -0.50, 0.00, +0.50, +1.00}.

Tests three continuum-mechanics predictions directly on dynamic PhyCoD (3 seeds, 20-ep adaptation):
  1. Odd-symmetry sign reversal of alpha_xy(gamma) across gamma=0 (bending-bending cross-coupling).
  2. Even-symmetry quadratic Schur-complement softening of alpha_y(gamma) ~ -c * gamma^2.
  3. Near-invariance of alpha_x(gamma) to off-diagonal sectional coupling.

All outputs are stored exclusively under `metrics/sectional_coupling_intervention/five_gamma_damped/`.
Reference benchmark archives are treated as read-only.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, fields
import gc
import json
import os
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["TORCHDYNAMO_DISABLE"] = "1"
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "benchmarks"))
sys.path.insert(0, str(ROOT / "scripts" / "benchmarks"))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from run_cross_blade_suite import BD_EXE, OUT_P3
from src.teacher.beamdyn_teacher_adapter import (
    BeamDynTeacherCaseConfig, run_teacher_case_beamdyn, load_teacher_6dof_response, resample_response_to_time_grid,
)
from beamdyn_coupling_utils import write_modified_beamdyn_blade, write_modified_primary_and_driver

IEA15_DIR = OUT_P3 / "iea15mw"
FS15_DIR = IEA15_DIR / "fewshot_adaptation"
HP_CROSS_15 = ROOT / "metrics" / "native_acceleration_audit" / "cross_blade" / "iea15mw"
OUT_DIR = ROOT / "metrics" / "sectional_coupling_intervention" / "five_gamma_damped"
OUT_DIR.mkdir(parents=True, exist_ok=True)

GAMMAS = [
    ("gm1p00", -1.00),
    ("gm0p50", -0.50),
    ("g0p00", 0.00),
    ("gp0p50", 0.50),
    ("gp1p00", 1.00),
]
DT = 0.01


def extract_native_accel_from_out(out_path: Path, t_grid: np.ndarray) -> np.ndarray:
    """Parse native BeamDyn node translational accelerations TA{x,y,z}r from .out file.

    Raises AssertionError if any of the 144 translational acceleration channels is missing
    or all-zero, preventing silent zero-fill on underscore-formatted headers (N002_TAxr).
    """
    with out_path.open("r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()
    hdr_idx = None
    for idx, ln in enumerate(lines):
        if "Time" in ln and ("B1N002" in ln or "N002" in ln or "TDxr" in ln):
            hdr_idx = idx
            break
    assert hdr_idx is not None, f"Could not find header in {out_path}"
    cols = lines[hdr_idx].split()
    assert len(cols) == len(set(cols)), f"Duplicate column header detected in {out_path}"
    col_map = {c: i for i, c in enumerate(cols)}
    data = np.loadtxt(lines[hdr_idx + 2 :], dtype=np.float64)
    assert np.isfinite(data).all(), f"Non-finite values in BeamDyn output {out_path}"
    t_raw = data[:, col_map["Time"]]

    a_raw = np.zeros((data.shape[0], 288), dtype=np.float64)
    matched = 0
    for node_i in range(2, 50):
        slot = node_i - 2
        for dof_off, ch in ((0, "TAxr"), (1, "TAyr"), (2, "TAzr")):
            cand_names = (
                f"N{node_i:03d}_{ch}",
                f"B1N{node_i:03d}_{ch}",
                f"B1N{node_i:03d}{ch}",
                f"B1N{node_i:02d}{ch}",
                f"N{node_i:03d}{ch}",
            )
            hit = next((k for k in cand_names if k in col_map), None)
            assert hit is not None, f"Missing native acceleration channel node={node_i} ch={ch} in {out_path}; sample cols={cols[:12]}"
            col_vals = data[:, col_map[hit]]
            assert np.isfinite(col_vals).all(), f"Non-finite values in channel {hit} of {out_path}"
            assert float(np.max(np.abs(col_vals))) > 0.0, f"All-zero native acceleration column {hit} in {out_path}"
            a_raw[:, slot * 6 + dof_off] = col_vals
            matched += 1
    assert matched == 144, f"Expected 144 native acceleration channels, matched {matched} in {out_path}"
    assert float(np.max(np.abs(a_raw))) > 1e-3, f"Parsed near-zero native acceleration matrix from {out_path}"
    return resample_response_to_time_grid(t_raw, a_raw, t_grid)


def _run_bd_and_pack(job: tuple):
    tag, split, cname, bd_dir_str, load_p_str, base_npz_str, out_npz_str = job
    out_npz = Path(out_npz_str)
    if out_npz.exists():
        return tag, split, cname, "cached"
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    bd_out = out_npz.parent / f"bd_{cname}"
    bd_out.mkdir(parents=True, exist_ok=True)
    t_cfg = BeamDynTeacherCaseConfig(
        case_name=cname, teacher_exe=str(BD_EXE),
        template_inp=str(Path(bd_dir_str) / "bd_driver_dynamic_iea15mw.inp"),
        output_dir=str(bd_out), use_time_series_load=True,
        t_initial=0.0, t_final=10.0, dt=0.002,
        time_series_load_file=load_p_str, keep_temp_inp=False,
    )
    res = run_teacher_case_beamdyn(t_cfg)
    out_file = Path(res["out"]).resolve()
    t_grid = np.linspace(0.0, 10.0, 1001)
    t_t, u_raw, _ = load_teacher_6dof_response(out_path=out_file, node_start=2, node_end=49, demean=False)
    u_teacher = resample_response_to_time_grid(np.asarray(t_t, float), np.asarray(u_raw, float), t_grid)
    u_teacher = u_teacher - u_teacher[:1]
    a_native = extract_native_accel_from_out(out_file, t_grid)

    # Reuse exact linear EB baseline (u_base, v_base, a_base, F_raw) from original IEA 15-MW split!
    with np.load(base_npz_str) as db:
        u_base = np.asarray(db["u_base"], dtype=np.float64)
        v_base = np.asarray(db["v_base"], dtype=np.float64)
        a_base = np.asarray(db["a_base"], dtype=np.float64)
        F_raw = np.asarray(db["F_raw"], dtype=np.float64)

    np.savez_compressed(
        out_npz, time=t_grid, u_teacher=u_teacher, a_native=a_native,
        u_base=u_base, v_base=v_base, a_base=a_base, F_raw=F_raw,
    )
    # Clean large raw .out file after extracting both u_teacher & a_native to save disk space
    for p_rm in bd_out.glob("*"):
        try:
            p_rm.unlink()
        except OSError:
            pass
    try:
        bd_out.rmdir()
    except OSError:
        pass
    return tag, split, cname, "ok"


def ensure_all_gamma_datasets(workers: int = 6):
    src_bd = ROOT / "beamdyn_inputs" / "iea15mw"
    splits_meta = [
        ("train24", sorted((FS15_DIR / "cases_train24").glob("fs_train_*.npz")), FS15_DIR / "cases_train24"),
        ("valid6", sorted((FS15_DIR / "cases_valid6").glob("fs_valid_*.npz")), FS15_DIR / "cases_valid6"),
        ("test20", sorted((IEA15_DIR / "cases").glob("iea15mw_*.npz")), IEA15_DIR / "cases"),
    ]
    jobs = []
    for tag, gam in GAMMAS:
        if abs(gam - 1.0) < 1e-9:
            continue  # gamma=1.0 reuses original IEA 15-MW cases + High-Precision Kinematics native accelerations!
        gdir = OUT_DIR / tag
        bd_dir = gdir / "beamdyn"
        bd_dir.mkdir(parents=True, exist_ok=True)
        info = write_modified_beamdyn_blade(src_bd / "iea15mw_blade.inp", bd_dir / "iea15mw_blade.inp", gam)
        write_modified_primary_and_driver(src_bd, bd_dir, "iea15mw_blade.inp", zero_prebend=False)
        print(f"  [PREP] {tag} (gamma={gam:+.2f}): SPD min_eig/min_diag={info['min_eig_over_min_diag']:.4f}", flush=True)
        for sp_name, npz_list, dat_dir in splits_meta:
            for base_npz in npz_list:
                cname = base_npz.stem
                load_p = dat_dir / f"{cname}.dat"
                assert load_p.exists(), f"Missing load file: {load_p}"
                out_npz = gdir / f"cases_{sp_name}" / f"{cname}.npz"
                jobs.append((tag, sp_name, cname, str(bd_dir), str(load_p), str(base_npz), str(out_npz)))

    pending = [j for j in jobs if not Path(j[6]).exists()]
    print(f"Total intervention BeamDyn cases: {len(jobs)} | already cached: {len(jobs)-len(pending)} | pending: {len(pending)}", flush=True)
    if pending:
        t0 = time.perf_counter()
        done = 0
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for tag, sp, cname, st in ex.map(_run_bd_and_pack, pending):
                done += 1
                if done % 25 == 0 or done == len(pending):
                    print(f"  [BEAMDYN] {done}/{len(pending)} complete ({time.perf_counter()-t0:.1f}s)", flush=True)
        print(f"All {len(pending)} BeamDyn intervention runs finished in {(time.perf_counter()-t0)/60:.2f} min!", flush=True)


def calc_metrics_with_native(pred: np.ndarray, ref: np.ndarray, base: np.ndarray, a_nat: np.ndarray | None = None) -> dict:
    from run_iea15mw_fewshot import calc_uva_scores
    out = calc_uva_scores(pred, ref, base, dt=DT)
    if a_nat is not None:
        ap = np.gradient(np.gradient(pred, DT, axis=0, edge_order=2), DT, axis=0, edge_order=2)
        ab = np.gradient(np.gradient(base, DT, axis=0, edge_order=2), DT, axis=0, edge_order=2)
        sx = sy = 0.0
        for ax, off in (("X", 0), ("Y", 1)):
            cols = np.arange(off, 288, 6)
            mf = float(np.mean((ap[:, cols] - a_nat[:, cols]) ** 2) / max(np.mean((ab[:, cols] - a_nat[:, cols]) ** 2), 1e-30))
            ml = float(np.mean((ap[:, cols[-5:]] - a_nat[:, cols[-5:]]) ** 2) / max(np.mean((ab[:, cols[-5:]] - a_nat[:, cols[-5:]]) ** 2), 1e-30))
            mt = float(np.mean((ap[:, cols[-1]] - a_nat[:, cols[-1]]) ** 2) / max(np.mean((ab[:, cols[-1]] - a_nat[:, cols[-1]]) ** 2), 1e-30))
            val = 0.4 * mf + 0.4 * ml + 0.2 * mt
            if ax == "X":
                sx = val
            else:
                sy = val
        out["a_nat_S_XY"] = 0.6 * sx + 0.4 * sy
    return out


def eval_gamma_model(train_mod, model, cases: list, geo_t, cfg_ep, index, torch, tag: str, gam: float):
    model.eval()
    losses = []
    rows = []
    with torch.inference_mode():
        for c in cases:
            out = model(
                u_static=c.u_static.unsqueeze(0), v_static=c.v_static.unsqueeze(0),
                a_static=c.a_static.unsqueeze(0), F=c.F_raw.unsqueeze(0),
                geometry_features=geo_t, load_spectral_features=c.F_spectral.unsqueeze(0),
                u0=c.u_static[0:1].float(), v0=c.v_static[0:1].float(), a0=c.a_static[0:1].float(),
            )
            u_pred = out.u_pred[0]
            if cfg_ep is not None:
                m = train_mod.case_loss(u_pred, c, cfg_ep, index)
                losses.append(float(m["total_loss"].detach().cpu()))
            pred_np = u_pred.detach().cpu().numpy().astype(np.float64)
            ref_np = c.u_teacher.detach().cpu().numpy().astype(np.float64)
            base_np = c.u_static.detach().cpu().numpy().astype(np.float64)
            th_np = out.theta[0].detach().cpu().numpy().astype(np.float64)  # (T, 3)

            scores = calc_metrics_with_native(pred_np, ref_np, base_np, getattr(c, "a_native", None))
            if getattr(c, "u_hp", None) is not None:
                from run_iea15mw_fewshot import calc_uva_scores
                hp_sc = calc_uva_scores(pred_np, c.u_hp, base_np, dt=DT)
                scores["a_hp_diff_S_XY"] = float(hp_sc["a_S_XY"])
            rows.append({
                "variant": tag, "gamma": gam, "case_name": c.name, "family": c.family,
                **scores,
                "alpha_x_mean": float(th_np[:, 0].mean()),
                "alpha_y_mean": float(th_np[:, 1].mean()),
                "alpha_xy_mean": float(th_np[:, 2].mean()),
                "alpha_x_std": float(th_np[:, 0].std()),
                "alpha_y_std": float(th_np[:, 1].std()),
                "alpha_xy_std": float(th_np[:, 2].std()),
            })
    return (float(np.mean(losses)) if losses else float("nan")), pd.DataFrame(rows)


def aggregate_causal_results(out_dir: Path | None = None):
    target_dir = Path(out_dir) if out_dir is not None else OUT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    seed_rows = []
    case_dfs = []
    for tag, gam in GAMMAS:
        for s in (20240515, 20240516, 20240517):
            sp = target_dir / tag / f"seed_{s}" / "eval_summary.json"
            cp = target_dir / tag / f"seed_{s}" / "test20_cases.csv"
            if sp.exists() and cp.exists():
                seed_rows.append(json.loads(sp.read_text(encoding="utf-8")))
                case_dfs.append(pd.read_csv(cp))
    if not seed_rows:
        return
    df_s = pd.DataFrame(seed_rows)
    df_c = pd.concat(case_dfs, ignore_index=True)
    df_s.to_csv(target_dir / "causal_intervention_by_seed.csv", index=False)
    df_c.to_csv(target_dir / "causal_intervention_by_case.csv", index=False)

    agg_rows = []
    for tag, gam in GAMMAS:
        gs = df_s[df_s["variant"] == tag]
        gc_df = df_c[df_c["variant"] == tag]
        if gs.empty:
            continue
        case_avg = gc_df.groupby("case_name").mean(numeric_only=True)
        agg_rows.append({
            "variant": tag, "gamma": gam, "n_seeds": len(gs),
            "u_S_XY_mean": float(gs["test20__u_S_XY"].mean()),
            "u_S_XY_std": float(gs["test20__u_S_XY"].std(ddof=1)) if len(gs) > 1 else 0.0,
            "v_S_XY_mean": float(gs["test20__v_S_XY"].mean()),
            "a_diff_S_XY_mean": float(gs["test20__a_S_XY"].mean()) if "test20__a_S_XY" in gs else float("nan"),
            "a_diff_S_XY_std": float(gs["test20__a_S_XY"].std(ddof=1)) if ("test20__a_S_XY" in gs and len(gs) > 1) else 0.0,
            "a_hp_diff_S_XY_mean": float(gs["test20__a_hp_diff_S_XY"].mean()) if "test20__a_hp_diff_S_XY" in gs else float("nan"),
            "a_hp_diff_S_XY_std": float(gs["test20__a_hp_diff_S_XY"].std(ddof=1)) if ("test20__a_hp_diff_S_XY" in gs and len(gs) > 1) else 0.0,
            "a_nat_S_XY_mean": float(gs["test20__a_nat_S_XY"].mean()),
            "a_nat_S_XY_std": float(gs["test20__a_nat_S_XY"].std(ddof=1)) if len(gs) > 1 else 0.0,
            "rootX_mm_mean": float(gs["test20__root_rmse_X_mm"].mean()),
            "alpha_x_mean": float(gs["test20__alpha_x_mean"].mean()),
            "alpha_x_std": float(gs["test20__alpha_x_mean"].std(ddof=1)) if len(gs) > 1 else 0.0,
            "alpha_y_mean": float(gs["test20__alpha_y_mean"].mean()),
            "alpha_y_std": float(gs["test20__alpha_y_mean"].std(ddof=1)) if len(gs) > 1 else 0.0,
            "alpha_xy_mean": float(gs["test20__alpha_xy_mean"].mean()),
            "alpha_xy_std": float(gs["test20__alpha_xy_mean"].std(ddof=1)) if len(gs) > 1 else 0.0,
            "alpha_xy_neg_cases_of_20": int((case_avg["alpha_xy_mean"] < 0).sum()),
            "alpha_xy_pos_cases_of_20": int((case_avg["alpha_xy_mean"] > 0).sum()),
            "alpha_y_neg_cases_of_20": int((case_avg["alpha_y_mean"] < 0).sum()),
            "alpha_x_neg_cases_of_20": int((case_avg["alpha_x_mean"] < 0).sum()),
            "zs5mw_u_S_XY": float(gs["zs5mw__u_S_XY"].mean()),
        })
    df_agg = pd.DataFrame(agg_rows).sort_values("gamma")
    df_agg.to_csv(target_dir / "causal_intervention_master_summary.csv", index=False)

    print("\n================ SECTIONAL-COUPLING INTERVENTION: IEA 15-MW SECTIONAL-COUPLING CAUSAL INTERVENTION ================", flush=True)
    for _, r in df_agg.iterrows():
        print(
            f"  g={r['gamma']:+.2f} (n={int(r['n_seeds'])}s) | Test20 u={r['u_S_XY_mean']:.3f}+/-{r['u_S_XY_std']:.3f}, "
            f"a_nat={r['a_nat_S_XY_mean']:.3f} | "
            f"ax={r['alpha_x_mean']:+.4f}+/-{r['alpha_x_std']:.4f} | "
            f"ay={r['alpha_y_mean']:+.4f}+/-{r['alpha_y_std']:.4f} | "
            f"axy={r['alpha_xy_mean']:+.4f}+/-{r['alpha_xy_std']:.4f} "
            f"(axy>0: {int(r['alpha_xy_pos_cases_of_20']):2d}/20, axy<0: {int(r['alpha_xy_neg_cases_of_20']):2d}/20)",
            flush=True,
        )
    if len(df_agg) == 5:
        g_vals = df_agg["gamma"].values
        ax_v, ay_v, axy_v = df_agg["alpha_x_mean"].values, df_agg["alpha_y_mean"].values, df_agg["alpha_xy_mean"].values
        rho_axy, p_axy = spearmanr(g_vals, axy_v)
        # Quadratic fit ay = a + b*gamma^2 (Schur-complement law!)
        X_q = np.column_stack([np.ones_like(g_vals), g_vals ** 2])
        coef_q, *_ = np.linalg.lstsq(X_q, ay_v, rcond=None)
        ay_hat = X_q @ coef_q
        r2_ay_q = 1.0 - float(np.sum((ay_v - ay_hat) ** 2) / max(np.sum((ay_v - ay_v.mean()) ** 2), 1e-30))
        # Linear fit axy = a + b*gamma
        X_l = np.column_stack([np.ones_like(g_vals), g_vals])
        coef_l, *_ = np.linalg.lstsq(X_l, axy_v, rcond=None)
        axy_hat = X_l @ coef_l
        r2_axy_l = 1.0 - float(np.sum((axy_v - axy_hat) ** 2) / max(np.sum((axy_v - axy_v.mean()) ** 2), 1e-30))
        print(
            f"  [CONTINUUM LAWS] alpha_xy vs gamma: Spearman rho={rho_axy:+.3f} (p={p_axy:.3e}), linear R^2={r2_axy_l:.4f} | "
            f"alpha_y vs gamma^2 (Schur complement): R^2={r2_ay_q:.4f} (ay = {coef_q[0]:+.4f} {coef_q[1]:+.4f}*g^2)",
            flush=True,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[20240517, 20240515, 20240516])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--output-dir", type=Path, default=None, help="Optional isolated output directory.")
    ap.add_argument("--resume", action="store_true", help="Explicitly skip completed runs if eval_summary.json already exists.")
    args_cli = ap.parse_args()
    active_out_dir = args_cli.output_dir if args_cli.output_dir is not None else OUT_DIR
    active_out_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    # Step 1: Generate all BeamDyn intervention datasets (CPU parallel, ~5 min)
    ensure_all_gamma_datasets(workers=args_cli.workers)

    # Step 2: Run 20-ep PhyCoD adaptation across all 5 gammas x seeds
    if "torch._dynamo" not in sys.modules:
        stub = types.ModuleType("torch._dynamo")
        stub.disable = lambda fn=None, recursive=True: (fn if fn is not None else (lambda f: f))
        stub.graph_break = lambda: None
        stub.is_compiling = lambda: False
        sys.modules["torch._dynamo"] = stub

    import finalize_and_verify_nrel5mw as final
    from fast_alignment_loss import install_exact_fast_alignment_loss
    from run_iea15mw_fewshot import set_spectral_norm_safe

    train_mod, device = final.runtime()
    torch = train_mod.torch
    install_exact_fast_alignment_loss(train_mod)

    meta = json.loads((IEA15_DIR / "blade_meta.json").read_text(encoding="utf-8"))
    blade_csv = Path(meta["blade_csv"])
    bundle = final.OUT / "00_protocol/frozen_training"
    ref0 = json.loads((bundle / "references/seed_20240515.json").read_text(encoding="utf-8"))
    base_args = train_mod.make_model_args(ref0["config"], "transformer", ROOT)
    loading_args = argparse.Namespace(**{**vars(base_args), "blade_csv": str(blade_csv), "use_load_spectral_features": False})

    geo_b = train_mod.residual.build_blade_geometry_features(train_mod.residual.BladeGeometryFeatureConfig(
        blade_csv=str(blade_csv), twist_column="initial_twist_deg", phi_sign=-1.0, exclude_root_station=True,
    ))
    geo_t = torch.as_tensor(geo_b.features, dtype=torch.float32, device=device)

    from spectral_cache_utils import load_or_build_spectral_by_case

    index = train_mod.indices_for(48, device)
    schedule = train_mod.read_schedule(bundle / "references/full_history_20240517.csv")
    cfg_ep = train_mod.epoch_config(ref0["config"], schedule[-1])

    def load_gamma_splits(tag: str, gam: float):
        is_orig = abs(gam - 1.0) < 1e-9
        tr_dir = (FS15_DIR / "cases_train24") if is_orig else (OUT_DIR / tag / "cases_train24")
        va_dir = (FS15_DIR / "cases_valid6") if is_orig else (OUT_DIR / tag / "cases_valid6")
        te_dir = (IEA15_DIR / "cases") if is_orig else (OUT_DIR / tag / "cases_test20")

        def _ld(paths, cache_p: Path, split_label: str, load_nat=False):
            out_c = []
            for p in paths:
                c = train_mod.residual.load_case(p, device=device, dtype=torch.float64, max_steps=None, args=loading_args)
                c.name = p.stem
                c.family = "frequency_sweep" if "sweep" in c.name else "random_nonstationary"
                if load_nat:
                    if is_orig:
                        hp12_p = OUT_DIR / "gp1p00" / "cases_test20_hp" / f"{c.name}.npz"
                        if not hp12_p.exists():
                            raise FileNotFoundError(
                                f"Missing 12-digit ES20.12E3 gamma=+1.0 reference {hp12_p}; "
                                "refusing to fall back to 4-digit ES10.3E2 native archive."
                            )
                        hd = np.load(hp12_p)
                        outfmt_v = str(hd["outfmt"].item()) if "outfmt" in hd.files else ""
                        assert outfmt_v == "ES20.12E3", f"Expected ES20.12E3 in {hp12_p}, got {outfmt_v!r}"
                        c.a_native = np.asarray(hd["a_native"], dtype=np.float64)
                        c.u_hp = np.asarray(hd["u_teacher_fp64"], dtype=np.float64)
                    else:
                        d_loc = np.load(p)
                        c.a_native = np.asarray(d_loc["a_native"], dtype=np.float64)
                        c.u_hp = np.asarray(d_loc["u_teacher_fp64"], dtype=np.float64) if "u_teacher_fp64" in d_loc.files else np.asarray(d_loc["u_teacher"], dtype=np.float64)
                out_c.append(c)
            load_or_build_spectral_by_case(
                cases=out_c,
                cache_path=cache_p,
                compute_fn=train_mod.residual.compute_causal_load_spectral_features_from_force,
                base_args=base_args,
                device=device,
                torch_mod=torch,
                blade_id="iea15mw",
                split=split_label,
                batch_size=12,
            )
            return out_c

        tr_c = _ld(sorted(tr_dir.glob("fs_train_*.npz")), FS15_DIR / "spectral_train24_by_case.pt", "train24", load_nat=False)
        va_c = _ld(sorted(va_dir.glob("fs_valid_*.npz")), FS15_DIR / "spectral_valid6_by_case.pt", "valid6", load_nat=False)
        te_c = _ld(sorted(te_dir.glob("iea15mw_*.npz")), IEA15_DIR / "spectral_features_20cases_by_case.pt", "test20", load_nat=True)
        train_mod.full.prime_alignment_loss_caches(cases=tr_c + va_c, cfg=cfg_ep, x_idx=index["x_idx"], y_idx=index["y_idx"])
        return tr_c, va_c, te_c

    def build_pretrained_phycod(seed: int):
        ckpt = torch.load(final.OUT / f"00_protocol/models/phycod/seed_{seed}/best.pt", map_location="cpu", weights_only=False)
        values = {
            **asdict(train_mod.full.TransformerPhysicalTrainConfig()),
            **ckpt["cfg"], "device": "cuda", "blade_csv": str(blade_csv), "use_load_spectral_disk_cache": False,
        }
        cfg = train_mod.full.TransformerPhysicalTrainConfig(
            **{f.name: values[f.name] for f in fields(train_mod.full.TransformerPhysicalTrainConfig)}
        )
        m, _ = train_mod.full.build_training_model(
            cfg=cfg, registry=train_mod.full.build_physical_parameter_registry(enabled_params=cfg.enabled_params),
            geometry_dim=geo_b.feature_dim, dtype_core=torch.float64, device=device,
        )
        sd = {k: v for k, v in ckpt["model_state_dict"].items() if not k.startswith("physical_core.")}
        m.load_state_dict(sd, strict=False)
        return m

    # Outer loop over seeds (so seed 20240517 finishes ALL 5 gammas first for immediate full curve!),
    # inner loop over 5 gammas!
    for seed in args_cli.seeds:
        for tag, gam in GAMMAS:
            rdir = active_out_dir / tag / f"seed_{seed}"
            sum_p = rdir / "eval_summary.json"
            case_p = rdir / "test20_cases.csv"
            if args_cli.resume and sum_p.exists() and case_p.exists():
                print(f"[RESUME-SKIP] {tag} seed={seed} already done.", flush=True)
                continue
            rdir.mkdir(parents=True, exist_ok=True)
            tr_c, va_c, te_c = load_gamma_splits(tag, gam)
            sp_stats = train_mod.fit_common_spectral_stats(tr_c)

            # Build pretrained 5-MW PhyCoD on IEA 15-MW core -> evaluate 0-shot first
            model = build_pretrained_phycod(seed)
            _, zs_df = eval_gamma_model(train_mod, model, te_c, geo_t, None, index, torch, tag, gam)
            zs_u = float(zs_df["u_S_XY"].mean())

            # For gamma=+1.00, reuse exact already-trained IEA 15-MW Few-Shot checkpoint to maintain exact checkpoint parity.
            orig_ckpt_p = FS15_DIR / "runs" / "phycod_ep20" / f"seed_{seed}" / "best.pt"
            t_run0 = time.perf_counter()
            if abs(gam - 1.0) < 1e-9 and orig_ckpt_p.exists():
                print(f"\n=== [REUSE g=+1.00] {tag} seed={seed} (evaluating existing IEA 15-MW Few-Shot checkpoint) ===", flush=True)
                ck = torch.load(orig_ckpt_p, map_location=device, weights_only=False)
                model.load_state_dict(ck["model_state_dict"], strict=True)
                best_ep = int(ck.get("best_epoch", 20))
                best_vl = float(ck.get("best_valid_loss", float("nan")))
            else:
                print(f"\n=== [CAUSAL INTERVENTION] {tag} (gamma={gam:+.2f}) | seed={seed} | 20 ep ===", flush=True)
                torch.manual_seed(seed)
                np.random.seed(seed)
                torch.cuda.manual_seed_all(seed)
                set_spectral_norm_safe(model, *sp_stats)
                opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args_cli.epochs, eta_min=3e-5)

                best_vl = float("inf")
                best_ep = 0
                best_state = None
                bs = 4
                for ep in range(1, args_cli.epochs + 1):
                    model.train()
                    te0 = time.perf_counter()
                    rng = np.random.default_rng(seed * 1000 + ep)
                    perm = rng.permutation(len(tr_c))
                    ep_l = []
                    for st in range(0, len(tr_c), bs):
                        chunk = [tr_c[i] for i in perm[st : st + bs]]
                        opt.zero_grad(set_to_none=True)
                        out = model(
                            u_static=torch.stack([c.u_static for c in chunk]),
                            v_static=torch.stack([c.v_static for c in chunk]),
                            a_static=torch.stack([c.a_static for c in chunk]),
                            F=torch.stack([c.F_raw for c in chunk]),
                            geometry_features=geo_t,
                            load_spectral_features=torch.stack([c.F_spectral for c in chunk]),
                            u0=torch.stack([c.u_static[0] for c in chunk]).float(),
                            v0=torch.stack([c.v_static[0] for c in chunk]).float(),
                            a0=torch.stack([c.a_static[0] for c in chunk]).float(),
                        )
                        b_l = [train_mod.case_loss(p, c, cfg_ep, index)["total_loss"] for p, c in zip(out.u_pred, chunk)]
                        loss_b = torch.stack(b_l).mean()
                        loss_b.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                        ep_l.append(float(loss_b.detach().cpu()))
                    sched.step()
                    va_l, va_df = eval_gamma_model(train_mod, model, va_c, geo_t, cfg_ep, index, torch, tag, gam)
                    if va_l < best_vl:
                        best_vl = va_l
                        best_ep = ep
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    if ep in (1, 5, 10, 15, args_cli.epochs):
                        print(
                            f"  ep={ep:02d}/{args_cli.epochs:02d} ({time.perf_counter()-te0:4.1f}s) | tr={np.mean(ep_l):.4f} | "
                            f"va={va_l:.4f} (u={va_df['u_S_XY'].mean():.3f}) | "
                            f"theta=[{va_df['alpha_x_mean'].mean():+.4f}, {va_df['alpha_y_mean'].mean():+.4f}, {va_df['alpha_xy_mean'].mean():+.4f}]",
                            flush=True,
                        )
                torch.save({"variant": tag, "gamma": gam, "seed": seed, "best_epoch": best_ep, "best_valid_loss": best_vl, "model_state_dict": best_state}, rdir / "best.pt")
                model.load_state_dict({k: v.to(device) for k, v in best_state.items()}, strict=True)

            _, te_df = eval_gamma_model(train_mod, model, te_c, geo_t, None, index, torch, tag, gam)
            te_df.insert(0, "seed", seed)
            te_df.to_csv(case_p, index=False)

            summary = {
                "variant": tag, "gamma": gam, "seed": seed,
                "reference_outfmt": "ES20.12E3",
                "best_epoch": best_ep, "best_valid_loss": best_vl,
                "train_min": (time.perf_counter() - t_run0) / 60.0,
                "zs5mw__u_S_XY": zs_u,
            }
            for col in ("u_S_X", "u_S_Y", "u_S_XY", "v_S_XY", "a_S_XY", "a_hp_diff_S_XY", "a_nat_S_XY", "root_rmse_X_mm",
                        "alpha_x_mean", "alpha_y_mean", "alpha_xy_mean"):
                if col in te_df.columns:
                    summary[f"test20__{col}"] = float(te_df[col].mean())
            sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(
                f"  ==> DONE {tag} (g={gam:+.2f}) s={seed} ({summary['train_min']:.1f}m) | "
                f"TEST20: u={summary['test20__u_S_XY']:.3f}, a_nat={summary['test20__a_nat_S_XY']:.3f} | "
                f"theta=[ax={summary['test20__alpha_x_mean']:+.4f}, ay={summary['test20__alpha_y_mean']:+.4f}, axy={summary['test20__alpha_xy_mean']:+.4f}]",
                flush=True,
            )
            del model, tr_c, va_c, te_c
            gc.collect()
            torch.cuda.empty_cache()
            aggregate_causal_results(out_dir=active_out_dir)

    aggregate_causal_results(out_dir=active_out_dir)
    print(f"\n[SECTIONAL-COUPLING INTERVENTION: COMPLETE] Elapsed: {(time.perf_counter()-t_all)/60:.1f} min -> {active_out_dir}", flush=True)


if __name__ == "__main__":
    main()
