"""Sectional-Coupling Audit Damping-Decoupling Sensitivity Verification (damp_type = 0 control).

Addresses the BeamDyn stiffness-proportional damping coupling check on IEA 15-MW:
  1. Audits the exact sectional damping matrices B_s(gamma) = diag(mu) * D_s(gamma)
     for the original damp_type = 1 five-gamma suite across all 49 stations.
  2. Generates matched undamped (damp_type = 0, B_s(gamma) == 0 strictly identical across gamma)
     high-precision ES20.12E3 BeamDyn trajectories for gamma in {-1.00, 0.00, +1.00}
     across all 50 IEA 15-MW cases (24 train / 6 valid / 20 held-out test).
  3. Compares paired damp_type = 0 vs damp_type = 1 trajectories on the 20 test cases
     (both absolute displacements and gamma-induced difference u(+1) - u(-1)).
  4. Runs matched 24-case, 20-epoch, 3-seed dynamic PhyCoD adaptation on the three
     damp_type = 0 variants and compares alpha_xy slope, 20/20 sign flip, alpha_y
     even-symmetric softening, alpha_x offset, and held-out kinematic accuracy directly
     against the original damp_type = 1 runs.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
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

from run_cross_blade_suite import BD_EXE, OUT_P3
from src.teacher.beamdyn_teacher_adapter import (
    BeamDynTeacherCaseConfig, run_teacher_case_beamdyn,
)
from beamdyn_coupling_utils import write_modified_beamdyn_blade, write_modified_primary_and_driver
from run_sectional_coupling_intervention import calc_metrics_with_native, eval_gamma_model

IEA15_DIR = OUT_P3 / "iea15mw"
FS15_DIR = IEA15_DIR / "fewshot_adaptation"
ORIG_5G_DIR = ROOT / "metrics" / "sectional_coupling_intervention" / "five_gamma_damped"
OUT_DIR = ROOT / "metrics" / "sectional_coupling_intervention" / "damping_decoupling_undamped_check"
OUT_DIR.mkdir(parents=True, exist_ok=True)

GAMMAS_CTRL = [
    ("gm1p00", -1.00),
    ("g0p00", 0.00),
    ("gp1p00", 1.00),
]
SEEDS = [20240517, 20240515, 20240516]
DT = 0.01


def audit_original_damping_matrices() -> dict:
    """Audit exact B_s(gamma) = diag(mu)*D_s(gamma) differences across all 49 stations."""
    src_blade = ROOT / "beamdyn_inputs" / "iea15mw" / "iea15mw_blade.inp"
    lines = src_blade.read_text(encoding="utf-8").splitlines()
    damp_type = int(lines[4].split()[0])
    mus = np.array([float(x) for x in lines[8].split()[:6]], dtype=np.float64)
    stations = []
    i = 13
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        eta = float(lines[i].strip())
        K = np.array([[float(x) for x in lines[i + 1 + r].split()[:6]] for r in range(6)], dtype=np.float64)
        stations.append((eta, K))
        i += 15
    assert len(stations) == 49

    entries = {}
    for r in range(6):
        for c in range(6):
            if r == c:
                continue
            vals = [abs(mus[r] * st[1][r, c]) for st in stations]
            mx = max(vals)
            if mx > 0.0:
                idx = int(np.argmax(vals))
                entries[f"B_{r+1}{c+1}"] = {
                    "max_abs_at_g1_SI": float(mx),
                    "max_abs_diff_g0_vs_g1_SI": float(mx),
                    "max_abs_diff_gm1_vs_g1_SI": float(2.0 * mx),
                    "station_idx": idx,
                    "s_over_L": float(stations[idx][0]),
                }
    audit = {
        "orig_damp_type": damp_type,
        "mu_seconds": [float(x) for x in mus],
        "n_stations": 49,
        "ratio_2pi_f_mumax_at_0p30Hz_pct": float(2.0 * np.pi * 0.30 * mus.max() * 100.0),
        "ratio_2pi_f_mumax_at_0p50Hz_pct": float(2.0 * np.pi * 0.50 * mus.max() * 100.0),
        "nonzero_offdiag_Bs_entries": entries,
    }
    (OUT_DIR / "damping_operator_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


def write_undamped_beamdyn_blade(src_blade: Path, dst_blade: Path, gamma: float) -> dict:
    """Write gamma-scaled blade file with damp_type = 0 (strictly zero sectional damping)."""
    info = write_modified_beamdyn_blade(src_blade, dst_blade, gamma)
    lines = dst_blade.read_text(encoding="utf-8").splitlines()
    assert "damp_type" in lines[4], f"Unexpected line 5: {lines[4]}"
    lines[4] = "0                       damp_type        - Damping type (switch) {0: none, 1: stiffness-proportional, 2: modal}"
    dst_blade.write_text("\n".join(lines) + "\n", encoding="utf-8")
    info["damp_type"] = 0
    return info


def _fast_parse_beamdyn_u_and_a(out_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Fast C-engine parser for 5001-row ES20.12E3 BeamDyn .out -> exact 1001-row (stride=5) u & a_native."""
    with out_path.open("r", encoding="utf-8", errors="ignore") as f:
        hdr_idx = None
        cols = None
        for idx, ln in enumerate(f):
            if "Time" in ln and ("B1N002" in ln or "N002" in ln or "TDxr" in ln):
                hdr_idx = idx
                cols = ln.split()
                break
    assert hdr_idx is not None and cols is not None, f"Missing header in {out_path}"
    col_map = {c: i for i, c in enumerate(cols)}

    u_cols_idx = []
    u_slots = []
    a_cols_idx = []
    a_slots = []
    for node_i in range(2, 50):
        slot = node_i - 2
        for dof_off, ch in enumerate(("TDxr", "TDyr", "TDzr", "RDxr", "RDyr", "RDzr")):
            for cand in (
                f"N{node_i:03d}_{ch}", f"B1N{node_i:03d}_{ch}",
                f"B1N{node_i:03d}{ch}", f"B1N{node_i:02d}{ch}", f"N{node_i:03d}{ch}",
            ):
                if cand in col_map:
                    u_cols_idx.append(col_map[cand])
                    u_slots.append(slot * 6 + dof_off)
                    break
        for dof_off, ch in ((0, "TAxr"), (1, "TAyr"), (2, "TAzr")):
            for cand in (
                f"N{node_i:03d}_{ch}", f"B1N{node_i:03d}_{ch}",
                f"B1N{node_i:03d}{ch}", f"B1N{node_i:02d}{ch}", f"N{node_i:03d}{ch}",
            ):
                if cand in col_map:
                    a_cols_idx.append(col_map[cand])
                    a_slots.append(slot * 6 + dof_off)
                    break
    assert len(u_cols_idx) == 288, f"Expected 288 displacement columns, found {len(u_cols_idx)} in {out_path}; sample cols={cols[:15]}"
    assert len(a_cols_idx) == 144, f"Expected 144 acceleration columns, found {len(a_cols_idx)} in {out_path}; sample cols={cols[:15]}"

    needed = sorted(set([col_map["Time"]] + u_cols_idx + a_cols_idx))
    df = pd.read_csv(
        out_path, sep=r"\s+", skiprows=hdr_idx + 2, header=None,
        usecols=needed, engine="c", dtype=np.float64,
    )
    arr = df.to_numpy()
    pos = {c_idx: j for j, c_idx in enumerate(needed)}
    t_raw = arr[:, pos[col_map["Time"]]]
    # Exact stride=5 check (dt=0.002 -> dt=0.01, 5001 -> 1001 samples)
    if len(t_raw) == 5001 and abs(t_raw[5] - 0.01) < 1e-9 and abs(t_raw[-1] - 10.0) < 1e-9:
        sub = arr[::5]
    elif len(t_raw) == 10001 and abs(t_raw[10] - 0.01) < 1e-9 and abs(t_raw[-1] - 10.0) < 1e-9:
        sub = arr[::10]
    elif len(t_raw) == 20001 and abs(t_raw[20] - 0.01) < 1e-9 and abs(t_raw[-1] - 10.0) < 1e-9:
        sub = arr[::20]
    else:
        t_grid = np.linspace(0.0, 10.0, 1001)
        idx_near = np.searchsorted(t_raw, t_grid)
        idx_near = np.clip(idx_near, 0, len(t_raw) - 1)
        sub = arr[idx_near]

    u_mat = np.zeros((sub.shape[0], 288), dtype=np.float64)
    for c_idx, sl in zip(u_cols_idx, u_slots):
        u_mat[:, sl] = sub[:, pos[c_idx]]
    u_mat = u_mat - u_mat[:1]

    a_mat = np.zeros((sub.shape[0], 288), dtype=np.float64)
    for c_idx, sl in zip(a_cols_idx, a_slots):
        a_mat[:, sl] = sub[:, pos[c_idx]]
    assert np.abs(u_mat).max() > 1e-4, f"Parsed near-zero displacement matrix from {out_path}"
    return u_mat, a_mat


def _run_one_undamped_bd(job: tuple):
    tag, split, cname, bd_dir_str, load_p_str, base_npz_str, out_npz_str = job
    out_npz = Path(out_npz_str)
    if out_npz.exists():
        return tag, split, cname, "cached"
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    bd_out = out_npz.parent / f"bd_{cname}"
    bd_out.mkdir(parents=True, exist_ok=True)
    res = None
    last_err = None
    for dt_try in (0.002, 0.001, 0.0005):
        t_cfg = BeamDynTeacherCaseConfig(
            case_name=cname, teacher_exe=str(BD_EXE),
            template_inp=str(Path(bd_dir_str) / "bd_driver_dynamic_iea15mw.inp"),
            output_dir=str(bd_out), use_time_series_load=True,
            t_initial=0.0, t_final=10.0, dt=dt_try,
            time_series_load_file=load_p_str, keep_temp_inp=False,
        )
        try:
            res = run_teacher_case_beamdyn(t_cfg)
            break
        except RuntimeError as exc:
            last_err = exc
    if res is None:
        raise last_err
    out_file = Path(res["out"]).resolve()
    t_grid = np.linspace(0.0, 10.0, 1001)
    u_teacher, a_native = _fast_parse_beamdyn_u_and_a(out_file)

    with np.load(base_npz_str) as db:
        u_base = np.asarray(db["u_base"], dtype=np.float64)
        v_base = np.asarray(db["v_base"], dtype=np.float64)
        a_base = np.asarray(db["a_base"], dtype=np.float64)
        F_raw = np.asarray(db["F_raw"], dtype=np.float64)

    np.savez_compressed(
        out_npz, time=t_grid, u_teacher=u_teacher, a_native=a_native,
        u_base=u_base, v_base=v_base, a_base=a_base, F_raw=F_raw,
    )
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


def generate_undamped_datasets(workers: int = 10):
    src_bd = ROOT / "beamdyn_inputs" / "iea15mw"
    splits_meta = [
        ("train24", sorted((FS15_DIR / "cases_train24").glob("fs_train_*.npz")), FS15_DIR / "cases_train24"),
        ("valid6", sorted((FS15_DIR / "cases_valid6").glob("fs_valid_*.npz")), FS15_DIR / "cases_valid6"),
        ("test20", sorted((IEA15_DIR / "cases").glob("iea15mw_*.npz")), IEA15_DIR / "cases"),
    ]
    jobs = []
    for tag, gam in GAMMAS_CTRL:
        gdir = OUT_DIR / tag
        bd_dir = gdir / "beamdyn"
        bd_dir.mkdir(parents=True, exist_ok=True)
        info = write_undamped_beamdyn_blade(src_bd / "iea15mw_blade.inp", bd_dir / "iea15mw_blade.inp", gam)
        write_modified_primary_and_driver(src_bd, bd_dir, "iea15mw_blade.inp", zero_prebend=False)
        # Increase Newton-Raphson max iterations for undamped convergence stability
        p_inp = bd_dir / "bd_primary_iea15mw.inp"
        p_txt = p_inp.read_text(encoding="utf-8")
        p_txt = p_txt.replace('"DEFAULT"     NRMax', '         30   NRMax').replace('"DEFAULT"     load_retries', '         30   load_retries')
        p_inp.write_text(p_txt, encoding="utf-8")
        print(f"  [UNDAMPED PREP] {tag} (gamma={gam:+.2f}, damp_type=0): SPD={info['min_eig_over_min_diag']:.4f}", flush=True)
        for sp_name, npz_list, dat_dir in splits_meta:
            for base_npz in npz_list:
                cname = base_npz.stem
                load_p = dat_dir / f"{cname}.dat"
                out_npz = gdir / f"cases_{sp_name}" / f"{cname}.npz"
                jobs.append((tag, sp_name, cname, str(bd_dir), str(load_p), str(base_npz), str(out_npz)))

    pending = [j for j in jobs if not Path(j[6]).exists()]
    print(f"Undamped BeamDyn cases: {len(jobs)} total | {len(jobs)-len(pending)} cached | {len(pending)} pending", flush=True)
    if pending:
        t0 = time.perf_counter()
        done = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for _ in ex.map(_run_one_undamped_bd, pending):
                done += 1
                if done % 30 == 0 or done == len(pending):
                    print(f"  [UNDAMPED BD] {done}/{len(pending)} done ({time.perf_counter()-t0:.1f}s)", flush=True)
        print(f"All {len(pending)} undamped BeamDyn runs finished in {time.perf_counter()-t0:.1f}s!", flush=True)


def compare_damped_vs_undamped_trajectories() -> dict:
    """Paired comparison of damp_type=0 vs damp_type=1 trajectories across all 20 test cases."""
    test_names = sorted([p.stem for p in (IEA15_DIR / "cases").glob("iea15mw_*.npz")])
    rows = []
    # Also quantify gamma-induced differential signal: u(+1) - u(-1) in damped vs undamped!
    diff_rows = []
    for cname in test_names:
        u_d = {}
        u_u = {}
        for tag, gam in GAMMAS_CTRL:
            p_orig = (IEA15_DIR / "cases" / f"{cname}.npz") if tag == "gp1p00" else (ORIG_5G_DIR / tag / "cases_test20" / f"{cname}.npz")
            p_und = OUT_DIR / tag / "cases_test20" / f"{cname}.npz"
            ud = np.load(p_orig)["u_teacher"]
            uu = np.load(p_und)["u_teacher"]
            u_d[tag] = ud
            u_u[tag] = uu
            # Tip X (col 47*6+0=282) and Tip Y (col 283)
            dx = uu[:, 282] - ud[:, 282]
            dy = uu[:, 283] - ud[:, 283]
            rms_x = float(np.sqrt(np.mean(ud[:, 282] ** 2)))
            rms_y = float(np.sqrt(np.mean(ud[:, 283] ** 2)))
            rows.append({
                "case_name": cname, "variant": tag, "gamma": gam,
                "tipX_rmse_m": float(np.sqrt(np.mean(dx ** 2))),
                "tipX_rel_pct": float(np.sqrt(np.mean(dx ** 2)) / max(rms_x, 1e-12) * 100.0),
                "tipY_rmse_m": float(np.sqrt(np.mean(dy ** 2))),
                "tipY_rel_pct": float(np.sqrt(np.mean(dy ** 2)) / max(rms_y, 1e-12) * 100.0),
            })
        # Differential gamma signal: delta_u = u(+1) - u(-1)
        du_d_x = u_d["gp1p00"][:, 282] - u_d["gm1p00"][:, 282]
        du_u_x = u_u["gp1p00"][:, 282] - u_u["gm1p00"][:, 282]
        du_d_y = u_d["gp1p00"][:, 283] - u_d["gm1p00"][:, 283]
        du_u_y = u_u["gp1p00"][:, 283] - u_u["gm1p00"][:, 283]
        diff_rows.append({
            "case_name": cname,
            "delta_tipX_rel_diff_pct": float(np.sqrt(np.mean((du_u_x - du_d_x) ** 2)) / max(np.sqrt(np.mean(du_d_x ** 2)), 1e-12) * 100.0),
            "delta_tipY_rel_diff_pct": float(np.sqrt(np.mean((du_u_y - du_d_y) ** 2)) / max(np.sqrt(np.mean(du_d_y ** 2)), 1e-12) * 100.0),
            "delta_tipY_corr": float(np.corrcoef(du_d_y, du_u_y)[0, 1]),
            "delta_tipX_corr": float(np.corrcoef(du_d_x, du_u_x)[0, 1]),
        })

    df_tr = pd.DataFrame(rows)
    df_df = pd.DataFrame(diff_rows)
    df_tr.to_csv(OUT_DIR / "trajectory_damped_vs_undamped.csv", index=False)
    df_df.to_csv(OUT_DIR / "gamma_differential_damped_vs_undamped.csv", index=False)

    summary = {
        "by_gamma": {
            tag: {
                "tipX_rel_rmse_mean_pct": float(g["tipX_rel_pct"].mean()),
                "tipY_rel_rmse_mean_pct": float(g["tipY_rel_pct"].mean()),
                "tipX_rmse_mean_m": float(g["tipX_rmse_m"].mean()),
                "tipY_rmse_mean_m": float(g["tipY_rmse_m"].mean()),
            }
            for tag, g in df_tr.groupby("variant")
        },
        "gamma_pm1_differential_agreement": {
            "delta_tipX_rel_diff_mean_pct": float(df_df["delta_tipX_rel_diff_pct"].mean()),
            "delta_tipY_rel_diff_mean_pct": float(df_df["delta_tipY_rel_diff_pct"].mean()),
            "delta_tipX_corr_mean": float(df_df["delta_tipX_corr"].mean()),
            "delta_tipY_corr_mean": float(df_df["delta_tipY_corr"].mean()),
        },
    }
    (OUT_DIR / "trajectory_comparison_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== TRAJECTORY AUDIT: damp_type=0 vs damp_type=1 (20 test cases) ===", flush=True)
    for tag, vals in summary["by_gamma"].items():
        print(f"  {tag}: Tip X rel RMSE={vals['tipX_rel_rmse_mean_pct']:.3f}% ({vals['tipX_rmse_mean_m']:.4f} m) | "
              f"Tip Y rel RMSE={vals['tipY_rel_rmse_mean_pct']:.3f}% ({vals['tipY_rmse_mean_m']:.4f} m)", flush=True)
    d_ag = summary["gamma_pm1_differential_agreement"]
    print(f"  [u(+1)-u(-1) AGREEMENT] Tip X diff={d_ag['delta_tipX_rel_diff_mean_pct']:.3f}% (r={d_ag['delta_tipX_corr_mean']:.6f}) | "
          f"Tip Y diff={d_ag['delta_tipY_rel_diff_mean_pct']:.3f}% (r={d_ag['delta_tipY_corr_mean']:.6f})", flush=True)
    return summary


def run_undamped_adaptation(epochs: int = 20):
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

    def load_splits(tag: str):
        def _ld(paths, cache_p: Path, split_label: str, load_nat=False):
            out_c = []
            for p in paths:
                c = train_mod.residual.load_case(p, device=device, dtype=torch.float64, max_steps=None, args=loading_args)
                c.name = p.stem
                c.family = "frequency_sweep" if "sweep" in c.name else "random_nonstationary"
                if load_nat:
                    c.a_native = np.load(p)["a_native"].astype(np.float64)
                out_c.append(c)
            load_or_build_spectral_by_case(
                cases=out_c, cache_path=cache_p,
                compute_fn=train_mod.residual.compute_causal_load_spectral_features_from_force,
                base_args=base_args, device=device, torch_mod=torch,
                blade_id="iea15mw", split=split_label, batch_size=12,
            )
            return out_c

        tr_c = _ld(sorted((OUT_DIR / tag / "cases_train24").glob("fs_train_*.npz")), FS15_DIR / "spectral_train24_by_case.pt", "train24", False)
        va_c = _ld(sorted((OUT_DIR / tag / "cases_valid6").glob("fs_valid_*.npz")), FS15_DIR / "spectral_valid6_by_case.pt", "valid6", False)
        te_c = _ld(sorted((OUT_DIR / tag / "cases_test20").glob("iea15mw_*.npz")), IEA15_DIR / "spectral_features_20cases_by_case.pt", "test20", True)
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

    for seed in SEEDS:
        for tag, gam in GAMMAS_CTRL:
            rdir = OUT_DIR / tag / f"seed_{seed}"
            sum_p = rdir / "eval_summary.json"
            case_p = rdir / "test20_cases.csv"
            if sum_p.exists() and case_p.exists():
                print(f"[SKIP] undamped {tag} seed={seed} already done.", flush=True)
                continue
            rdir.mkdir(parents=True, exist_ok=True)
            tr_c, va_c, te_c = load_splits(tag)
            sp_stats = train_mod.fit_common_spectral_stats(tr_c)
            model = build_pretrained_phycod(seed)
            _, zs_df = eval_gamma_model(train_mod, model, te_c, geo_t, None, index, torch, tag, gam)
            zs_u = float(zs_df["u_S_XY"].mean())

            t_run0 = time.perf_counter()
            torch.manual_seed(seed)
            np.random.seed(seed)
            torch.cuda.manual_seed_all(seed)
            set_spectral_norm_safe(model, *sp_stats)
            opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=3e-5)

            best_vl = float("inf")
            best_ep = 0
            best_state = None
            bs = 4
            for ep in range(1, epochs + 1):
                model.train()
                rng = np.random.default_rng(seed * 1000 + ep)
                perm = rng.permutation(len(tr_c))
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
                sched.step()
                va_l, _ = eval_gamma_model(train_mod, model, va_c, geo_t, cfg_ep, index, torch, tag, gam)
                if va_l < best_vl:
                    best_vl = va_l
                    best_ep = ep
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            model.load_state_dict({k: v.to(device) for k, v in best_state.items()}, strict=True)
            _, te_df = eval_gamma_model(train_mod, model, te_c, geo_t, None, index, torch, tag, gam)
            te_df.insert(0, "seed", seed)
            te_df.to_csv(case_p, index=False)

            summary = {
                "variant": tag, "gamma": gam, "damp_type": 0, "seed": seed,
                "best_epoch": best_ep, "best_valid_loss": best_vl,
                "train_min": (time.perf_counter() - t_run0) / 60.0,
                "zs5mw__u_S_XY": zs_u,
            }
            for col in ("u_S_X", "u_S_Y", "u_S_XY", "v_S_XY", "a_S_XY", "a_nat_S_XY", "root_rmse_X_mm",
                        "alpha_x_mean", "alpha_y_mean", "alpha_xy_mean"):
                if col in te_df.columns:
                    summary[f"test20__{col}"] = float(te_df[col].mean())
            sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(
                f"  [UNDAMPED DONE] {tag} (g={gam:+.2f}) s={seed} ({summary['train_min']:.2f}m) | "
                f"u={summary['test20__u_S_XY']:.3f}, a_nat={summary['test20__a_nat_S_XY']:.3f} | "
                f"theta=[{summary['test20__alpha_x_mean']:+.4f}, {summary['test20__alpha_y_mean']:+.4f}, {summary['test20__alpha_xy_mean']:+.4f}]",
                flush=True,
            )
            del model, tr_c, va_c, te_c
            gc.collect()
            torch.cuda.empty_cache()

    # Final comparison table: damp_type=0 vs original damp_type=1
    orig_s = pd.read_csv(ORIG_5G_DIR / "causal_intervention_by_seed.csv")
    und_rows = []
    und_cases = []
    for tag, gam in GAMMAS_CTRL:
        for s in SEEDS:
            und_rows.append(json.loads((OUT_DIR / tag / f"seed_{s}" / "eval_summary.json").read_text(encoding="utf-8")))
            und_cases.append(pd.read_csv(OUT_DIR / tag / f"seed_{s}" / "test20_cases.csv"))
    df_us = pd.DataFrame(und_rows)
    df_uc = pd.concat(und_cases, ignore_index=True)
    df_us.to_csv(OUT_DIR / "undamped_by_seed.csv", index=False)
    df_uc.to_csv(OUT_DIR / "undamped_by_case.csv", index=False)

    comp = []
    print("\n================ DAMPED (damp_type=1) vs UNDAMPED (damp_type=0) COMPARISON ================", flush=True)
    for tag, gam in GAMMAS_CTRL:
        gu = df_us[df_us["variant"] == tag]
        go = orig_s[orig_s["variant"] == tag]
        gc_u = df_uc[df_uc["variant"] == tag].groupby("case_name").mean(numeric_only=True)
        row = {
            "gamma": gam,
            "d0_u_mean": float(gu["test20__u_S_XY"].mean()), "d0_u_std": float(gu["test20__u_S_XY"].std(ddof=1)),
            "d1_u_mean": float(go["test20__u_S_XY"].mean()),
            "d0_anat_mean": float(gu["test20__a_nat_S_XY"].mean()), "d0_anat_std": float(gu["test20__a_nat_S_XY"].std(ddof=1)),
            "d1_anat_mean": float(go["test20__a_nat_S_XY"].mean()),
            "d0_ax_mean": float(gu["test20__alpha_x_mean"].mean()), "d0_ax_std": float(gu["test20__alpha_x_mean"].std(ddof=1)),
            "d1_ax_mean": float(go["test20__alpha_x_mean"].mean()),
            "d0_ay_mean": float(gu["test20__alpha_y_mean"].mean()), "d0_ay_std": float(gu["test20__alpha_y_mean"].std(ddof=1)),
            "d1_ay_mean": float(go["test20__alpha_y_mean"].mean()),
            "d0_axy_mean": float(gu["test20__alpha_xy_mean"].mean()), "d0_axy_std": float(gu["test20__alpha_xy_mean"].std(ddof=1)),
            "d1_axy_mean": float(go["test20__alpha_xy_mean"].mean()),
            "d0_axy_pos": int((gc_u["alpha_xy_mean"] > 0).sum()),
            "d0_axy_neg": int((gc_u["alpha_xy_mean"] < 0).sum()),
        }
        comp.append(row)
        print(
            f"  g={gam:+.1f} | u: {row['d0_u_mean']:.3f} (d1: {row['d1_u_mean']:.3f}) | "
            f"ax: {row['d0_ax_mean']:+.4f} ({row['d1_ax_mean']:+.4f}) | "
            f"ay: {row['d0_ay_mean']:+.4f} ({row['d1_ay_mean']:+.4f}) | "
            f"axy: {row['d0_axy_mean']:+.4f}±{row['d0_axy_std']:.4f} (d1: {row['d1_axy_mean']:+.4f}; pos={row['d0_axy_pos']}/20, neg={row['d0_axy_neg']}/20)",
            flush=True,
        )
    df_comp = pd.DataFrame(comp).sort_values("gamma")
    df_comp.to_csv(OUT_DIR / "damped_vs_undamped_master_summary.csv", index=False)

    # Slopes across seeds
    slopes_d0, slopes_d1 = [], []
    quad_d0, quad_d1 = [], []
    for s in SEEDS:
        sub0 = df_us[df_us["seed"] == s].sort_values("gamma")
        sub1 = orig_s[(orig_s["seed"] == s) & (orig_s["gamma"].isin([-1.0, 0.0, 1.0]))].sort_values("gamma")
        slopes_d0.append((sub0["test20__alpha_xy_mean"].values[2] - sub0["test20__alpha_xy_mean"].values[0]) / 2.0)
        slopes_d1.append((sub1["test20__alpha_xy_mean"].values[2] - sub1["test20__alpha_xy_mean"].values[0]) / 2.0)
        quad_d0.append(0.5 * (sub0["test20__alpha_y_mean"].values[0] + sub0["test20__alpha_y_mean"].values[2]) - sub0["test20__alpha_y_mean"].values[1])
        quad_d1.append(0.5 * (sub1["test20__alpha_y_mean"].values[0] + sub1["test20__alpha_y_mean"].values[2]) - sub1["test20__alpha_y_mean"].values[1])
    stat_out = {
        "slope_d0_mean": float(np.mean(slopes_d0)), "slope_d0_std": float(np.std(slopes_d0, ddof=1)),
        "slope_d1_mean": float(np.mean(slopes_d1)), "slope_d1_std": float(np.std(slopes_d1, ddof=1)),
        "slope_rel_diff_pct": float(abs(np.mean(slopes_d0) - np.mean(slopes_d1)) / abs(np.mean(slopes_d1)) * 100.0),
        "quad_ay_drop_d0_mean": float(np.mean(quad_d0)), "quad_ay_drop_d0_std": float(np.std(quad_d0, ddof=1)),
        "quad_ay_drop_d1_mean": float(np.mean(quad_d1)), "quad_ay_drop_d1_std": float(np.std(quad_d1, ddof=1)),
    }
    (OUT_DIR / "slope_and_quad_comparison.json").write_text(json.dumps(stat_out, indent=2), encoding="utf-8")
    print(
        f"\n  [SLOPE d(axy)/dg] damp_type=0: {stat_out['slope_d0_mean']:+.4f}+/-{stat_out['slope_d0_std']:.4f} | "
        f"damp_type=1: {stat_out['slope_d1_mean']:+.4f}+/-{stat_out['slope_d1_std']:.4f} (rel diff={stat_out['slope_rel_diff_pct']:.2f}%)",
        flush=True,
    )
    print(
        f"  [SCHUR DROP ay(+-1)-ay(0)] damp_type=0: {stat_out['quad_ay_drop_d0_mean']:+.4f}+/-{stat_out['quad_ay_drop_d0_std']:.4f} | "
        f"damp_type=1: {stat_out['quad_ay_drop_d1_mean']:+.4f}+/-{stat_out['quad_ay_drop_d1_std']:.4f}",
        flush=True,
    )


def cross_eval_damped_models_on_undamped_truth():
    """Evaluate existing damp_type=1 3-seed PhyCoD checkpoints directly on damp_type=0 truth (zero retrain)."""
    if "torch._dynamo" not in sys.modules:
        stub = types.ModuleType("torch._dynamo")
        stub.disable = lambda fn=None, recursive=True: (fn if fn is not None else (lambda f: f))
        stub.graph_break = lambda: None
        stub.is_compiling = lambda: False
        sys.modules["torch._dynamo"] = stub

    import finalize_and_verify_nrel5mw as final
    train_mod, device = final.runtime()
    torch = train_mod.torch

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

    rows = []
    for tag, gam in GAMMAS_CTRL:
        te_paths = sorted((OUT_DIR / tag / "cases_test20").glob("iea15mw_*.npz"))
        te_c = []
        for p in te_paths:
            c = train_mod.residual.load_case(p, device=device, dtype=torch.float64, max_steps=None, args=loading_args)
            c.name = p.stem
            c.family = "frequency_sweep" if "sweep" in c.name else "random_nonstationary"
            c.a_native = np.load(p)["a_native"].astype(np.float64)
            te_c.append(c)
        load_or_build_spectral_by_case(
            cases=te_c, cache_path=IEA15_DIR / "spectral_features_20cases_by_case.pt",
            compute_fn=train_mod.residual.compute_causal_load_spectral_features_from_force,
            base_args=base_args, device=device, torch_mod=torch,
            blade_id="iea15mw", split="test20", batch_size=12,
        )

        for seed in SEEDS:
            if tag == "gp1p00":
                ck_p = FS15_DIR / "runs" / "phycod_ep20" / f"seed_{seed}" / "best.pt"
            else:
                ck_p = ORIG_5G_DIR / tag / f"seed_{seed}" / "best.pt"
            ckpt_proto = torch.load(final.OUT / f"00_protocol/models/phycod/seed_{seed}/best.pt", map_location="cpu", weights_only=False)
            values = {
                **asdict(train_mod.full.TransformerPhysicalTrainConfig()),
                **ckpt_proto["cfg"], "device": "cuda", "blade_csv": str(blade_csv), "use_load_spectral_disk_cache": False,
            }
            cfg = train_mod.full.TransformerPhysicalTrainConfig(
                **{f.name: values[f.name] for f in fields(train_mod.full.TransformerPhysicalTrainConfig)}
            )
            model, _ = train_mod.full.build_training_model(
                cfg=cfg, registry=train_mod.full.build_physical_parameter_registry(enabled_params=cfg.enabled_params),
                geometry_dim=geo_b.feature_dim, dtype_core=torch.float64, device=device,
            )
            ck = torch.load(ck_p, map_location=device, weights_only=False)
            model.load_state_dict(ck["model_state_dict"], strict=True)
            _, te_df = eval_gamma_model(train_mod, model, te_c, geo_t, None, index, torch, tag, gam)
            rows.append({
                "variant": tag, "gamma": gam, "seed": seed,
                "u_S_XY_on_undamped": float(te_df["u_S_XY"].mean()),
                "v_S_XY_on_undamped": float(te_df["v_S_XY"].mean()),
                "a_nat_S_XY_on_undamped": float(te_df["a_nat_S_XY"].mean()),
                "a_hp_S_XY_on_undamped": float(te_df["a_S_XY"].mean()),
            })
            del model
            gc.collect()
            torch.cuda.empty_cache()

    df_x = pd.DataFrame(rows)
    df_x.to_csv(OUT_DIR / "cross_eval_d1_models_on_d0_truth.csv", index=False)
    print("\n=== CROSS-EVAL: damp_type=1 PhyCoD checkpoints evaluated on damp_type=0 undamped truth ===", flush=True)
    for tag, g in df_x.groupby("variant"):
        print(f"  {tag}: u_S_XY={g['u_S_XY_on_undamped'].mean():.3f}+/-{g['u_S_XY_on_undamped'].std(ddof=1):.3f} | "
              f"v_S_XY={g['v_S_XY_on_undamped'].mean():.3f} | a_hp={g['a_hp_S_XY_on_undamped'].mean():.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("audit_only", "cross_eval_only", "train_one_seed", "full"), default="audit_only")
    ap.add_argument("--epochs", type=int, default=20)
    args = ap.parse_args()

    t0 = time.perf_counter()
    audit = audit_original_damping_matrices()
    print(f"[DAMPING AUDIT] orig_damp_type={audit['orig_damp_type']}, 2*pi*f*mu_max(0.5Hz)={audit['ratio_2pi_f_mumax_at_0p50Hz_pct']:.3f}%, entries={len(audit['nonzero_offdiag_Bs_entries'])}", flush=True)
    if args.mode == "audit_only":
        print(f"[AUDIT ONLY COMPLETE] Saved damping_operator_audit.json -> {OUT_DIR}", flush=True)
        return
    if args.mode == "cross_eval_only":
        cross_eval_damped_models_on_undamped_truth()
        print(f"\n[CROSS EVAL COMPLETE] Elapsed: {(time.perf_counter()-t0)/60:.2f} min -> {OUT_DIR}", flush=True)
        return
    generate_undamped_datasets(workers=10)
    compare_damped_vs_undamped_trajectories()
    cross_eval_damped_models_on_undamped_truth()
    if args.mode in ("train_one_seed", "full"):
        if args.mode == "train_one_seed":
            global SEEDS
            SEEDS = [20240517]
        run_undamped_adaptation(epochs=args.epochs)
    print(f"\n[ALL DONE ({args.mode})] Elapsed: {(time.perf_counter()-t0)/60:.2f} min -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
