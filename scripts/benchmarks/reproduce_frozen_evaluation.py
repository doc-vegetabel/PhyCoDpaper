"""Standalone frozen-checkpoint & load-hash verification for Zenodo Archives 01--05.

Designed to run directly on an extracted public release directory containing:
  - Archive 01 (`configs/`, `src/`, `scripts/`, `source_data/`)
  - Archive 03 (`beamdyn_inputs/`, `metrics/`)  [required for `--mode loads` and `--mode all`]
  - Archives 02, 04, 05 (`checkpoints/`, `trajectories_nrel5mw/`,
    `trajectories_native_accel_12digit/`, `trajectories_iea_cross_blade/`) [required for `--mode replay` and `--mode all`]

Does NOT require private manifests, original OpenFAST `.dat` blade definitions,
or re-training. Works on either CPU or CUDA GPU.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, fields
import hashlib
import json
import os
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["TORCHDYNAMO_DISABLE"] = "1"
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import pandas as pd

from src.student.load_adapter import build_student_force_history_from_multits
from spectral_cache_utils import f_raw_sha256


def _install_dynamo_stub() -> None:
    if "torch._dynamo" not in sys.modules:
        stub = types.ModuleType("torch._dynamo")
        stub.disable = lambda fn=None, recursive=True: (fn if fn is not None else (lambda f: f))
        stub.graph_break = lambda: None
        stub.is_compiling = lambda: False
        sys.modules["torch._dynamo"] = stub


def verify_iea_load_hashes() -> None:
    """Regenerate all 120 IEA 10/15/22-MW DAT & F_raw arrays and assert 120/120 SHA-256 parity."""
    from run_cross_blade_suite import make_20_cases, write_load_dat
    from iea_fewshot_case_generator import make_disjoint_iea15_cases

    man_p = ROOT / "configs" / "splits_manifest_iea_cross_blade.csv"
    df = pd.read_csv(man_p)
    etas_48 = np.linspace(0.0, 1.0, 49)[1:]
    blade_seeds = {"iea10mw": 20261010, "iea15mw": 20261515, "iea22mw": 20262222}
    matched = 0
    total = 0

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        for blade in ("iea10mw", "iea15mw", "iea22mw"):
            meta_p = ROOT / "beamdyn_inputs" / blade / "blade_meta.json"
            if not meta_p.exists():
                raise FileNotFoundError(
                    f"Missing {meta_p}. Extract Zenodo Archive 03 into the repository root first."
                )
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            specs: list[tuple[str, list]] = [
                ("test20", make_20_cases(blade, etas_48, meta, rng_seed=blade_seeds[blade])),
            ]
            if blade == "iea15mw":
                specs.append(("train24", make_disjoint_iea15_cases(etas_48, meta, n_sweep=12, n_rand=12, prefix="fs_train", seed=20269001)))
                specs.append(("valid6", make_disjoint_iea15_cases(etas_48, meta, n_sweep=3, n_rand=3, prefix="fs_valid", seed=20269002)))
            elif blade == "iea22mw":
                specs.append(("train24", make_disjoint_iea15_cases(etas_48, meta, n_sweep=12, n_rand=12, prefix="fs22_train", seed=20269201)))
                specs.append(("valid6", make_disjoint_iea15_cases(etas_48, meta, n_sweep=3, n_rand=3, prefix="fs22_valid", seed=20269202)))

            for split_name, cases in specs:
                tip_eta = 1.0 if (blade in {"iea10mw", "iea15mw"} and split_name == "test20") else 0.999
                sub = df[(df["blade"] == blade) & (df["split"] == split_name)].set_index("case_id")
                for cname, _fam, t_grid, F_raw in cases:
                    total += 1
                    dat_p = tdir / f"{cname}.dat"
                    write_load_dat(dat_p, etas_48, t_grid, F_raw, tip_eta=tip_eta)
                    # Map written DAT onto the 48 free nodes exactly as run_student_case does
                    f_mapped, _ = build_student_force_history_from_multits(
                        time_array=t_grid,
                        n_dofs_full=288,
                        free_node_eta=etas_48,
                        load_file=dat_p,
                    )
                    got_sha = f_raw_sha256(f_mapped)
                    exp_sha = str(sub.loc[cname, "load_sha256"])
                    if got_sha != exp_sha:
                        raise RuntimeError(
                            f"IEA load SHA-256 mismatch on ({blade}, {split_name}, {cname}): "
                            f"expected {exp_sha}, got {got_sha}"
                        )
                    matched += 1
    print(f"[PASS LOADS] Verified {matched}/{total} IEA 10/15/22-MW load SHA-256 fingerprints against manifest.")


def _cd_accel(u: np.ndarray, dt: float = 0.01) -> np.ndarray:
    return np.gradient(np.gradient(u, dt, axis=0, edge_order=2), dt, axis=0, edge_order=2)


def _sxy_score(pred: np.ndarray, ref: np.ndarray, base: np.ndarray, t_slice: slice = slice(None)) -> float:
    """Exact manuscript weighted MSE ratio S_XY = 0.6*S_X + 0.4*S_Y with 0.4*full + 0.4*last5 + 0.2*tip."""
    if not (np.all(np.isfinite(pred)) and np.all(np.isfinite(ref)) and np.all(np.isfinite(base))):
        raise RuntimeError("Non-finite values detected in prediction, reference, or baseline trajectory!")
    x_idx = np.arange(0, pred.shape[1], 6)
    y_idx = np.arange(1, pred.shape[1], 6)
    p, r, b = pred[t_slice], ref[t_slice], base[t_slice]
    if p.shape[0] == 0:
        raise RuntimeError(f"Empty evaluation window for slice {t_slice}!")
    def _dir_score(idx: np.ndarray) -> float:
        r_full = float(np.mean((p[:, idx] - r[:, idx]) ** 2) / max(np.mean((b[:, idx] - r[:, idx]) ** 2), 1e-18))
        r_l5 = float(np.mean((p[:, idx[-5:]] - r[:, idx[-5:]]) ** 2) / max(np.mean((b[:, idx[-5:]] - r[:, idx[-5:]]) ** 2), 1e-18))
        r_tip = float(np.mean((p[:, idx[-1:]] - r[:, idx[-1:]]) ** 2) / max(np.mean((b[:, idx[-1:]] - r[:, idx[-1:]]) ** 2), 1e-18))
        return 0.4 * r_full + 0.4 * r_l5 + 0.2 * r_tip
    val = 0.6 * _dir_score(x_idx) + 0.4 * _dir_score(y_idx)
    if not np.isfinite(val):
        raise RuntimeError(f"Computed non-finite S_XY score: {val}")
    return val


def _build_phycod_from_ckpt(ckpt_path: Path, blade_csv: Path, proto_cfg: dict, device, torch):
    from scripts.benchmarks import train_transformer_physical_params_torch_only_alpha as full
    from scripts.benchmarks import train_fullorder_residual_baseline as residual

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_dict = ckpt.get("cfg", proto_cfg)
    values = {
        **asdict(full.TransformerPhysicalTrainConfig()),
        **cfg_dict,
        "device": str(device),
        "blade_csv": str(blade_csv),
        "use_load_spectral_disk_cache": False,
    }
    cfg = full.TransformerPhysicalTrainConfig(
        **{f.name: values[f.name] for f in fields(full.TransformerPhysicalTrainConfig)}
    )
    geo_b = residual.build_blade_geometry_features(
        residual.BladeGeometryFeatureConfig(
            blade_csv=str(blade_csv),
            twist_column=str(getattr(cfg, "base_phi_twist_column", "initial_twist_deg")),
            phi_sign=float(getattr(cfg, "base_phi_sign", -1.0)),
            exclude_root_station=True,
        )
    )
    geo_t = torch.as_tensor(geo_b.features, dtype=torch.float32, device=device)
    model, _ = full.build_training_model(
        cfg=cfg,
        registry=full.build_physical_parameter_registry(enabled_params=cfg.enabled_params),
        geometry_dim=geo_b.feature_dim,
        dtype_core=torch.float64,
        device=device,
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    return model, cfg, geo_t, residual


def _forward_cases_batched(model, cfg, geo_t, residual, npz_paths: list[Path], device, torch, batch_size: int = 8):
    """Run batched PhyCoD forward evaluation across a list of .npz trajectories (exact parity, fast on GPU/CPU)."""
    def _g(name: str, default):
        v = getattr(cfg, name, None)
        return default if v is None else v
    results = []
    for s0 in range(0, len(npz_paths), batch_size):
        chunk_p = npz_paths[s0:s0 + batch_size]
        zs = [np.load(p) for p in chunk_p]
        u_s = torch.as_tensor(np.stack([z["u_base"] for z in zs], axis=0), dtype=torch.float64, device=device)
        v_s = torch.as_tensor(np.stack([z["v_base"] for z in zs], axis=0), dtype=torch.float64, device=device)
        a_s = torch.as_tensor(np.stack([z["a_base"] for z in zs], axis=0), dtype=torch.float64, device=device)
        F_raw = torch.as_tensor(np.stack([z["F_raw"] for z in zs], axis=0), dtype=torch.float64, device=device)
        with torch.inference_mode():
            sp = residual.compute_causal_load_spectral_features_from_force(
                F=F_raw.float(),
                n_nodes=48,
                dof_per_node=6,
                window_size=int(_g("load_spectral_window_size", 192)),
                dt=0.01,
                freq_min=float(_g("load_spectral_freq_min", 0.05)),
                freq_max=float(_g("load_spectral_freq_max", 5.0)),
                bands=str(_g("load_spectral_bands", "0.05-0.20,0.20-0.45,0.45-0.80,0.80-1.50,1.50-5.00")),
                observations=str(_g("load_spectral_observations", "tip,last5,mean")),
                last_k=int(_g("load_spectral_last_k", 5)),
                active_rel_threshold=float(_g("load_spectral_active_rel_threshold", 0.001)),
                active_abs_threshold=float(_g("load_spectral_active_abs_threshold", 1e-12)),
            ).to(device=device, dtype=torch.float32)
            out = model(
                u_static=u_s,
                v_static=v_s,
                a_static=a_s,
                F=F_raw,
                geometry_features=geo_t,
                load_spectral_features=sp,
                u0=u_s[:, 0, :].float(),
                v0=v_s[:, 0, :].float(),
                a0=a_s[:, 0, :].float(),
            )
        u_preds = out.u_pred.detach().cpu().numpy().astype(np.float64)
        a_preds = out.a_pred.detach().cpu().numpy().astype(np.float64) if hasattr(out, "a_pred") and out.a_pred is not None else None
        for i, (p, z) in enumerate(zip(chunk_p, zs)):
            results.append((p, u_preds[i], (a_preds[i] if a_preds is not None else None), z))
    return results


def verify_frozen_replay(seed: int, device_str: str, max_cases: int | None) -> None:
    """Replay frozen PhyCoD checkpoints across Archives 02/04/05 and assert parity with Archive 03 metrics."""
    _install_dynamo_stub()
    import torch

    device = torch.device("cuda" if (device_str == "cuda" and torch.cuda.is_available()) else "cpu")
    proto = json.loads((ROOT / "configs/training_protocol_nrel5mw.json").read_text(encoding="utf-8"))
    proto_cfg = proto["config"]

    # 1. NREL 5-MW 20-s continuation (1,000-pt slice(1001, None))
    ckpt_5mw = ROOT / f"checkpoints/nrel5mw_core/phycod/seed_{seed}/best.pt"
    cont_dir = ROOT / "trajectories_nrel5mw/continuation20s"
    if not ckpt_5mw.exists() or not cont_dir.exists():
        raise FileNotFoundError(
            "Missing Archive 02 (`checkpoints/`) or Archive 04 (`trajectories_nrel5mw/`). "
            "Extract Archives 02, 03, 04, and 05 into the repository root to run `--mode replay`."
        )
    m5, cfg5, geo5, residual = _build_phycod_from_ckpt(
        ckpt_5mw, ROOT / "configs/blades/nrel5mw_blade_49stations.csv", proto_cfg, device, torch
    )
    cont_npzs = sorted(cont_dir.glob("*.npz"))
    if max_cases is None:
        if len(cont_npzs) != 5:
            raise RuntimeError(f"Expected 5 NREL 20-s continuation trajectories in {cont_dir}, found {len(cont_npzs)}")
    else:
        if len(cont_npzs) == 0:
            raise RuntimeError(f"No NREL 20-s continuation trajectories found in {cont_dir}")
        cont_npzs = cont_npzs[:max_cases]
    u20_list = []
    for _p, up, _ap, z in _forward_cases_batched(m5, cfg5, geo5, residual, cont_npzs, device, torch, batch_size=5):
        u20_list.append(_sxy_score(up, z["u_teacher"].astype(np.float64), z["u_base"].astype(np.float64), t_slice=slice(1001, None)))
    if not u20_list or not np.all(np.isfinite(u20_list)):
        raise RuntimeError("Empty or non-finite NREL 20-s replay scores!")
    if max_cases is None:
        df_six = pd.read_csv(ROOT / "metrics/six_model_benchmark/comparators/six_model_by_seed.csv")
        ref_u20 = float(df_six[(df_six["split"] == "continuation20s_10_20s") & (df_six["model"] == "PhyCoD") & (df_six["seed"] == seed)]["u_S_XY"].iloc[0])
        diff = abs(float(np.mean(u20_list)) - ref_u20)
        if not np.isfinite(diff) or diff > 1e-4:
            raise RuntimeError(f"NREL 20-s replay mismatch (seed={seed}): got {np.mean(u20_list):.6f}, ref {ref_u20:.6f}")
        print(f"[PASS REPLAY] NREL 5-MW 20-s (1,000-pt, seed={seed}): u_S_XY={np.mean(u20_list):.6f} vs archived {ref_u20:.6f} (diff={diff:.2e})")
    else:
        print(f"[PASS REPLAY] NREL 5-MW 20-s ({len(cont_npzs)} cases, seed={seed}): mean u_S_XY={np.mean(u20_list):.6f}")

    # 2. IEA 15-MW few-shot (phycod_ep20) + 12-digit ES20.12E3 gamma=+1.0 native acceleration
    ckpt_15 = ROOT / f"checkpoints/iea15mw_fewshot/phycod_ep20/seed_{seed}/best.pt"
    iea15_dir = ROOT / "trajectories_iea_cross_blade/iea15mw"
    hp12_dir = ROOT / "trajectories_native_accel_12digit/iea15mw_hp12_test20"
    if not ckpt_15.exists() or not iea15_dir.exists() or not hp12_dir.exists():
        raise FileNotFoundError("Missing Archive 02/04/05 IEA 15-MW checkpoints or 12-digit trajectories.")
    m15, cfg15, geo15, _ = _build_phycod_from_ckpt(
        ckpt_15, ROOT / "configs/blades/iea15mw_blade_49stations.csv", proto_cfg, device, torch
    )
    df_g = pd.read_csv(ROOT / "metrics/sectional_coupling_intervention/five_gamma_damped/causal_intervention_by_case.csv")
    df_g_s = df_g[(df_g["variant"] == "gp1p00") & (df_g["seed"] == seed)].set_index("case_name")
    p15s = sorted(iea15_dir.glob("*.npz"))
    if max_cases is None:
        if len(p15s) != 20 or set(p.stem for p in p15s) != set(df_g_s.index):
            raise RuntimeError(f"IEA 15-MW test20 trajectory set mismatch: found {len(p15s)} files vs {len(df_g_s)} reference rows")
    else:
        if len(p15s) == 0:
            raise RuntimeError(f"No IEA 15-MW trajectories found in {iea15_dir}")
        p15s = p15s[:max_cases]
    max_du = max_dahp = max_danat = 0.0
    n_checked_15 = 0
    for p, up, ap, z in _forward_cases_batched(m15, cfg15, geo15, residual, p15s, device, torch, batch_size=10):
        hd = np.load(hp12_dir / p.name)
        if str(hd["outfmt"].item()) != "ES20.12E3":
            raise RuntimeError(f"Expected ES20.12E3 in {p.name}, got {hd['outfmt']!r}")
        u_hp = np.asarray(hd["u_teacher_fp64"], dtype=np.float64)
        a_nat = np.asarray(hd["a_native"], dtype=np.float64)
        ub = np.asarray(z["u_base"], dtype=np.float64)
        u_sc = _sxy_score(up, np.asarray(z["u_teacher"], dtype=np.float64), ub)
        ap_cd = _cd_accel(up)
        ab_cd = _cd_accel(ub)
        ahp_sc = _sxy_score(ap_cd, _cd_accel(u_hp), ab_cd)
        anat_sc = _sxy_score(ap_cd, a_nat, ab_cd)
        r = df_g_s.loc[p.stem]
        du, dahp, danat = abs(u_sc - float(r["u_S_XY"])), abs(ahp_sc - float(r["a_hp_diff_S_XY"])), abs(anat_sc - float(r["a_nat_S_XY"]))
        if not (np.isfinite(du) and np.isfinite(dahp) and np.isfinite(danat)):
            raise RuntimeError(f"Non-finite error diff on IEA 15-MW case {p.stem}")
        max_du, max_dahp, max_danat = max(max_du, du), max(max_dahp, dahp), max(max_danat, danat)
        n_checked_15 += 1
    if n_checked_15 != len(p15s) or max(max_du, max_dahp, max_danat) > 5e-4:
        raise RuntimeError(f"IEA 15-MW gp1p00 12-digit replay mismatch: n={n_checked_15}, du={max_du:.2e}, dahp={max_dahp:.2e}, danat={max_danat:.2e}")
    print(f"[PASS REPLAY] IEA 15-MW gp1p00 12-digit ({len(p15s)} cases, seed={seed}): max|du|={max_du:.2e}, max|da_hp|={max_dahp:.2e}, max|da_nat|={max_danat:.2e}")

    # 3. IEA 22-MW few-shot (phycod)
    ckpt_22 = ROOT / f"checkpoints/iea22mw_fewshot/phycod/seed_{seed}/best.pt"
    iea22_dir = ROOT / "trajectories_iea_cross_blade/iea22mw"
    if not ckpt_22.exists() or not iea22_dir.exists():
        raise FileNotFoundError("Missing Archive 02/05 IEA 22-MW checkpoints or trajectories.")
    m22, cfg22, geo22, _ = _build_phycod_from_ckpt(
        ckpt_22, ROOT / "configs/blades/iea22mw_blade_49stations.csv", proto_cfg, device, torch
    )
    df_22 = pd.read_csv(ROOT / "metrics/cross_blade_iea10_15_22mw/iea22mw_fewshot/iea22mw_fewshot_by_case.csv")
    df_22_s = df_22[(df_22["model"] == "PhyCoD") & (df_22["seed"] == seed)].set_index("case_name")
    p22s = sorted(iea22_dir.glob("*.npz"))
    if max_cases is None:
        if len(p22s) != 20 or set(p.stem for p in p22s) != set(df_22_s.index):
            raise RuntimeError(f"IEA 22-MW test20 trajectory set mismatch: found {len(p22s)} files vs {len(df_22_s)} reference rows")
    else:
        if len(p22s) == 0:
            raise RuntimeError(f"No IEA 22-MW trajectories found in {iea22_dir}")
        p22s = p22s[:max_cases]
    max_du22 = 0.0
    n_checked_22 = 0
    for p, up, _ap, z in _forward_cases_batched(m22, cfg22, geo22, residual, p22s, device, torch, batch_size=10):
        u_sc = _sxy_score(up, np.asarray(z["u_teacher"], dtype=np.float64), np.asarray(z["u_base"], dtype=np.float64))
        du22 = abs(u_sc - float(df_22_s.loc[p.stem, "u_S_XY"]))
        if not np.isfinite(du22):
            raise RuntimeError(f"Non-finite error diff on IEA 22-MW case {p.stem}")
        max_du22 = max(max_du22, du22)
        n_checked_22 += 1
    if n_checked_22 != len(p22s) or max_du22 > 5e-4:
        raise RuntimeError(f"IEA 22-MW replay mismatch: n={n_checked_22}, max|du|={max_du22:.2e}")
    print(f"[PASS REPLAY] IEA 22-MW phycod ({len(p22s)} cases, seed={seed}): max|du|={max_du22:.2e}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify IEA load hashes (01+03) and replay frozen PhyCoD checkpoints (01--05).")
    ap.add_argument("--mode", choices=("all", "loads", "replay"), default="all")
    ap.add_argument("--seed", type=int, default=20240517, choices=(20240515, 20240516, 20240517))
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--max-cases", type=int, default=None, help="Optional cap per split for rapid smoke checks.")
    args = ap.parse_args()

    if args.mode in ("all", "loads"):
        verify_iea_load_hashes()
    if args.mode in ("all", "replay"):
        verify_frozen_replay(seed=args.seed, device_str=args.device, max_cases=args.max_cases)
    print("[ALL FROZEN VERIFICATION CHECKS PASSED!]")


if __name__ == "__main__":
    main()
