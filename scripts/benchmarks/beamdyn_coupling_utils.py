"""Sectional-Coupling Sensitivity Utility: Controlled IEA 15-MW sectional off-diagonal stiffness-coupling intervention.

Fixes blade geometry, mass, damping, linear EB baseline, and applied loads identically while scaling
ONLY the off-diagonal entries of the 49-station 6x6 BeamDyn sectional stiffness matrices:
    K_sec(gamma) = diag(K_sec) + gamma * offdiag(K_sec),   gamma in {0.0, 0.25, 0.5, 0.75, 1.0}
Plus one diagnostic control (gamma=0.0, zero prebend kp_xr=0) to isolate sectional coupling vs prebend.

Runs 4 representative IEA 15-MW test cases (2 sweep + 2 random) in parallel on CPU (~20 s), then checks:
  1. True physical stiffness-coordinate shift theta*(gamma) (static 3-coord fit to BeamDyn truth)
  2. Zero-shot NREL 5-MW PhyCoD S_XY(gamma) across gamma=0..1!
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["TORCHDYNAMO_DISABLE"] = "1"
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "benchmarks"))
sys.path.insert(0, str(ROOT / "scripts" / "benchmarks"))

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from run_cross_blade_suite import BD_EXE, OUT_P3
from src.teacher.beamdyn_teacher_adapter import (
    BeamDynTeacherCaseConfig, run_teacher_case_beamdyn, load_teacher_6dof_response, resample_response_to_time_grid,
)

IEA15_DIR = OUT_P3 / "iea15mw"
OUT_DIR = ROOT / "metrics" / "sectional_coupling_intervention" / "sensitivity_subset"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def write_modified_beamdyn_blade(src_blade: Path, dst_blade: Path, gamma: float) -> dict:
    """Scale ONLY off-diagonal terms of each 6x6 sectional stiffness matrix by `gamma` while leaving
    all diagonal stiffness entries, all 6x6 mass matrices, and damping identical.
    Verifies strict SPD at every station.
    """
    lines = src_blade.read_text(encoding="utf-8").splitlines()
    out_lines = []
    i = 0
    n_stations = 0
    min_eig_ratio = float("inf")
    max_offdiag_rel = 0.0

    # Copy header through "Distributed Properties"
    while i < len(lines):
        out_lines.append(lines[i])
        if "Distributed Properties" in lines[i]:
            i += 1
            break
        i += 1

    while i < len(lines):
        # Skip blank lines before station eta
        if not lines[i].strip():
            out_lines.append(lines[i])
            i += 1
            continue
        # Station eta line
        out_lines.append(lines[i])
        i += 1
        # Next 6 non-empty lines are the 6x6 stiffness matrix
        K = np.zeros((6, 6), dtype=np.float64)
        for r in range(6):
            vals = [float(x) for x in lines[i].split()]
            assert len(vals) == 6, f"Expected 6 floats at line {i+1}, got {len(vals)}"
            K[r] = vals
            i += 1
        K_diag = np.diag(np.diag(K))
        K_off = K - K_diag
        K_new = K_diag + float(gamma) * K_off
        # Symmetrize numerically and verify SPD
        K_new = 0.5 * (K_new + K_new.T)
        eigs = np.linalg.eigvalsh(K_new)
        assert eigs[0] > 0, f"Non-SPD stiffness at station {n_stations} for gamma={gamma}: min_eig={eigs[0]}"
        min_eig_ratio = min(min_eig_ratio, float(eigs[0] / np.min(np.diag(K_new))))
        max_offdiag_rel = max(max_offdiag_rel, float(np.max(np.abs(K_off)) / max(np.max(np.diag(K)), 1e-30)))
        for r in range(6):
            out_lines.append("  " + " ".join(f"{v:.10e}" for v in K_new[r]))
        # Blank line after stiffness matrix
        while i < len(lines) and not lines[i].strip():
            out_lines.append(lines[i])
            i += 1
        # Next 6 lines are the 6x6 mass matrix — copy verbatim!
        for r in range(6):
            out_lines.append(lines[i])
            i += 1
        n_stations += 1

    assert n_stations == 49, f"Expected 49 stations, parsed {n_stations}"
    dst_blade.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return {"gamma": gamma, "n_stations": n_stations, "min_eig_over_min_diag": min_eig_ratio, "orig_max_offdiag_rel": max_offdiag_rel}


def write_modified_primary_and_driver(src_bd_dir: Path, dst_bd_dir: Path, blade_filename: str, zero_prebend: bool = False):
    dst_bd_dir.mkdir(parents=True, exist_ok=True)
    # 1. Primary file: point BldFile to blade_filename, use ES20.12E3, optionally zero kp_xr prebend
    p_lines = (src_bd_dir / "bd_primary_iea15mw.inp").read_text(encoding="utf-8").splitlines()
    out_p = []
    in_kp = False
    kp_seen = 0
    for ln in p_lines:
        if "BldFile" in ln:
            out_p.append(f'"{blade_filename}"    BldFile - Name of file containing properties for blade')
            continue
        if "OutFmt" in ln:
            out_p.append('"ES20.12E3"   OutFmt          - Format used for text tabular output')
            continue
        if zero_prebend and "kp_xr" in ln and "initial_twist" in ln:
            in_kp = True
            out_p.append(ln)
            continue
        if in_kp:
            parts = ln.split()
            if len(parts) == 4 and parts[0][0] in "-+0123456789.":
                # Zero kp_xr (prebend) while keeping kp_yr, kp_zr, initial_twist identical
                out_p.append(f" 0.0000000e+00  {parts[1]}  {parts[2]}  {parts[3]}")
                kp_seen += 1
                if kp_seen >= 49:
                    in_kp = False
                continue
        out_p.append(ln)
    (dst_bd_dir / "bd_primary_iea15mw.inp").write_text("\n".join(out_p) + "\n", encoding="utf-8")
    # 2. Driver file: copy verbatim
    (dst_bd_dir / "bd_driver_dynamic_iea15mw.inp").write_text(
        (src_bd_dir / "bd_driver_dynamic_iea15mw.inp").read_text(encoding="utf-8"), encoding="utf-8"
    )


def _run_one_bd(job: tuple):
    tag, cname, bd_dir_str, load_path_str, out_npz_str = job
    out_npz = Path(out_npz_str)
    if out_npz.exists():
        return tag, cname, "cached"
    bd_out = out_npz.parent / f"bd_{cname}"
    bd_out.mkdir(parents=True, exist_ok=True)
    t_cfg = BeamDynTeacherCaseConfig(
        case_name=cname, teacher_exe=str(BD_EXE),
        template_inp=str(Path(bd_dir_str) / "bd_driver_dynamic_iea15mw.inp"),
        output_dir=str(bd_out), use_time_series_load=True,
        t_initial=0.0, t_final=10.0, dt=0.002,
        time_series_load_file=load_path_str, keep_temp_inp=False,
    )
    res = run_teacher_case_beamdyn(t_cfg)
    t_grid = np.linspace(0.0, 10.0, 1001)
    t_t, u_raw, _ = load_teacher_6dof_response(out_path=Path(res["out"]).resolve(), node_start=2, node_end=49, demean=False)
    u_teacher = resample_response_to_time_grid(np.asarray(t_t, float), np.asarray(u_raw, float), t_grid)
    u_teacher = u_teacher - u_teacher[:1]
    np.savez_compressed(out_npz, time=t_grid, u_teacher=u_teacher)
    return tag, cname, "ok"


def main():
    t0 = time.perf_counter()
    # Select 4 representative IEA 15-MW test cases (2 sweep + 2 random)
    test_cases_sel = [
        "iea15mw_sweep_03_res_outer",
        "iea15mw_sweep_05_res_lin",
        "iea15mw_rand_02_burst",
        "iea15mw_rand_04_burst",
    ]
    variants = [
        ("g0p00_noprebend", 0.00, True),
        ("g0p00", 0.00, False),
        ("g0p25", 0.25, False),
        ("g0p50", 0.50, False),
        ("g0p75", 0.75, False),
        ("g1p00", 1.00, False),
    ]

    src_bd = ROOT / "beamdyn_inputs" / "iea15mw"
    jobs = []
    for tag, gam, zpb in variants:
        vdir = OUT_DIR / tag
        bd_dir = vdir / "beamdyn"
        bd_dir.mkdir(parents=True, exist_ok=True)
        info = write_modified_beamdyn_blade(src_bd / "iea15mw_blade.inp", bd_dir / "iea15mw_blade.inp", gam)
        write_modified_primary_and_driver(src_bd, bd_dir, "iea15mw_blade.inp", zero_prebend=zpb)
        if tag in ("g0p00", "g1p00"):
            print(f"  Prepared {tag}: {info}", flush=True)
        for cname in test_cases_sel:
            load_p = IEA15_DIR / "cases" / f"{cname}.dat"
            assert load_p.exists(), load_p
            jobs.append((tag, cname, str(bd_dir), str(load_p), str(vdir / f"{cname}_truth.npz")))

    print(f"Running {len(jobs)} BeamDyn coupling-sweep simulations in parallel (4 workers)...", flush=True)
    with ProcessPoolExecutor(max_workers=4) as ex:
        for tag, cname, st in ex.map(_run_one_bd, jobs):
            pass
    print(f"All {len(jobs)} BeamDyn simulations finished in {time.perf_counter()-t0:.1f}s!", flush=True)

    # Now evaluate Static-3Coord true stiffness shift theta*(gamma) & 5-MW Zero-Shot PhyCoD on GPU
    import finalize_and_verify_nrel5mw as final
    from dataclasses import asdict, fields
    from static_prefix_geo_controls import batched_constant_k_newmark

    train_mod, device = final.runtime()
    torch = train_mod.torch
    meta = json.loads((IEA15_DIR / "blade_meta.json").read_text(encoding="utf-8"))
    blade_csv = str(meta["blade_csv"])

    # Load frozen 5-MW PhyCoD seed 20240517 re-assembled on IEA 15-MW core
    ckpt = torch.load(final.OUT / "00_protocol/models/phycod/seed_20240517/best.pt", map_location="cpu", weights_only=False)
    values = {**asdict(train_mod.full.TransformerPhysicalTrainConfig()), **ckpt["cfg"],
              "device": "cuda", "blade_csv": blade_csv, "use_load_spectral_disk_cache": False}
    cfg = train_mod.full.TransformerPhysicalTrainConfig(**{f.name: values[f.name] for f in fields(train_mod.full.TransformerPhysicalTrainConfig)})
    geo_b = train_mod.residual.build_blade_geometry_features(train_mod.residual.BladeGeometryFeatureConfig(
        blade_csv=blade_csv, twist_column="initial_twist_deg", phi_sign=-1.0, exclude_root_station=True
    ))
    geo_t = torch.as_tensor(geo_b.features, dtype=torch.float32, device=device)
    phy, _ = train_mod.full.build_training_model(
        cfg=cfg, registry=train_mod.full.build_physical_parameter_registry(enabled_params=cfg.enabled_params),
        geometry_dim=geo_b.feature_dim, dtype_core=torch.float64, device=device,
    )
    sd = {k: v for k, v in ckpt["model_state_dict"].items() if not k.startswith("physical_core.")}
    phy.load_state_dict(sd, strict=False)
    phy.eval()

    core = phy.physical_core
    M0, C0, K0 = core.M0.detach().to(torch.float64), core.C0.detach().to(torch.float64), core.K0.detach().to(torch.float64)
    Kx, Ky, Kxy = core.K_x_template.detach().to(torch.float64), core.K_y_template.detach().to(torch.float64), core.K_xy_template.detach().to(torch.float64)

    # Load baseline u_base, v_base, a_base, F_raw, F_spectral for the 4 cases via case-keyed v2 spectral cache
    from spectral_cache_utils import load_or_build_spectral_by_case
    import types as _types
    u_eb_list, v_eb_list, a_eb_list, F_list, _case_objs = [], [], [], [], []
    for cname in test_cases_sel:
        d = np.load(IEA15_DIR / "cases" / f"{cname}.npz")
        f_t = torch.as_tensor(d["F_raw"], dtype=torch.float64, device=device)
        u_eb_list.append(torch.as_tensor(d["u_base"], dtype=torch.float64, device=device))
        v_eb_list.append(torch.as_tensor(d["v_base"], dtype=torch.float64, device=device))
        a_eb_list.append(torch.as_tensor(d["a_base"], dtype=torch.float64, device=device))
        F_list.append(f_t)
        _case_objs.append(_types.SimpleNamespace(name=cname, F_raw=f_t))
    load_or_build_spectral_by_case(
        cases=_case_objs,
        cache_path=IEA15_DIR / "spectral_features_20cases_by_case.pt",
        compute_fn=train_mod.residual.compute_causal_load_spectral_features_from_force,
        base_args=cfg,
        device=device,
        torch_mod=torch,
        blade_id="iea15mw",
        split="test20",
        batch_size=12,
    )
    sp_list = [c.F_spectral.to(device=device, dtype=torch.float32) for c in _case_objs]

    u_eb_b = torch.stack(u_eb_list, dim=0)
    v_eb_b = torch.stack(v_eb_list, dim=0)
    a_eb_b = torch.stack(a_eb_list, dim=0)
    F_b = torch.stack(F_list, dim=0)
    sp_b = torch.stack(sp_list, dim=0)

    # Run 5-MW Zero-Shot PhyCoD ONCE (since its input is EB baseline + F, identical for all gamma!)
    with torch.inference_mode():
        out_zs = phy(
            u_static=u_eb_b.float(), v_static=v_eb_b.float(), a_static=a_eb_b.float(),
            F=F_b.float(), geometry_features=geo_t, load_spectral_features=sp_b,
        )
        u_zs = out_zs.u_pred.to(torch.float64)
        zs_ax = float(out_zs.theta[:, :, 0].mean().cpu())
        zs_ay = float(out_zs.theta[:, :, 1].mean().cpu())
        zs_axy = float(out_zs.theta[:, :, 2].mean().cpu())
        print(f"\n5-MW Zero-Shot PhyCoD predicted theta on IEA 15-MW EB inputs: [ax={zs_ax:+.4f}, ay={zs_ay:+.4f}, axy={zs_axy:+.4f}]")

    x_cols = torch.arange(0, 288, 6, device=device)
    y_cols = torch.arange(1, 288, 6, device=device)

    def sxy_batch(up, ur, ub):
        tot = 0.0
        out_d = {}
        for name, cols, w in (("X", x_cols, 0.6), ("Y", y_cols, 0.4)):
            p, r, b = up[:, :, cols], ur[:, :, cols], ub[:, :, cols]
            mf = ((p - r) ** 2).mean(dim=(1, 2)) / ((b - r) ** 2).mean(dim=(1, 2)).clamp_min(1e-12)
            ml = ((p[:, :, -5:] - r[:, :, -5:]) ** 2).mean(dim=(1, 2)) / ((b[:, :, -5:] - r[:, :, -5:]) ** 2).mean(dim=(1, 2)).clamp_min(1e-12)
            mt = ((p[:, :, -1] - r[:, :, -1]) ** 2).mean(dim=1) / ((b[:, :, -1] - r[:, :, -1]) ** 2).mean(dim=1).clamp_min(1e-12)
            s = float((0.4 * mf + 0.4 * ml + 0.2 * mt).mean().cpu())
            out_d[name] = s
            tot += w * s
        return tot, out_d["X"], out_d["Y"]

    print("\n================ SENSITIVITY RESULTS: IEA 15-MW SECTIONAL COUPLING INTERVENTION ================")
    rows = []
    bounds_np = np.array([0.25, 0.25, 0.20], dtype=np.float64)
    for tag, gam, zpb in variants:
        ur_list = [torch.as_tensor(np.load(OUT_DIR / tag / f"{cname}_truth.npz")["u_teacher"], dtype=torch.float64, device=device) for cname in test_cases_sel]
        ur_b = torch.stack(ur_list, dim=0)
        eb_rmse_x = float(torch.sqrt(((u_eb_b[:, :, x_cols] - ur_b[:, :, x_cols]) ** 2).mean()).cpu())
        eb_rmse_y = float(torch.sqrt(((u_eb_b[:, :, y_cols] - ur_b[:, :, y_cols]) ** 2).mean()).cpu())
        zs_xy, zs_x, zs_y = sxy_batch(u_zs, ur_b, u_eb_b)

        # Fit exact optimal static 3-coord theta*(gamma) to see TRUE physical stiffness shift!
        def obj(th):
            thc = np.clip(th, -bounds_np, bounds_np)
            with torch.no_grad():
                Ke = K0 + float(thc[0]) * Kx + float(thc[1]) * Ky + float(thc[2]) * Kxy
                up = batched_constant_k_newmark(M0, C0, Ke, F_b, u_eb_b[:, 0], v_eb_b[:, 0], a_eb_b[:, 0])
                s, _, _ = sxy_batch(up, ur_b, u_eb_b)
            return s

        res = minimize(obj, x0=np.array([0.0, 0.0, 0.0]), method="Powell",
                       bounds=[(-0.25, 0.25), (-0.25, 0.25), (-0.20, 0.20)],
                       options={"xtol": 5e-4, "ftol": 5e-4, "maxfev": 70})
        th_opt = np.clip(res.x, -bounds_np, bounds_np)
        rows.append({
            "variant": tag, "gamma": gam, "zero_prebend": zpb,
            "eb_rmse_X_m": eb_rmse_x, "eb_rmse_Y_m": eb_rmse_y,
            "zs5mw_S_XY": zs_xy, "zs5mw_S_X": zs_x, "zs5mw_S_Y": zs_y,
            "true_opt_ax": float(th_opt[0]), "true_opt_ay": float(th_opt[1]), "true_opt_axy": float(th_opt[2]),
            "static_opt_S_XY": float(res.fun),
        })
        print(
            f"  {tag:16s} (g={gam:.2f}, zpb={int(zpb)}) | EB_RMSE(X={eb_rmse_x:.3f}m, Y={eb_rmse_y:.3f}m) "
            f"| 5MW-ZS: S_XY={zs_xy:.3f} (X={zs_x:.3f}, Y={zs_y:.3f}) "
            f"| TRUE theta*=[ax={th_opt[0]:+.4f}, ay={th_opt[1]:+.4f}, axy={th_opt[2]:+.4f}] (stat_SXY={res.fun:.3f})",
            flush=True,
        )

    pd.DataFrame(rows).to_csv(OUT_DIR / "sensitivity_summary.csv", index=False)
    print(f"\n[SENSITIVITY DONE] Saved -> {OUT_DIR / 'sensitivity_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
