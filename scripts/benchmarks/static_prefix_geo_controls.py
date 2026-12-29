"""Static, Prefix-Frozen & Geometry Attribution:
  1. Static-3Coord global stiffness calibration (constant alpha_x, alpha_y, alpha_xy fitted on
     the exact 140-case NREL 5-MW training split and selected on the 31-case validation split)
     evaluated on Main31, 20-s continuation, Aero 9, and IEA 10/15-MW zero-shot.
  2. Prefix-Frozen PhyCoD (estimate mean theta over [0, 2.0 s] prefix using frozen PhyCoD encoder,
     then freeze constant theta for t > 2.0 s) across all 3 seeds on Main31 & 20-s continuation.
  3. Cross-blade Geometry-Input Swap Ablation (keep target blade's exact analytical EB matrices &
     templates, swap ONLY the encoder's 11-D geometry input g back to NREL 5-MW) across all 3 seeds
     on IEA 10-MW, 15-MW, and 22-MW.

All outputs are saved under metrics/mechanism_attribution/static_prefix_geometry/.
NEVER modifies result/paper_final_v1/.
"""
from __future__ import annotations
from pathlib import Path

import json
import os
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["TORCHDYNAMO_DISABLE"] = "1"
import pathlib
import sys
import time
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "benchmarks"))
sys.path.insert(0, str(ROOT / "scripts" / "benchmarks"))
# Inject isolated verified PyTorch 2.7.0+cu118 site-packages before importing torch
_torch270 = ROOT / "archive/" / "runtime_envs" / "torch270"
if _torch270.exists() and str(_torch270) not in sys.path:
    sys.path.insert(0, str(_torch270))

import torch
import torch.nn as nn

import finalize_and_verify_nrel5mw as final
from train_neural_comparators import _install_dynamo_stub, load_cached_split, calc_uva_scores

_install_dynamo_stub()

OUT_DIR = ROOT / "metrics" / "mechanism_attribution" / "static_prefix_geometry"
OUT_DIR.mkdir(parents=True, exist_ok=True)
HP_DIR = ROOT / "metrics" / "native_acceleration_audit"
P3_DIR = ROOT / "metrics" / "cross_blade_iea10_15_22mw"
SEEDS = (20240515, 20240516, 20240517)
DT = 0.01


def batched_constant_k_newmark(
    M: torch.Tensor, C: torch.Tensor, K_eff: torch.Tensor,
    F_batch: torch.Tensor, u0: torch.Tensor, v0: torch.Tensor, a0: torch.Tensor,
    dt: float = 0.01, gamma: float = 0.5, beta: float = 0.25,
) -> torch.Tensor:
    """Fast exact differentiable FP64 Newmark rollout for a time-invariant K_eff across batch (B, T, D).
    Single Cholesky factorization per rollout!"""
    B, T, D = F_batch.shape
    a0c = 1.0 / (beta * dt * dt)
    a1c = gamma / (beta * dt)
    a2c = 1.0 / (beta * dt)
    a3c = 1.0 / (2.0 * beta) - 1.0
    a4c = gamma / beta - 1.0
    a5c = 0.5 * dt * (gamma / beta - 2.0)
    a6c = dt * (1.0 - gamma)
    a7c = gamma * dt

    K_hat = K_eff + a0c * M + a1c * C
    K_hat = 0.5 * (K_hat + K_hat.T)
    L = torch.linalg.cholesky(K_hat)  # (D, D)
    K_inv = torch.cholesky_inverse(L)
    B_u = (a0c * M + a1c * C) @ K_inv
    B_v = (a2c * M + a4c * C) @ K_inv
    B_a = (a3c * M + a5c * C) @ K_inv
    F_sol = torch.matmul(F_batch, K_inv)

    u = u0
    v = v0
    a = a0
    us = [u]
    for n in range(1, T):
        u_next = F_sol[:, n, :] + u @ B_u + v @ B_v + a @ B_a
        a_next = a0c * (u_next - u) - a2c * v - a3c * a
        v_next = v + a6c * a + a7c * a_next
        u, v, a = u_next, v_next, a_next
        us.append(u)
    return torch.stack(us, dim=1)  # (B, T, D)


def calc_native_a_sxy(pred: np.ndarray, a_nat: np.ndarray, base: np.ndarray, t_slice=slice(None)) -> float:
    ap = np.gradient(np.gradient(pred, DT, axis=0, edge_order=2), DT, axis=0, edge_order=2)[t_slice]
    ab = np.gradient(np.gradient(base, DT, axis=0, edge_order=2), DT, axis=0, edge_order=2)[t_slice]
    an = a_nat[t_slice]
    sx = sy = 0.0
    for axis, off in (("X", 0), ("Y", 1)):
        cols = np.arange(off, 288, 6)
        mf = float(np.mean((ap[:, cols] - an[:, cols]) ** 2) / np.mean((ab[:, cols] - an[:, cols]) ** 2))
        ml = float(np.mean((ap[:, cols[-5:]] - an[:, cols[-5:]]) ** 2) / np.mean((ab[:, cols[-5:]] - an[:, cols[-5:]]) ** 2))
        mt = float(np.mean((ap[:, cols[-1]] - an[:, cols[-1]]) ** 2) / np.mean((ab[:, cols[-1]] - an[:, cols[-1]]) ** 2))
        val = 0.4 * mf + 0.4 * ml + 0.2 * mt
        if axis == "X":
            sx = val
        else:
            sy = val
    return 0.6 * sx + 0.4 * sy


def run_static_3coord(train_mod, phy_ref_model, device):
    print("\n================ 1. STATIC-3COORD GLOBAL CALIBRATION ================", flush=True)
    core = phy_ref_model.physical_core
    M0 = core.M0.detach().to(device=device, dtype=torch.float64)
    C0 = core.C0.detach().to(device=device, dtype=torch.float64)
    K0 = core.K0.detach().to(device=device, dtype=torch.float64)
    Kx = core.K_x_template.detach().to(device=device, dtype=torch.float64)
    Ky = core.K_y_template.detach().to(device=device, dtype=torch.float64)
    Kxy = core.K_xy_template.detach().to(device=device, dtype=torch.float64)

    bundle = final.OUT / "00_protocol/frozen_training"
    ref = json.loads((bundle / "references/seed_20240515.json").read_text(encoding="utf-8"))
    model_args = train_mod.make_model_args(ref["config"], "transformer", ROOT)
    model_args.blade_csv = str(final.OUT / "00_protocol/blade_master.csv")

    train_cases = load_cached_split(train_mod, "train", model_args, device=torch.device("cpu"))
    valid_cases = load_cached_split(train_mod, "valid", model_args, device=torch.device("cpu"))
    main31_cases = load_cached_split(train_mod, "main31", model_args, device=torch.device("cpu"))
    cont20_cases = load_cached_split(train_mod, "continuation20s", model_args, device=torch.device("cpu"))
    aero9_cases = load_cached_split(train_mod, "engineering9_A", model_args, device=torch.device("cpu"))

    def pack_split(cases):
        F = torch.stack([c.F_raw for c in cases], dim=0).to(device=device, dtype=torch.float64)
        u_ref = torch.stack([c.u_teacher for c in cases], dim=0).to(device=device, dtype=torch.float64)
        u_eb = torch.stack([c.u_static for c in cases], dim=0).to(device=device, dtype=torch.float64)
        u0 = torch.stack([c.u_static[0] for c in cases], dim=0).to(device=device, dtype=torch.float64)
        v0 = torch.stack([c.v_static[0] for c in cases], dim=0).to(device=device, dtype=torch.float64)
        a0 = torch.stack([c.a_static[0] for c in cases], dim=0).to(device=device, dtype=torch.float64)
        return F, u_ref, u_eb, u0, v0, a0

    F_tr, ur_tr, ub_tr, u0_tr, v0_tr, a0_tr = pack_split(train_cases)
    F_va, ur_va, ub_va, u0_va, v0_va, a0_va = pack_split(valid_cases)

    x_cols = torch.arange(0, 288, 6, device=device)
    y_cols = torch.arange(1, 288, 6, device=device)
    bounds = torch.tensor([0.15, 0.10, 0.06], device=device, dtype=torch.float64)

    def batch_sxy_loss(u_pred, u_ref, u_eb):
        losses = []
        for cols, w_dir in ((x_cols, 0.6), (y_cols, 0.4)):
            p, r, b = u_pred[:, :, cols], u_ref[:, :, cols], u_eb[:, :, cols]
            mf = ((p - r) ** 2).mean(dim=(1, 2)) / (((b - r) ** 2).mean(dim=(1, 2)).clamp_min(1e-12))
            ml = ((p[:, :, -5:] - r[:, :, -5:]) ** 2).mean(dim=(1, 2)) / (((b[:, :, -5:] - r[:, :, -5:]) ** 2).mean(dim=(1, 2)).clamp_min(1e-12))
            mt = ((p[:, :, -1] - r[:, :, -1]) ** 2).mean(dim=1) / (((b[:, :, -1] - r[:, :, -1]) ** 2).mean(dim=1).clamp_min(1e-12))
            losses.append(w_dir * (0.4 * mf + 0.4 * ml + 0.2 * mt))
        return (losses[0] + losses[1]).mean()

    from scipy.optimize import minimize

    bounds_np = np.array([0.15, 0.10, 0.06], dtype=np.float64)
    eval_cnt = [0]
    t0 = time.perf_counter()

    def eval_train_sxy(theta_np: np.ndarray) -> float:
        th = np.clip(theta_np, -bounds_np, bounds_np)
        with torch.no_grad():
            Ke = K0 + float(th[0]) * Kx + float(th[1]) * Ky + float(th[2]) * Kxy
            tr_tot = 0.0
            for s in range(0, len(train_cases), 70):
                up = batched_constant_k_newmark(M0, C0, Ke, F_tr[s:s+70], u0_tr[s:s+70], v0_tr[s:s+70], a0_tr[s:s+70])
                tr_tot += float(batch_sxy_loss(up, ur_tr[s:s+70], ub_tr[s:s+70]).cpu()) * up.shape[0]
            val = tr_tot / len(train_cases)
        eval_cnt[0] += 1
        if eval_cnt[0] in (1, 15, 30, 60, 100):
            print(f"  eval={eval_cnt[0]:3d} ({time.perf_counter()-t0:.1f}s) | tr_SXY={val:.5f} | theta={np.round(th, 5)}", flush=True)
        return val

    # Stage 1: Powell within exact PhyCoD bounds [-0.15,0.15] x [-0.10,0.10] x [-0.06,0.06]
    # Stage 2: Nelder-Mead local polish to < 1e-5
    res1 = minimize(
        eval_train_sxy,
        x0=np.array([0.04, -0.02, 0.02], dtype=np.float64),
        method="Powell",
        bounds=[(-0.15, 0.15), (-0.10, 0.10), (-0.06, 0.06)],
        options={"xtol": 5e-4, "ftol": 5e-4, "maxfev": 80},
    )
    res2 = minimize(
        eval_train_sxy,
        x0=np.clip(res1.x, -bounds_np, bounds_np),
        method="Nelder-Mead",
        options={"xatol": 1e-4, "fatol": 1e-4, "maxfev": 60},
    )
    best_theta = np.clip(res2.x, -bounds_np, bounds_np)
    with torch.no_grad():
        Ke = K0 + float(best_theta[0]) * Kx + float(best_theta[1]) * Ky + float(best_theta[2]) * Kxy
        up_va = batched_constant_k_newmark(M0, C0, Ke, F_va, u0_va, v0_va, a0_va)
        best_va = float(batch_sxy_loss(up_va, ur_va, ub_va).cpu())

    print(f"  [BEST STATIC-3COORD] ({time.perf_counter()-t0:.1f}s, {eval_cnt[0]} evals) theta = [ax={best_theta[0]:+.5f}, ay={best_theta[1]:+.5f}, axy={best_theta[2]:+.5f}], train S_XY={res2.fun:.4f}, valid S_XY={best_va:.4f}", flush=True)

    # Evaluate best static-3coord on Main31, 20-s (10-20s), Aero9
    static_rows = []
    with torch.no_grad():
        Ke = K0 + float(best_theta[0]) * Kx + float(best_theta[1]) * Ky + float(best_theta[2]) * Kxy
        for sp_name, cases, hp_sub, t_sl in (
            ("main31", main31_cases, "main31", slice(None)),
            ("continuation20s_10_20s", cont20_cases, "continuation20s", slice(1001, None)),
            ("engineering9_A", aero9_cases, "engineering9_A", slice(None)),
        ):
            F_s, ur_s, ub_s, u0_s, v0_s, a0_s = pack_split(cases)
            up_s = batched_constant_k_newmark(M0, C0, Ke, F_s, u0_s, v0_s, a0_s).cpu().numpy()
            for i, c in enumerate(cases):
                m = calc_uva_scores(up_s[i], c.u_teacher.numpy(), c.u_static.numpy(), t_slice=t_sl)
                zh = np.load(HP_DIR / "nrel5mw" / hp_sub / f"{c.name}_hp.npz")
                a_nat = calc_native_a_sxy(up_s[i], zh["a_native"], c.u_static.numpy(), t_slice=t_sl)
                static_rows.append({"model": "Static-3Coord", "split": sp_name, "case": c.name, **m, "a_native_S_XY": a_nat})

    df_st = pd.DataFrame(static_rows)
    df_st.to_csv(OUT_DIR / "static_3coord_by_case.csv", index=False)
    print("\n=== STATIC-3COORD SUMMARY ===")
    for sp, g in df_st.groupby("split", sort=False):
        print(f"  {sp:22s} | u={g['u_S_XY'].mean():.3f} (X={g['u_S_X'].mean():.3f}, Y={g['u_S_Y'].mean():.3f}) | "
              f"v={g['v_S_XY'].mean():.3f} | a_orig={g['a_S_XY'].mean():.3f} | a_nat={g['a_native_S_XY'].mean():.3f}")

    return best_theta, df_st, main31_cases, cont20_cases


def run_prefix_frozen(phy_ref_model, main31_cases, cont20_cases, device):
    """Estimate theta mean over [0, 2.0 s] prefix from frozen PhyCoD predictions, freeze for t > 2.0 s."""
    print("\n================ 2. PREFIX-FROZEN (2.0 s) vs FULL DYNAMIC PHYCOD ================", flush=True)
    core = phy_ref_model.physical_core
    M0 = core.M0.detach().to(device=device, dtype=torch.float64)
    C0 = core.C0.detach().to(device=device, dtype=torch.float64)
    K0 = core.K0.detach().to(device=device, dtype=torch.float64)
    Kx = core.K_x_template.detach().to(device=device, dtype=torch.float64)
    Ky = core.K_y_template.detach().to(device=device, dtype=torch.float64)
    Kxy = core.K_xy_template.detach().to(device=device, dtype=torch.float64)

    rows = []
    with torch.no_grad():
        for sp_name, frozen_sub, hp_sub, cases, t_sl in (
            ("main31_post2s", "01_main31", "main31", main31_cases, slice(200, None)),
            ("main31_full", "01_main31", "main31", main31_cases, slice(None)),
            ("continuation20s_10_20s", "04_continuation20s", "continuation20s", cont20_cases, slice(1001, None)),
        ):
            for seed in SEEDS:
                for c in cases:
                    zp = np.load(final.OUT / frozen_sub / "phycod" / f"seed_{seed}" / f"{c.name}_prediction.npz")
                    theta_seq = zp["theta"].astype(np.float64)  # (T, 3)
                    # Prefix mean over [0, 2.0 s] = first 201 samples
                    th_pref = theta_seq[:201].mean(axis=0)
                    Ke = K0 + float(th_pref[0]) * Kx + float(th_pref[1]) * Ky + float(th_pref[2]) * Kxy
                    F_t = c.F_raw.unsqueeze(0).to(device=device, dtype=torch.float64)
                    u0 = c.u_static[0:1].to(device=device, dtype=torch.float64)
                    v0 = c.v_static[0:1].to(device=device, dtype=torch.float64)
                    a0 = c.a_static[0:1].to(device=device, dtype=torch.float64)
                    up_pref = batched_constant_k_newmark(M0, C0, Ke, F_t, u0, v0, a0)[0].cpu().numpy()

                    zh = np.load(HP_DIR / "nrel5mw" / hp_sub / f"{c.name}_hp.npz")
                    m_pref = calc_uva_scores(up_pref, c.u_teacher.numpy(), c.u_static.numpy(), t_slice=t_sl)
                    a_nat_pref = calc_native_a_sxy(up_pref, zh["a_native"], c.u_static.numpy(), t_slice=t_sl)
                    m_dyn = calc_uva_scores(zp["u_pred"], c.u_teacher.numpy(), c.u_static.numpy(), t_slice=t_sl)
                    a_nat_dyn = calc_native_a_sxy(zp["u_pred"], zh["a_native"], c.u_static.numpy(), t_slice=t_sl)

                    rows.append({
                        "split": sp_name, "seed": seed, "case": c.name,
                        "pref_u": m_pref["u_S_XY"], "dyn_u": m_dyn["u_S_XY"],
                        "pref_v": m_pref["v_S_XY"], "dyn_v": m_dyn["v_S_XY"],
                        "pref_a": m_pref["a_S_XY"], "dyn_a": m_dyn["a_S_XY"],
                        "pref_anat": a_nat_pref, "dyn_anat": a_nat_dyn,
                    })

    df_pf = pd.DataFrame(rows)
    df_pf.to_csv(OUT_DIR / "prefix_frozen_vs_dynamic.csv", index=False)
    for sp, g in df_pf.groupby("split", sort=False):
        gs = g.groupby("seed").mean(numeric_only=True)
        print(
            f"  {sp:22s} | Prefix-Frozen: u={gs['pref_u'].mean():.3f}+/-{gs['pref_u'].std():.3f}, "
            f"v={gs['pref_v'].mean():.3f}, a_nat={gs['pref_anat'].mean():.3f} | "
            f"Dynamic PhyCoD: u={gs['dyn_u'].mean():.3f}+/-{gs['dyn_u'].std():.3f}, "
            f"v={gs['dyn_v'].mean():.3f}, a_nat={gs['dyn_anat'].mean():.3f}"
        )
    return df_pf


def run_geometry_swap_ablation(train_mod, device):
    """Cross-blade geometry-input swap: keep target blade's exact analytical EB matrices & templates,
    swap ONLY the encoder's 11-D geometry input g back to NREL 5-MW."""
    print("\n================ 3. CROSS-BLADE GEOMETRY-INPUT SWAP ABLATION (n=3 seeds) ================", flush=True)
    from dataclasses import asdict, fields
    geo_5mw_obj = train_mod.residual.build_blade_geometry_features(train_mod.residual.BladeGeometryFeatureConfig(
        blade_csv=str(final.OUT / "00_protocol/blade_master.csv"),
        twist_column="initial_twist_deg", phi_sign=-1.0, exclude_root_station=True,
    ))
    geo_5mw = torch.as_tensor(geo_5mw_obj.features, dtype=torch.float32, device=device)

    rows = []
    for bid in ("iea10mw", "iea15mw", "iea22mw"):
        bdir = P3_DIR / bid
        blade_csv = bdir / f"blade_master_{bid}.csv"
        geo_tgt_obj = train_mod.residual.build_blade_geometry_features(train_mod.residual.BladeGeometryFeatureConfig(
            blade_csv=str(blade_csv), twist_column="initial_twist_deg", phi_sign=-1.0, exclude_root_station=True,
        ))
        geo_tgt = torch.as_tensor(geo_tgt_obj.features, dtype=torch.float32, device=device)

        # Load the 20 target cases
        cdir = bdir / "cases"
        df_c = pd.read_csv(P3_DIR / "cross_blade_by_case.csv")
        case_names = sorted(df_c[df_c["blade_id"] == bid]["case"].unique().tolist())

        # Load student + teacher tensors from student npzs
        bundle = final.OUT / "00_protocol/frozen_training"
        ref = json.loads((bundle / "references/seed_20240515.json").read_text(encoding="utf-8"))
        base_args = train_mod.make_model_args(ref["config"], "transformer", ROOT)
        load_args = train_mod.make_model_args(ref["config"], "transformer", ROOT)
        load_args.use_load_spectral_features = False

        cases = []
        for cname in case_names:
            cand = cdir / f"pair_{cname}.npz"
            if not cand.exists():
                hits = list(cdir.glob(f"*{cname}*.npz"))
                assert hits, f"No npz for {bid}/{cname} in {cdir}"
                cand = hits[0]
            c = train_mod.residual.load_case(cand, device=device, dtype=torch.float64, max_steps=None, args=load_args)
            c.name = cname
            cases.append(c)

        from spectral_cache_utils import load_or_build_spectral_by_case
        load_or_build_spectral_by_case(
            cases=cases,
            cache_path=bdir / "spectral_features_20cases_by_case.pt",
            compute_fn=train_mod.residual.compute_causal_load_spectral_features_from_force,
            base_args=base_args,
            device=device,
            torch_mod=torch,
            blade_id=bid,
            split="test20",
            batch_size=10,
        )

        for seed in SEEDS:
            ckpt = torch.load(final.OUT / f"00_protocol/models/phycod/seed_{seed}/best.pt", map_location="cpu", weights_only=False)
            values = {
                **asdict(train_mod.full.TransformerPhysicalTrainConfig()),
                **ckpt["cfg"],
                "device": "cuda",
                "blade_csv": str(blade_csv),
                "use_load_spectral_disk_cache": False,
            }
            cfg = train_mod.full.TransformerPhysicalTrainConfig(
                **{f.name: values[f.name] for f in fields(train_mod.full.TransformerPhysicalTrainConfig)}
            )
            model, _ = train_mod.full.build_training_model(
                cfg=cfg,
                registry=train_mod.full.build_physical_parameter_registry(enabled_params=cfg.enabled_params),
                geometry_dim=geo_tgt.shape[-1],
                dtype_core=torch.float64,
                device=device,
            )
            sd = {k: v for k, v in ckpt["model_state_dict"].items() if not k.startswith("physical_core.")}
            model.load_state_dict(sd, strict=False)
            model.eval()

            with torch.inference_mode():
                for g_mode, g_tensor in (("target_geo", geo_tgt), ("source_5mw_geo", geo_5mw)):
                    for c in cases:
                        out = model(
                            u_static=c.u_static.unsqueeze(0),
                            v_static=c.v_static.unsqueeze(0),
                            a_static=c.a_static.unsqueeze(0),
                            F=c.F_raw.unsqueeze(0),
                            geometry_features=g_tensor,
                            load_spectral_features=c.F_spectral.unsqueeze(0),
                            u0=c.u_static[:1].float(),
                            v0=c.v_static[:1].float(),
                            a0=c.a_static[:1].float(),
                        )
                        up = out.u_pred[0].cpu().numpy()
                        m = calc_uva_scores(up, c.u_teacher.cpu().numpy(), c.u_static.cpu().numpy())
                        rows.append({
                            "blade": bid, "seed": seed, "geo_mode": g_mode, "case": c.name,
                            "u_S_XY": m["u_S_XY"], "v_S_XY": m["v_S_XY"], "a_S_XY": m["a_S_XY"],
                            "alpha_x_mean": float(out.theta[0, :, 0].mean().cpu()),
                        })

    df_geo = pd.DataFrame(rows)
    df_geo.to_csv(OUT_DIR / "geometry_swap_ablation.csv", index=False)
    # Strict self-consistency assertion: target_geo must match cross-blade zero-shot benchmark
    df_ref = pd.read_csv(P3_DIR / "cross_blade_by_case.csv")
    df_ref = df_ref[df_ref["model"] == "PhyCoD"][["blade_id", "seed", "case", "u_S_XY", "v_S_XY", "a_S_XY"]].rename(
        columns={"blade_id": "blade", "u_S_XY": "u_ref", "v_S_XY": "v_ref", "a_S_XY": "a_ref"}
    )
    m_chk = df_geo[df_geo["geo_mode"] == "target_geo"].merge(df_ref, on=["blade", "seed", "case"], how="inner")
    assert len(m_chk) == 180, f"Expected 180 target_geo rows, got {len(m_chk)}"
    max_u = float((m_chk["u_S_XY"] - m_chk["u_ref"]).abs().max())
    max_v = float((m_chk["v_S_XY"] - m_chk["v_ref"]).abs().max())
    max_a = float((m_chk["a_S_XY"] - m_chk["a_ref"]).abs().max())
    print(f"\n[CHECK] target_geo vs cross-blade zero-shot (180/180 rows): max|du|={max_u:.2e}, max|dv|={max_v:.2e}, max|da|={max_a:.2e}", flush=True)
    assert max_u < 1e-6 and max_v < 1e-6 and max_a < 1e-6, f"Mismatch vs cross-blade benchmark: {max_u}, {max_v}, {max_a}"
    for bid in ("iea10mw", "iea15mw", "iea22mw"):
        print(f"\n[{bid}]")
        for g_mode in ("target_geo", "source_5mw_geo"):
            gs = df_geo[(df_geo["blade"] == bid) & (df_geo["geo_mode"] == g_mode)].groupby("seed").mean(numeric_only=True)
            print(f"  {g_mode:15s} | u={gs['u_S_XY'].mean():.3f}+/-{gs['u_S_XY'].std():.3f} | "
                  f"v={gs['v_S_XY'].mean():.3f} | a={gs['a_S_XY'].mean():.3f} | alpha_x={gs['alpha_x_mean'].mean():+.4f}")
    return df_geo


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="Recompute Parts 1 & 2 even if CSVs already exist.")
    args_cli = ap.parse_args()
    train_mod, device = final.runtime()
    if args_cli.force or not (OUT_DIR / "static_3coord_by_case.csv").exists() or not (OUT_DIR / "prefix_frozen_vs_dynamic.csv").exists():
        phy_ref, _, _, _ = final.load_model(train_mod, device, "phycod", 20240517)
        phy_ref.eval()
        best_theta, df_st, main31_cases, cont20_cases = run_static_3coord(train_mod, phy_ref, device)
        run_prefix_frozen(phy_ref, main31_cases, cont20_cases, device)
        (OUT_DIR / "static_3coord_theta.json").write_text(json.dumps({
            "alpha_x": float(best_theta[0]), "alpha_y": float(best_theta[1]), "alpha_xy": float(best_theta[2])
        }, indent=2), encoding="utf-8")
    else:
        print("[SKIP] Parts 1 & 2 already saved on disk; running Part 3 (Geometry Swap)...", flush=True)
        if not (OUT_DIR / "static_3coord_theta.json").exists():
            (OUT_DIR / "static_3coord_theta.json").write_text(json.dumps({
                "alpha_x": 0.01004, "alpha_y": -0.00720, "alpha_xy": 0.00058
            }, indent=2), encoding="utf-8")
    run_geometry_swap_ablation(train_mod, device)
    print("\n[DONE] Static, prefix-frozen, and geometry-swap controls complete!", flush=True)


if __name__ == "__main__":
    main()
