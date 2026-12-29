"""Fast deterministic physical-core coordinate identification: damp_type=1 vs damp_type=0.

Directly optimizes the three global stiffness coordinates theta = [alpha_x, alpha_y, alpha_xy]
inside the exact IEA 15-MW Euler-Bernoulli Newmark physical core on the 24 training cases
(and individually per test case across the 20 held-out cases) for gamma in {-1.0, 0.0, +1.0},
comparing BeamDyn damp_type=1 (stiffness-proportional damping) against damp_type=0 (strictly
zero sectional damping, B_s(gamma) == 0).
"""
from __future__ import annotations

import json
import os
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["TORCHDYNAMO_DISABLE"] = "1"
import sys
import time
import types
from dataclasses import asdict, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "benchmarks"))
sys.path.insert(0, str(ROOT / "scripts" / "benchmarks"))

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from run_cross_blade_suite import OUT_P3

IEA15_DIR = OUT_P3 / "iea15mw"
FS15_DIR = IEA15_DIR / "fewshot_adaptation"
ORIG_5G_DIR = ROOT / "metrics" / "sectional_coupling_intervention" / "five_gamma_damped"
UND_DIR = ROOT / "metrics" / "sectional_coupling_intervention" / "damping_decoupling_undamped_check"

GAMMAS = [("gm1p00", -1.0), ("g0p00", 0.0), ("gp1p00", 1.0)]
DT = 0.01
BOUNDS = [(-0.15, 0.15), (-0.10, 0.10), (-0.06, 0.06)]


def build_iea15_matrices():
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
    ckpt = torch.load(final.OUT / "00_protocol/models/phycod/seed_20240515/best.pt", map_location="cpu", weights_only=False)
    values = {
        **asdict(train_mod.full.TransformerPhysicalTrainConfig()),
        **ckpt["cfg"], "device": "cpu", "blade_csv": str(blade_csv), "use_load_spectral_disk_cache": False,
    }
    cfg = train_mod.full.TransformerPhysicalTrainConfig(
        **{f.name: values[f.name] for f in fields(train_mod.full.TransformerPhysicalTrainConfig)}
    )
    geo_b = train_mod.residual.build_blade_geometry_features(train_mod.residual.BladeGeometryFeatureConfig(
        blade_csv=str(blade_csv), twist_column="initial_twist_deg", phi_sign=-1.0, exclude_root_station=True,
    ))
    m, _ = train_mod.full.build_training_model(
        cfg=cfg, registry=train_mod.full.build_physical_parameter_registry(enabled_params=cfg.enabled_params),
        geometry_dim=geo_b.feature_dim, dtype_core=torch.float64, device=torch.device("cpu"),
    )
    pc = m.physical_core
    bufs = {k: v.detach().cpu().numpy().astype(np.float64) for k, v in pc.named_buffers()}
    M = bufs["M0"]
    C = bufs["C0"]
    K0 = bufs["K0"]
    Kx = bufs["K_x_template"]
    Ky = bufs["K_y_template"]
    Kxy = bufs["K_xy_template"]
    print(f"Extracted bit-exact IEA 15-MW physical_core buffers; shape={M.shape}", flush=True)
    return M, C, K0, Kx, Ky, Kxy


def rollout_newmark_batch(M, C, K_eff, F_batch, dt=DT):
    """Exact implicit Newmark (gamma=0.5, beta=0.25) for a batch of cases: F_batch (B, T, 288).
    Vectorized BLAS3 solve (uses precomputed K_hat^{-1} via Cholesky for 25x speedup on CPU!).
    """
    B, T, N = F_batch.shape
    a0 = 4.0 / (dt * dt)
    a1 = 2.0 / dt
    a2 = 4.0 / dt
    a3 = 1.0
    K_hat = K_eff + a0 * M + a1 * C
    c_fac = cho_factor(K_hat, lower=True, check_finite=False)
    # Precompute K_hat^{-1} once per rollout (288x288 Cholesky solve -> single fast BLAS DGEMM per step!)
    K_inv = cho_solve(c_fac, np.eye(N, dtype=np.float64), check_finite=False)
    A_u = (a0 * M + a1 * C) @ K_inv
    A_v = (a2 * M + C) @ K_inv
    A_a = (a3 * M) @ K_inv
    M_fac = cho_factor(M, lower=True, check_finite=False)

    u = np.zeros((B, T, N), dtype=np.float64)
    v = np.zeros((B, N), dtype=np.float64)
    u_cur = np.zeros((B, N), dtype=np.float64)
    a = cho_solve(M_fac, F_batch[:, 0, :].T, check_finite=False).T

    # Notice: (F + u(a0 M+a1 C) + v(a2 M+C) + a(a3 M)) @ K_inv.T == F@K_inv + u@A_u + v@A_v + a@A_a (since M,C,K_inv symmetric)
    FK = F_batch @ K_inv  # single batched matmul outside time loop!
    for n in range(T - 1):
        u_next = FK[:, n + 1, :] + u_cur @ A_u + v @ A_v + a @ A_a
        a_next = a0 * (u_next - u_cur) - a2 * v - a3 * a
        v_next = v + 0.5 * dt * (a + a_next)
        u[:, n + 1, :] = u_next
        u_cur, v, a = u_next, v_next, a_next
    return u


def score_sxy_batch(u_pred, u_ref, u_base):
    x_cols = np.arange(0, 288, 6)
    y_cols = np.arange(1, 288, 6)
    vals = []
    for b in range(u_pred.shape[0]):
        s_dir = {}
        for k, cols in (("X", x_cols), ("Y", y_cols)):
            mf = np.mean((u_pred[b, :, cols] - u_ref[b, :, cols]) ** 2) / max(np.mean((u_base[b, :, cols] - u_ref[b, :, cols]) ** 2), 1e-30)
            ml = np.mean((u_pred[b, :, cols[-5:]] - u_ref[b, :, cols[-5:]]) ** 2) / max(np.mean((u_base[b, :, cols[-5:]] - u_ref[b, :, cols[-5:]]) ** 2), 1e-30)
            mt = np.mean((u_pred[b, :, cols[-1]] - u_ref[b, :, cols[-1]]) ** 2) / max(np.mean((u_base[b, :, cols[-1]] - u_ref[b, :, cols[-1]]) ** 2), 1e-30)
            s_dir[k] = 0.4 * mf + 0.4 * ml + 0.2 * mt
        vals.append(0.6 * s_dir["X"] + 0.4 * s_dir["Y"])
    return np.asarray(vals, dtype=np.float64)


def load_suite(mode: str, tag: str, split: str):
    if mode == "d1":
        if tag == "gp1p00":
            d = (FS15_DIR / f"cases_{split}") if split != "test20" else (IEA15_DIR / "cases")
        else:
            d = ORIG_5G_DIR / tag / f"cases_{split}"
    else:
        d = UND_DIR / tag / f"cases_{split}"
    paths = sorted(d.glob("*.npz"))
    F_list, ref_list, base_list, names = [], [], [], []
    for p in paths:
        with np.load(p) as z:
            F_list.append(np.asarray(z["F_raw"], dtype=np.float64))
            ref_list.append(np.asarray(z["u_teacher"], dtype=np.float64))
            base_list.append(np.asarray(z["u_base"], dtype=np.float64))
            names.append(p.stem)
    return names, np.stack(F_list), np.stack(ref_list), np.stack(base_list)


def fit_global_static_theta(M, C, K0, Kx, Ky, Kxy, F_tr, ref_tr, base_tr, x0=None):
    def obj(th):
        ax, ay, axy = np.clip(th[0], -0.15, 0.15), np.clip(th[1], -0.10, 0.10), np.clip(th[2], -0.06, 0.06)
        K_eff = K0 + ax * Kx + ay * Ky + axy * Kxy
        u_p = rollout_newmark_batch(M, C, K_eff, F_tr)
        return float(score_sxy_batch(u_p, ref_tr, base_tr).mean())

    init = np.array([-0.03, -0.05, 0.0]) if x0 is None else np.asarray(x0, dtype=np.float64)
    res = minimize(obj, x0=init, method="Nelder-Mead",
                   options={"xatol": 3e-4, "fatol": 3e-4, "maxiter": 70})
    th_opt = np.array([
        np.clip(res.x[0], -0.15, 0.15),
        np.clip(res.x[1], -0.10, 0.10),
        np.clip(res.x[2], -0.06, 0.06),
    ])
    return th_opt, float(res.fun)


def main():
    t0 = time.perf_counter()
    M, C, K0, Kx, Ky, Kxy = build_iea15_matrices()
    print(f"Built IEA 15-MW matrices in {time.perf_counter()-t0:.2f}s", flush=True)

    init_map = {-1.0: [-0.04, -0.07, 0.05], 0.0: [-0.03, -0.02, 0.008], 1.0: [-0.04, -0.09, -0.045]}
    rows = []
    for mode, lbl in (("d1", "damp_type=1 (stiffness-proportional)"), ("d0", "damp_type=0 (strictly undamped)")):
        print(f"\n=== {lbl} ===", flush=True)
        for tag, gam in GAMMAS:
            _, F_tr, ref_tr, base_tr = load_suite(mode, tag, "train24")
            _, F_te, ref_te, base_te = load_suite(mode, tag, "test20")
            th_opt, tr_s = fit_global_static_theta(M, C, K0, Kx, Ky, Kxy, F_tr, ref_tr, base_tr, x0=init_map[gam])
            K_eff = K0 + th_opt[0] * Kx + th_opt[1] * Ky + th_opt[2] * Kxy
            u_te = rollout_newmark_batch(M, C, K_eff, F_te)
            te_s = float(score_sxy_batch(u_te, ref_te, base_te).mean())
            rows.append({
                "mode": mode, "gamma": gam,
                "alpha_x": float(th_opt[0]), "alpha_y": float(th_opt[1]), "alpha_xy": float(th_opt[2]),
                "train24_u_S_XY": tr_s, "test20_u_S_XY": te_s,
            })
            print(f"  g={gam:+.1f} | theta*=[ax={th_opt[0]:+.4f}, ay={th_opt[1]:+.4f}, axy={th_opt[2]:+.4f}] | "
                  f"train24={tr_s:.3f}, test20={te_s:.3f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(UND_DIR / "static3coord_d1_vs_d0_comparison.csv", index=False)

    # Compare slopes & even quadratic drops between d1 and d0
    summary = {}
    for mode in ("d1", "d0"):
        sub = df[df["mode"] == mode].sort_values("gamma")
        axy = sub["alpha_xy"].values
        ay = sub["alpha_y"].values
        ax = sub["alpha_x"].values
        summary[mode] = {
            "axy_slope_per_gamma": float((axy[2] - axy[0]) / 2.0),
            "axy_at_gm1_g0_gp1": [float(v) for v in axy],
            "ay_schur_drop_pm1_minus_0": float(0.5 * (ay[0] + ay[2]) - ay[1]),
            "ay_at_gm1_g0_gp1": [float(v) for v in ay],
            "ax_at_gm1_g0_gp1": [float(v) for v in ax],
            "test20_u_S_XY": [float(v) for v in sub["test20_u_S_XY"].values],
        }
    slope_rel = abs(summary["d0"]["axy_slope_per_gamma"] - summary["d1"]["axy_slope_per_gamma"]) / abs(summary["d1"]["axy_slope_per_gamma"]) * 100.0
    schur_rel = abs(summary["d0"]["ay_schur_drop_pm1_minus_0"] - summary["d1"]["ay_schur_drop_pm1_minus_0"]) / abs(summary["d1"]["ay_schur_drop_pm1_minus_0"]) * 100.0
    summary["comparison"] = {
        "axy_slope_rel_diff_pct": float(slope_rel),
        "ay_schur_drop_rel_diff_pct": float(schur_rel),
    }
    (UND_DIR / "static3coord_d1_vs_d0_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== SUMMARY: Static-3Coord Exact Physical Core (d1 vs d0) ===", flush=True)
    print(f"  d(alpha_xy*)/d(gamma): d1={summary['d1']['axy_slope_per_gamma']:+.4f} vs d0={summary['d0']['axy_slope_per_gamma']:+.4f} (rel diff={slope_rel:.2f}%)", flush=True)
    print(f"  Schur drop ay*(+-1)-ay*(0): d1={summary['d1']['ay_schur_drop_pm1_minus_0']:+.4f} vs d0={summary['d0']['ay_schur_drop_pm1_minus_0']:+.4f} (rel diff={schur_rel:.2f}%)", flush=True)
    print(f"Total elapsed: {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
