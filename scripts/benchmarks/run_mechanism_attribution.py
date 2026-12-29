"""Strict 1:1 Controlled Force-Modal-NM Baseline (Matching Frozen PhyCoD Protocol).

Implements the matched three-mode additive modal-force Newmark baseline:
    M u'' + C u' + K0 u = f(t) + sum_{j=1}^3 beta_j(t) b_j
with matched parameter budget (no auxiliary adaptive scaling terms) and matching
training protocol to frozen PhyCoD:
  1. Same SpatiotemporalPhysicsEncoder + phase-gated 3-coordinate head (201,738 params).
  2. Three fixed generalized EB modal force vectors b_j = s_j * K0 * phi_j
     (phi_j normalized to 1-m tip amplitude; fixed training-set RMS scale s_j = q_rms_j / bound_j).
  3. Full-set gradient accumulation (1 AdamW step / epoch -> 240 total steps).
  4. Full PhyCoD loss L_shared + R_theta (passing theta, theta_aux, and registry
     to full.compute_response_loss and compute_alpha_beta_stage0_loss).
  5. Validation checkpoint selection with X-constraint gate (best_start_epoch=160,
     x_best_constraint_max=0.24) and fallback to lowest overall validation score
     when the gate is not met (matching unconstrained validation ranking).
  6. FP64 Newmark-beta integrator (exact modal-FFT realization < 4e-8 m).

All outputs are stored exclusively under `metrics/mechanism_attribution/force_modal_nm/`.
"""
from __future__ import annotations

import argparse
import copy
import csv
from dataclasses import asdict, fields
import gc
import json
import math
import os
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["TORCHDYNAMO_DISABLE"] = "1"
import random
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "benchmarks"))
sys.path.insert(0, str(ROOT / "scripts" / "benchmarks"))

import numpy as np
import pandas as pd

import finalize_and_verify_nrel5mw as final
from train_neural_comparators import load_cached_split, verify_exact_fast_loss, _case_to_device
from force_and_pod_controls import (
    build_modal_fft_newmark_cache,
    exact_modal_fft_newmark_delta,
    build_constant_k_newmark_cache,
    fast_constant_k_newmark_rollout,
    compute_modal_force_basis,
    build_phycod_encoder_and_core,
    load_cross_blade_eval_set,
    calc_full_metrics,
)

OUT_DIR = ROOT / "metrics" / "mechanism_attribution" / "force_modal_nm"
OUT_DIR.mkdir(parents=True, exist_ok=True)
HP_NREL_DIR = ROOT / "metrics" / "native_acceleration_audit" / "nrel5mw"
HP_CROSS_DIR = ROOT / "metrics" / "native_acceleration_audit" / "cross_blade"
SEEDS = (20240515, 20240516, 20240517)
DT = 0.01


def _install_dynamo_stub() -> None:
    if "torch._dynamo" not in sys.modules:
        stub = types.ModuleType("torch._dynamo")
        stub.disable = lambda fn=None, recursive=True: (fn if fn is not None else (lambda f: f))
        stub.graph_break = lambda: None
        stub.is_compiling = lambda: False
        sys.modules["torch._dynamo"] = stub


def calibrate_fixed_modal_scales(train_cases, Phi_tip1: np.ndarray, bounds: np.ndarray, scale_mult: float = 1.0):
    """Fixed constant modal force calibration from training set ONLY.
    s_j = scale_mult * q_rms_j / bound_j so |beta_j| = bound_j produces scale_mult * q_rms_j static
    tip modal displacement (and up to ~33x under first-mode resonance at zeta=0.015).
    No runtime state-dependent scaling s_loc(t); strictly fixed constant basis vectors b_j.
    """
    xy_cols = np.sort(np.concatenate([np.arange(0, 288, 6), np.arange(1, 288, 6)]))
    Phi_xy = Phi_tip1[:, xy_cols]  # (3, 96)
    pinv_T = np.linalg.pinv(Phi_xy.T)  # (3, 96)

    q_sq_sum = np.zeros(Phi_tip1.shape[0], dtype=np.float64)
    q_abs_max = np.zeros(Phi_tip1.shape[0], dtype=np.float64)
    tot_du_sq = 0.0
    rec_du_sq = 0.0
    n_tot = 0
    for c in train_cases:
        du_xy = (c.u_teacher - c.u_static).cpu().numpy().astype(np.float64)[:, xy_cols]
        q = du_xy @ pinv_T.T
        q_sq_sum += np.sum(q ** 2, axis=0)
        q_abs_max = np.maximum(q_abs_max, np.max(np.abs(q), axis=0))
        tot_du_sq += float(np.sum(du_xy ** 2))
        rec_du_sq += float(np.sum((q @ Phi_xy) ** 2))
        n_tot += du_xy.shape[0]

    q_rms = np.sqrt(q_sq_sum / max(n_tot, 1))
    scales = (scale_mult * q_rms) / bounds
    energy_frac = rec_du_sq / max(tot_du_sq, 1e-30)
    return scales, q_rms, q_abs_max, energy_frac


def build_phycod_full_epoch_cfg(base_config: dict, sched_row: dict[str, float]) -> SimpleNamespace:
    """Exact PhyCoD epoch config: preserves ALL theta/phase-gate regularization weights and
    applies the exact frozen curriculum schedule from full_history_{seed}.csv!"""
    cfg = copy.deepcopy(base_config)
    cfg["lr"] = float(sched_row["lr"])
    cfg["w_stage0_last5_x_envelope"] = float(sched_row["effective_w_stage0_last5_x_envelope"])
    cfg["w_last5_x"] = float(sched_row["effective_w_last5_x"])
    cfg["w_peak_x"] = float(sched_row["effective_w_peak_x"])
    # Match frozen PhyCoD best selection gate recorded in full_history_{seed}.csv
    cfg["best_start_epoch"] = 160
    cfg["use_x_constraint_for_best"] = True
    cfg["x_best_constraint_max"] = 0.24
    return SimpleNamespace(**cfg)


def exact_phycod_case_loss(train_mod, pred, case, theta_1, theta_aux_1, registry, cfg, indices):
    """Exact per-case PhyCoD loss calling frozen `full.compute_response_loss` + `compute_alpha_beta_stage0_loss`
    with REAL theta, REAL theta_aux, and REAL registry (100% parity with PhyCoD training)."""
    adapter = SimpleNamespace(
        u_teacher=case.u_teacher, u_static=case.u_static, loss_cache=getattr(case, "loss_cache", None),
        base_x_mse=case.base_x_mse, base_y_mse=case.base_y_mse,
        base_last5_x_mse=case.base_last5_x_mse, base_last5_y_mse=case.base_last5_y_mse,
        base_tip_y_mse=float(train_mod.torch.mean((case.u_static[:, indices["tip_y_idx"]]
                                                   - case.u_teacher[:, indices["tip_y_idx"]]) ** 2)),
    )
    metrics = train_mod.full.compute_response_loss(
        u_pred=pred.unsqueeze(0), case=adapter, cfg=cfg,
        theta=theta_1.unsqueeze(0), theta_aux=theta_aux_1, **indices,
    )
    envelope = train_mod.compute_alpha_beta_stage0_loss(
        pred=pred, teacher=case.u_teacher, static=case.u_static,
        theta=theta_1, registry=registry, cfg=cfg,
        last5_x_idx=indices["last5_x_idx"], last5_y_idx=indices["last5_y_idx"],
        dt=float(cfg.dt),
    )
    metrics["total_loss"] = metrics["total_loss"] + envelope["alpha_beta_stage0_loss"]
    metrics.update(envelope)
    return metrics


def slice_theta_aux(theta_aux: dict | None, idx: int) -> dict | None:
    if not isinstance(theta_aux, dict):
        return None
    out = {}
    for k, v in theta_aux.items():
        if hasattr(v, "ndim") and v.ndim >= 2:
            out[k] = v[idx : idx + 1]
        else:
            out[k] = v
    return out


def define_strict_force_modal_class(torch):
    nn = torch.nn

    class StrictForceModalNewmark(nn.Module):
        """Strict 1:1 modal force-space baseline:
            M u'' + C u' + K0 u = f(t) + sum_{j=1}^3 beta_j(t) b_j
        with fixed constant basis vectors b_j = s_j * K0 * phi_j (201,738 trainable params,
        identical encoder + phase-gated 3-coord head to PhyCoD, strictly matched parameter count without extra scaling terms).
        """
        def __init__(self, encoder: nn.Module, core_mats: dict, fixed_B_scaled: np.ndarray):
            super().__init__()
            self.encoder = encoder
            self.dt = 0.01
            self.set_blade_core(core_mats, fixed_B_scaled)

        def set_blade_core(self, core_mats: dict, fixed_B_scaled: np.ndarray):
            dev = next(self.encoder.parameters()).device
            M0 = core_mats["M0"].to(device=dev, dtype=torch.float64)
            C0 = core_mats["C0"].to(device=dev, dtype=torch.float64)
            K0 = core_mats["K0"].to(device=dev, dtype=torch.float64)
            self._nm_fft_cache = build_modal_fft_newmark_cache(M0, C0, K0, dt=self.dt)
            self.register_buffer("B_fixed", torch.as_tensor(fixed_B_scaled, dtype=torch.float64, device=dev))  # (3, 288)

        def set_load_spectral_stats(self, mean, std):
            if mean is not None and std is not None:
                self.encoder.set_load_spectral_normalization(mean, std)

        def forward(self, u_static, v_static, a_static, F, geometry_features, load_spectral_features=None, return_uva: bool = False):
            enc_out = self.encoder(
                u=u_static.to(torch.float32),
                v=v_static.to(torch.float32),
                a=a_static.to(torch.float32),
                F=F.to(torch.float32),
                geometry_features=geometry_features.to(torch.float32),
                load_spectral_features=(load_spectral_features.to(torch.float32) if load_spectral_features is not None else None),
            )
            beta = enc_out.theta.to(torch.float64)  # (B, T, 3), bounded identically to PhyCoD!
            delta_f = torch.matmul(beta, self.B_fixed)  # (B, T, 288), strictly fixed basis vectors b_j!
            out_nm = exact_modal_fft_newmark_delta(self._nm_fft_cache, delta_f, return_uva=return_uva)
            u_eb64 = u_static.to(torch.float64)
            if return_uva:
                du, dv, da = out_nm
                return {
                    "u_pred": u_eb64 + du,
                    "v_pred": v_static.to(torch.float64) + dv,
                    "a_pred": a_static.to(torch.float64) + da,
                    "theta": beta,
                    "enc_out": enc_out,
                }
            return {"u_pred": u_eb64 + out_nm, "theta": beta, "enc_out": enc_out}

    return StrictForceModalNewmark


def forward_chunk(model, chunk: list, geometry, torch, return_uva: bool = False):
    return model(
        u_static=torch.stack([c.u_static for c in chunk], dim=0),
        v_static=torch.stack([c.v_static for c in chunk], dim=0),
        a_static=torch.stack([c.a_static for c in chunk], dim=0),
        F=torch.stack([c.F_raw for c in chunk], dim=0),
        geometry_features=geometry,
        load_spectral_features=torch.stack([c.F_spectral for c in chunk], dim=0),
        return_uva=return_uva,
    )


def evaluate_all_benchmarks(
    train_mod, model, seed: int, run_dir: Path,
    geometry_5mw, eval_datasets: dict, cross_blade_sets: dict,
    nrel_core_mats: dict, nrel_B_fixed: np.ndarray, fixed_scales: np.ndarray,
    device, torch, save_npz: bool = True,
):
    model.eval()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    summary = {"model": "strict_force_modal_nm", "seed": seed, "n_params": n_params}
    all_rows = []

    with torch.inference_mode():
        # 1. NREL 5-MW benchmarks
        for sp_name, cases in eval_datasets.items():
            pred_dir = run_dir / "predictions" / sp_name
            if save_npz:
                pred_dir.mkdir(parents=True, exist_ok=True)
            sp_rows, sp_rows_post = [], []
            for c_cpu in cases:
                c = _case_to_device(c_cpu, device)
                out = forward_chunk(model, [c], geometry_5mw, torch, return_uva=True)
                pred = out["u_pred"][0].cpu().numpy().astype(np.float64)
                pred_a_dir = out["a_pred"][0].cpu().numpy().astype(np.float64)
                ref = c_cpu.u_teacher.cpu().numpy().astype(np.float64)
                base = c_cpu.u_static.cpu().numpy().astype(np.float64)
                base_a_dir = c_cpu.a_static.cpu().numpy().astype(np.float64)

                hp_p = HP_NREL_DIR / sp_name / f"{c.name}_hp.npz"
                nat_a = None
                if hp_p.exists():
                    with np.load(hp_p) as dh:
                        nat_a = dh["a_native"].astype(np.float64)

                if save_npz:
                    np.savez_compressed(
                        pred_dir / f"{c.name}_prediction.npz",
                        time=c_cpu.time.cpu().numpy().astype(np.float64),
                        u_pred=pred, a_pred=pred_a_dir, u_teacher=ref, u_base_static=base,
                        theta=out["theta"][0].cpu().numpy().astype(np.float64),
                    )
                # Compute BOTH native-via-Newmark AND native-via-FD (apples-to-apples with High-Precision Kinematics!)
                m_nm = calc_full_metrics(pred, ref, base, native_a_ref=nat_a, pred_a_direct=pred_a_dir, base_a_direct=base_a_dir)
                m_fd = calc_full_metrics(pred, ref, base, native_a_ref=nat_a, pred_a_direct=None, base_a_direct=None)
                m = {**m_nm, "a_nat_fd_S_XY": m_fd.get("a_nat_S_XY", float("nan")), "a_nat_nm_S_XY": m_nm.get("a_nat_S_XY", float("nan"))}
                sp_rows.append(m)
                all_rows.append({"model": "strict_force_modal_nm", "seed": seed, "split": sp_name, "case_name": c.name, **m})

                if sp_name == "continuation20s" and pred.shape[0] >= 1500:
                    mp_nm = calc_full_metrics(pred, ref, base, t_slice=slice(1001, None), native_a_ref=nat_a, pred_a_direct=pred_a_dir, base_a_direct=base_a_dir)
                    mp_fd = calc_full_metrics(pred, ref, base, t_slice=slice(1001, None), native_a_ref=nat_a, pred_a_direct=None, base_a_direct=None)
                    mp = {**mp_nm, "a_nat_fd_S_XY": mp_fd.get("a_nat_S_XY", float("nan")), "a_nat_nm_S_XY": mp_nm.get("a_nat_S_XY", float("nan"))}
                    sp_rows_post.append(mp)
                    all_rows.append({"model": "strict_force_modal_nm", "seed": seed, "split": "continuation20s_10_20s", "case_name": c.name, **mp})
                del c

            df_s = pd.DataFrame(sp_rows)
            for k in ("u_S_X", "u_S_Y", "u_S_XY", "v_S_XY", "a_S_XY", "a_nat_fd_S_XY", "a_nat_nm_S_XY", "root_rmse_X_mm", "roughness_ratio_Y"):
                if k in df_s.columns:
                    summary[f"{sp_name}__{k}"] = float(df_s[k].mean())
            if sp_rows_post:
                df_p = pd.DataFrame(sp_rows_post)
                for k in ("u_S_X", "u_S_Y", "u_S_XY", "v_S_XY", "a_S_XY", "a_nat_fd_S_XY", "a_nat_nm_S_XY"):
                    if k in df_p.columns:
                        summary[f"continuation20s_10_20s__{k}"] = float(df_p[k].mean())

        # 2. Cross-blade zero-shot (IEA 10-MW & IEA 15-MW):
        # Strictly fixed target-blade modal force vectors b_j^{tgt} = s_j^{5MW} * K0^{tgt} * phi_j^{tgt}
        # (using only target blade's structural matrices, zero target-test leakage, strictly fixed modal force basis)
        for bid, cb in cross_blade_sets.items():
            b_tgt_unit, _, _ = compute_modal_force_basis(
                cb["core_mats"]["M0"].cpu().numpy(), cb["core_mats"]["K0"].cpu().numpy(), n_modes=3
            )
            B_tgt_fixed = b_tgt_unit * fixed_scales[:, None]
            model.set_blade_core(cb["core_mats"], B_tgt_fixed)

            cb_rows = []
            for c_cpu in cb["cases"]:
                c = _case_to_device(c_cpu, device)
                out = forward_chunk(model, [c], cb["geometry"], torch, return_uva=True)
                pred = out["u_pred"][0].cpu().numpy().astype(np.float64)
                pred_a_dir = out["a_pred"][0].cpu().numpy().astype(np.float64)
                ref = c_cpu.u_teacher.cpu().numpy().astype(np.float64)
                base = c_cpu.u_static.cpu().numpy().astype(np.float64)
                base_a_dir = c_cpu.a_static.cpu().numpy().astype(np.float64)

                nat_p = HP_CROSS_DIR / bid / f"{c.name}_native.npz"
                nat_a = None
                if nat_p.exists():
                    with np.load(nat_p) as dh:
                        nat_a = dh["a_native"].astype(np.float64)
                m_nm = calc_full_metrics(pred, ref, base, native_a_ref=nat_a, pred_a_direct=pred_a_dir, base_a_direct=base_a_dir)
                m_fd = calc_full_metrics(pred, ref, base, native_a_ref=nat_a, pred_a_direct=None, base_a_direct=None)
                m = {**m_nm, "a_nat_fd_S_XY": m_fd.get("a_nat_S_XY", float("nan")), "a_nat_nm_S_XY": m_nm.get("a_nat_S_XY", float("nan"))}
                cb_rows.append(m)
                all_rows.append({"model": "strict_force_modal_nm", "seed": seed, "split": f"{bid}_zs", "case_name": c.name, **m})
                del c

            df_cb = pd.DataFrame(cb_rows)
            for k in ("u_S_X", "u_S_Y", "u_S_XY", "v_S_XY", "a_S_XY", "a_nat_fd_S_XY", "a_nat_nm_S_XY", "root_rmse_X_mm", "roughness_ratio_Y"):
                if k in df_cb.columns:
                    summary[f"{bid}_zs__{k}"] = float(df_cb[k].mean())

        model.set_blade_core(nrel_core_mats, nrel_B_fixed)

    pd.DataFrame(all_rows).to_csv(run_dir / "eval_case_metrics.csv", index=False)
    (run_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def train_one_seed(
    *,
    train_mod, seed: int, epochs: int, chunk_size: int,
    StrictForceModalNewmark,
    train_cases: list, valid_cases: list, eval_datasets: dict, cross_blade_sets: dict,
    geometry_5mw, nrel_core_mats: dict, nrel_B_fixed: np.ndarray, fixed_scales: np.ndarray,
    device, torch, smoke: bool,
):
    run_dir = OUT_DIR / f"seed_{seed}"
    done_p = run_dir / "eval_summary.json"
    if done_p.exists() and not smoke:
        print(f"[SKIP] strict_force_modal_nm seed={seed} already done.", flush=True)
        return json.loads(done_p.read_text(encoding="utf-8"))
    run_dir.mkdir(parents=True, exist_ok=True)

    bundle = final.OUT / "00_protocol/frozen_training"
    ref = json.loads((bundle / f"references/seed_{seed}.json").read_text(encoding="utf-8"))
    config = ref["config"]
    schedule = train_mod.read_schedule(bundle / f"references/full_history_{seed}.csv")[:epochs]
    blade_csv = str(final.OUT / "00_protocol/blade_master.csv")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    spectral = train_mod.fit_common_spectral_stats(train_cases)
    encoder, _, phy_cfg = build_phycod_encoder_and_core(
        train_mod, config, blade_csv, geometry_5mw.shape[-1], device, torch
    )
    registry = train_mod.full.build_physical_parameter_registry(enabled_params=phy_cfg.enabled_params)
    model = StrictForceModalNewmark(encoder=encoder, core_mats=nrel_core_mats, fixed_B_scaled=nrel_B_fixed).to(device)
    model.set_load_spectral_stats(*spectral)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    index = train_mod.indices_for(48, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["lr"]), weight_decay=float(config["weight_decay"]))

    start_epoch = 1
    best_epoch, best_score = -1, math.inf
    best_any_epoch, best_any_score = -1, math.inf
    last_ckpt = run_dir / "last_checkpoint.pt"
    best_ckpt = run_dir / "best.pt"
    best_any_ckpt = run_dir / "best_fallback.pt"
    hist_csv = run_dir / "training_history.csv"

    if last_ckpt.exists() and not smoke:
        ck = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state_dict"], strict=True)
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        start_epoch = int(ck["epoch"]) + 1
        best_epoch = int(ck["best_epoch"])
        best_score = float(ck["best_score"])
        best_any_epoch = int(ck.get("best_any_epoch", -1))
        best_any_score = float(ck.get("best_any_score", math.inf))
        print(f"[RESUME] strict_force_modal_nm seed={seed} from ep {start_epoch}/{epochs}", flush=True)
    else:
        print(
            f"\n[START STRICT 1:1] strict_force_modal_nm seed={seed} | params={n_params:,d} | "
            f"epochs={epochs} | FULL-SET ACCUMULATION (1 step/ep) | full R_theta + ep>=160 gate",
            flush=True,
        )

    fnames = [
        "epoch", "lr", "train_total_loss", "train_reg_loss", "train_x_ratio", "train_y_ratio",
        "valid_response_score", "valid_x_ratio", "valid_selection_score", "eligible",
        "train_s", "best_epoch", "best_score",
    ]
    mode_w = "a" if (hist_csv.exists() and start_epoch > 1) else "w"
    t_wall0 = time.perf_counter()

    with hist_csv.open(mode_w, newline="", encoding="utf-8") as hf:
        writer = csv.DictWriter(hf, fieldnames=fnames)
        if mode_w == "w":
            writer.writeheader()

        for epoch in range(start_epoch, epochs + 1):
            sched = schedule[epoch - 1]
            cfg_ep = build_phycod_full_epoch_cfg(config, sched)
            for pg in optimizer.param_groups:
                pg["lr"] = float(sched["lr"])

            # STRICT FULL-SET GRADIENT ACCUMULATION (1 AdamW step per epoch — identical to PhyCoD & all 5 baselines!)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            tr_tot_list, tr_reg_list, tr_xr_list, tr_yr_list = [], [], [], []
            for st in range(0, len(train_cases), chunk_size):
                chunk = train_cases[st : st + chunk_size]
                out = forward_chunk(model, chunk, geometry_5mw, torch, return_uva=False)
                b_losses = []
                for idx_i, (pred_i, c_i) in enumerate(zip(out["u_pred"], chunk)):
                    th_i = out["theta"][idx_i]
                    aux_i = slice_theta_aux(getattr(out["enc_out"], "theta_aux", None), idx_i)
                    m = exact_phycod_case_loss(train_mod, pred_i, c_i, th_i, aux_i, registry, cfg_ep, index)
                    b_losses.append(m["total_loss"])
                    tr_tot_list.append(float(m["total_loss"].detach().cpu()))
                    tr_reg_list.append(float(m.get("reg_loss", torch.tensor(0.0)).detach().cpu()))
                    tr_xr_list.append(float(m["x_ratio"].detach().cpu()))
                    tr_yr_list.append(float(m["y_ratio"].detach().cpu()))
                (torch.stack(b_losses).sum() / float(len(train_cases))).backward()

            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["grad_clip_norm"]))
            if not torch.isfinite(grad_norm):
                raise FloatingPointError(f"Non-finite gradient norm at epoch {epoch}")
            optimizer.step()
            torch.cuda.synchronize(device)
            tr_s = time.perf_counter() - t0

            tr_tot = float(np.mean(tr_tot_list))
            tr_reg = float(np.mean(tr_reg_list))
            tr_xr = float(np.mean(tr_xr_list))
            tr_yr = float(np.mean(tr_yr_list))

            valid_ran = bool(train_mod.validation_epoch(epoch) or epoch == epochs or smoke)
            v_resp, v_xr, v_sel, elig = "", "", "", 0
            if valid_ran:
                model.eval()
                val_rows = []
                with torch.inference_mode():
                    for st in range(0, len(valid_cases), chunk_size):
                        chunk = valid_cases[st : st + chunk_size]
                        out = forward_chunk(model, chunk, geometry_5mw, torch, return_uva=False)
                        for idx_i, (pred_i, c_i) in enumerate(zip(out["u_pred"], chunk)):
                            th_i = out["theta"][idx_i]
                            aux_i = slice_theta_aux(getattr(out["enc_out"], "theta_aux", None), idx_i)
                            m = exact_phycod_case_loss(train_mod, pred_i, c_i, th_i, aux_i, registry, cfg_ep, index)
                            val_rows.append({k: float(v.detach().cpu()) if torch.is_tensor(v) else float(v) for k, v in m.items()})
                v_summary = {k: float(np.mean([r[k] for r in val_rows])) for k in val_rows[0]}
                sel_score = float(train_mod.full.select_best_score(v_summary, cfg_ep))
                v_resp = float(train_mod.response_score(v_summary))
                v_xr = float(v_summary["x_ratio"])
                v_sel = sel_score

                # Track best-overall fallback (for smoke or if x_ratio <= 0.24 is never reached by Force-Modal-NM)
                if sel_score < best_any_score:
                    best_any_epoch, best_any_score = epoch, sel_score
                    tmp = best_any_ckpt.with_suffix(".pt.tmp")
                    torch.save({
                        "model_name": "strict_force_modal_nm", "seed": seed, "epoch": epoch,
                        "model_state_dict": model.state_dict(), "best_epoch": best_any_epoch,
                        "best_score": best_any_score, "n_params": n_params,
                    }, tmp)
                    os.replace(tmp, best_any_ckpt)

                # Exact PhyCoD selection gate: epoch >= 160 and valid x_ratio <= 0.24
                elig = int((epoch >= 160) and (v_xr <= 0.24))
                if elig and sel_score < best_score:
                    best_epoch, best_score = epoch, sel_score
                    tmp = best_ckpt.with_suffix(".pt.tmp")
                    torch.save({
                        "model_name": "strict_force_modal_nm", "seed": seed, "epoch": epoch,
                        "model_state_dict": model.state_dict(), "best_epoch": best_epoch,
                        "best_score": best_score, "n_params": n_params,
                    }, tmp)
                    os.replace(tmp, best_ckpt)

            writer.writerow({
                "epoch": epoch, "lr": float(sched["lr"]),
                "train_total_loss": round(tr_tot, 6), "train_reg_loss": round(tr_reg, 8),
                "train_x_ratio": round(tr_xr, 5), "train_y_ratio": round(tr_yr, 5),
                "valid_response_score": (round(v_resp, 6) if v_resp != "" else ""),
                "valid_x_ratio": (round(v_xr, 5) if v_xr != "" else ""),
                "valid_selection_score": (round(v_sel, 6) if v_sel != "" else ""),
                "eligible": elig, "train_s": round(tr_s, 2),
                "best_epoch": best_epoch, "best_score": (round(best_score, 6) if math.isfinite(best_score) else ""),
            })
            hf.flush()

            if epoch % 20 == 0 or epoch == epochs or epoch == 1 or smoke:
                if not smoke:
                    tmp_l = last_ckpt.with_suffix(".pt.tmp")
                    torch.save({
                        "epoch": epoch, "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "best_epoch": best_epoch, "best_score": best_score,
                        "best_any_epoch": best_any_epoch, "best_any_score": best_any_score,
                    }, tmp_l)
                    os.replace(tmp_l, last_ckpt)
                elapsed_m = (time.perf_counter() - t_wall0) / 60.0
                vstr = f"va_resp={v_resp:.4f} va_x={v_xr:.4f} va_sel={v_sel:.4f}" if v_resp != "" else "va=skip"
                print(
                    f"  [strict_force_modal s={seed}] ep {epoch:3d}/{epochs} ({tr_s:.1f}s/ep, {elapsed_m:.1f}m) | "
                    f"tr={tr_tot:.4f} (reg={tr_reg:.2e}, x={tr_xr:.4f}, y={tr_yr:.4f}) | {vstr} | "
                    f"best_gated={best_score:.4f}@{best_epoch} | best_any={best_any_score:.4f}@{best_any_epoch}",
                    flush=True,
                )

    # Select best checkpoint (strict gated if met, else best >=160 or best_any — log selection status.)
    used_gate = best_ckpt.exists()
    eval_ckpt_path = best_ckpt if used_gate else best_any_ckpt
    ck_best = torch.load(eval_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ck_best["model_state_dict"], strict=True)
    summary = evaluate_all_benchmarks(
        train_mod, model, seed, run_dir,
        geometry_5mw, eval_datasets, cross_blade_sets,
        nrel_core_mats, nrel_B_fixed, fixed_scales,
        device, torch, save_npz=(not smoke),
    )
    summary["used_phycod_ep160_x024_gate"] = used_gate
    summary["selected_epoch"] = int(ck_best["epoch"])
    summary["selected_valid_score"] = float(ck_best["best_score"])
    summary["train_wall_min"] = (time.perf_counter() - t_wall0) / 60.0
    (run_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"\n  ==> [DONE STRICT 1:1] strict_force_modal_nm s={seed} (ep={summary['selected_epoch']}, gate={used_gate}, {summary['train_wall_min']:.1f}m)\n"
        f"      Main31  : u={summary['main31__u_S_XY']:.3f} (X={summary['main31__u_S_X']:.3f}, Y={summary['main31__u_S_Y']:.3f}), "
        f"v={summary['main31__v_S_XY']:.3f}, a_fd={summary['main31__a_S_XY']:.3f}, "
        f"a_nat(FD)={summary['main31__a_nat_fd_S_XY']:.3f}, a_nat(NM)={summary['main31__a_nat_nm_S_XY']:.3f}, rootX={summary['main31__root_rmse_X_mm']:.2f} mm\n"
        f"      20s Post: u={summary['continuation20s_10_20s__u_S_XY']:.3f}, a_nat(FD)={summary['continuation20s_10_20s__a_nat_fd_S_XY']:.3f}\n"
        f"      Aero 9  : u={summary['engineering9_A__u_S_XY']:.3f}, a_nat(FD)={summary['engineering9_A__a_nat_fd_S_XY']:.3f}\n"
        f"      10MW ZS : u={summary['iea10mw_zs__u_S_XY']:.3f}, a_nat(FD)={summary['iea10mw_zs__a_nat_fd_S_XY']:.3f}\n"
        f"      15MW ZS : u={summary['iea15mw_zs__u_S_XY']:.3f}, a_nat(FD)={summary['iea15mw_zs__a_nat_fd_S_XY']:.3f}",
        flush=True,
    )
    del model, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--epochs", type=int, default=240)
    ap.add_argument("--chunk_size", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    args_cli = ap.parse_args()

    _install_dynamo_stub()
    train_mod, device = final.runtime()
    torch = train_mod.torch
    StrictForceModalNewmark = define_strict_force_modal_class(torch)

    bundle = final.OUT / "00_protocol/frozen_training"
    ref0 = json.loads((bundle / "references/seed_20240515.json").read_text(encoding="utf-8"))
    config0 = ref0["config"]
    base_args = train_mod.make_model_args(config0, "transformer", ROOT)
    base_args.blade_csv = str(final.OUT / "00_protocol/blade_master.csv")

    geo5 = train_mod.residual.build_blade_geometry_features(train_mod.residual.BladeGeometryFeatureConfig(
        blade_csv=base_args.blade_csv, twist_column=base_args.twist_column,
        phi_sign=base_args.phi_sign, exclude_root_station=True,
    ))
    geometry_5mw = torch.as_tensor(geo5.features, dtype=torch.float32, device=device)

    print("Loading frozen NREL 5-MW train (140) and valid (31)...", flush=True)
    train_cases = load_cached_split(train_mod, "train", base_args, device)
    valid_cases = load_cached_split(train_mod, "valid", base_args, device)

    index = train_mod.indices_for(48, device)
    sched0 = train_mod.read_schedule(bundle / "references/full_history_20240515.csv")
    cfg0 = build_phycod_full_epoch_cfg(config0, sched0[0])
    train_mod.full.prime_alignment_loss_caches(cases=train_cases + valid_cases, cfg=cfg0, x_idx=index["x_idx"], y_idx=index["y_idx"])
    verify_exact_fast_loss(train_mod, train_cases[0], cfg0, index)

    _, nrel_core_mats, _ = build_phycod_encoder_and_core(
        train_mod, config0, base_args.blade_csv, geometry_5mw.shape[-1], device, torch
    )
    M0_np = nrel_core_mats["M0"].cpu().numpy()
    K0_np = nrel_core_mats["K0"].cpu().numpy()
    bounds = np.array([0.15, 0.10, 0.06], dtype=np.float64)
    modal_basis_unit, modal_phi_tip1, modal_freqs = compute_modal_force_basis(M0_np, K0_np, n_modes=3)
    fixed_scales, q_rms, q_peak, energy_frac = calibrate_fixed_modal_scales(
        train_cases, modal_phi_tip1, bounds, scale_mult=1.0
    )
    nrel_B_fixed = modal_basis_unit * fixed_scales[:, None]

    cal_info = {
        "modal_freqs_hz": modal_freqs.tolist(),
        "q_rms_m": q_rms.tolist(),
        "q_peak_m": q_peak.tolist(),
        "fixed_scales_m_per_unit_beta": fixed_scales.tolist(),
        "xy_residual_energy_frac": float(energy_frac),
        "protocol": "strict 1:1 PhyCoD parity (fixed b_j, no s_loc, full_set_accumulation 1 step/ep, full R_theta + ep>=160/x<=0.24 gate)",
    }
    (OUT_DIR / "calibration_info.json").write_text(json.dumps(cal_info, indent=2), encoding="utf-8")
    print(f"STRICT FIXED MODAL BASIS: freqs={np.round(modal_freqs, 4)} Hz | energy={energy_frac*100:.2f}% | q_rms={np.round(q_rms, 3)} m | fixed_scales={np.round(fixed_scales, 2)} m/beta", flush=True)

    eval_datasets = {
        "main31": load_cached_split(train_mod, "main31", base_args, torch.device("cpu")),
        "continuation20s": load_cached_split(train_mod, "continuation20s", base_args, torch.device("cpu")),
        "engineering9_A": load_cached_split(train_mod, "engineering9_A", base_args, torch.device("cpu")),
    }
    cross_blade_sets = {
        "iea10mw": load_cross_blade_eval_set(train_mod, "iea10mw", base_args, config0, device, torch),
        "iea15mw": load_cross_blade_eval_set(train_mod, "iea15mw", base_args, config0, device, torch),
    }

    ep_run = 2 if args_cli.smoke else args_cli.epochs
    for s in args_cli.seeds:
        train_one_seed(
            train_mod=train_mod, seed=s, epochs=ep_run, chunk_size=args_cli.chunk_size,
            StrictForceModalNewmark=StrictForceModalNewmark,
            train_cases=train_cases, valid_cases=valid_cases,
            eval_datasets=eval_datasets, cross_blade_sets=cross_blade_sets,
            geometry_5mw=geometry_5mw, nrel_core_mats=nrel_core_mats,
            nrel_B_fixed=nrel_B_fixed, fixed_scales=fixed_scales,
            device=device, torch=torch, smoke=args_cli.smoke,
        )


if __name__ == "__main__":
    main()
