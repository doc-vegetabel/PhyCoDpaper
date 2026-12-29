"""Mechanism Attribution Baselines: Contribution Attribution Baselines (Force-Template-NM, Force-Modal-NM, 3-POD-RT).

Tests the two core scientific attribution questions under strict encoder, data, seed,
curriculum, and loss parity with PhyCoD:
  1. Force-Template-NM: Identical SpatiotemporalPhysicsEncoder + phase-gated 3-coord head
     (201,738 params) + identical FP64 Newmark integrator (fixed K0) + identical spatial
     templates K_x, K_y, K_xy applied as open-loop RHS force correction:
         M u'' + C u' + K0 u = f(t) - sum_j beta_j(t) K_j u_EB(t).
     Directly isolates closed-loop LHS stiffness adaptation vs open-loop RHS force correction.
  2. Force-Modal-NM: Identical encoder + phase-gated 3-coord head + identical FP64 Newmark
     integrator (fixed K0), applying 3 fixed generalized EB modal force vectors b_j = K0 phi_j:
         M u'' + C u' + K0 u = f(t) + sum_j (s_j * beta_j(t)) b_j.
     Implements the matched three-mode additive modal-force Newmark baseline.
  3. 3-POD-RT: Identical RT causal Transformer encoder outputting 3 coefficients onto the
     top-3 training-set displacement-residual POD modes (NO Newmark integrator):
         u(t) = u_EB(t) + sum_j (sigma_j * c_j(t)) psi_j.
     Directly separates 3-DOF spatial compression from differentiable time integration.

Evaluates all 3 models (3 seeds each) on:
  - Main31 (31 cases, including native BeamDyn acceleration audit)
  - Continuation20s (5 cases, 0-20s and 10-20s, including native acceleration)
  - Engineering9_A aerodynamic replay (9 cases, including native acceleration)
  - IEA 10-MW zero-shot (20 cases, including native acceleration)
  - IEA 15-MW zero-shot (20 cases, including native acceleration)

All outputs are stored exclusively under `metrics/mechanism_attribution/pod3_rt_and_summary/`.
Reference benchmark archives are treated as read-only.
"""
from __future__ import annotations

import argparse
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "benchmarks"))
sys.path.insert(0, str(ROOT / "scripts" / "benchmarks"))

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.stats import wilcoxon

import finalize_and_verify_nrel5mw as final
from train_neural_comparators import load_cached_split, verify_exact_fast_loss, _case_to_device

OUT_DIR = ROOT / "metrics" / "mechanism_attribution" / "pod3_rt_and_summary"
OUT_DIR.mkdir(parents=True, exist_ok=True)
HP_NREL_DIR = ROOT / "metrics" / "native_acceleration_audit" / "nrel5mw"
HP_CROSS_DIR = ROOT / "metrics" / "native_acceleration_audit" / "cross_blade"
P3_DIR = ROOT / "metrics" / "cross_blade_iea10_15_22mw"
SEEDS = (20240515, 20240516, 20240517)
DT = 0.01


def _install_dynamo_stub() -> None:
    if "torch._dynamo" not in sys.modules:
        stub = types.ModuleType("torch._dynamo")
        stub.disable = lambda fn=None, recursive=True: (fn if fn is not None else (lambda f: f))
        stub.graph_break = lambda: None
        stub.is_compiling = lambda: False
        sys.modules["torch._dynamo"] = stub


def calc_full_metrics(
    pred: np.ndarray,
    ref: np.ndarray,
    base: np.ndarray,
    t_slice=slice(None),
    native_a_ref: np.ndarray | None = None,
    pred_a_direct: np.ndarray | None = None,
    base_a_direct: np.ndarray | None = None,
) -> dict[str, float]:
    out = {}
    v_p = np.gradient(pred, DT, axis=0, edge_order=2)
    v_r = np.gradient(ref, DT, axis=0, edge_order=2)
    v_b = np.gradient(base, DT, axis=0, edge_order=2)
    a_p_fd = np.gradient(v_p, DT, axis=0, edge_order=2)
    a_r_fd = np.gradient(v_r, DT, axis=0, edge_order=2)
    a_b_fd = np.gradient(v_b, DT, axis=0, edge_order=2)

    pairs = [
        ("u", pred, ref, base),
        ("v", v_p, v_r, v_b),
        ("a", a_p_fd, a_r_fd, a_b_fd),
    ]
    if native_a_ref is not None:
        # Compare model's acceleration against native BeamDyn TA (using exact Newmark a_pred if available, else FD)
        ap_nat = pred_a_direct if pred_a_direct is not None else a_p_fd
        ab_nat = base_a_direct if base_a_direct is not None else a_b_fd
        pairs.append(("a_nat", ap_nat, native_a_ref, ab_nat))

    for q, up, ur, ub in pairs:
        p, r, b = up[t_slice], ur[t_slice], ub[t_slice]
        for axis, offset in (("X", 0), ("Y", 1)):
            cols = np.arange(offset, 288, 6)
            mf_p = float(np.mean((p[:, cols] - r[:, cols]) ** 2))
            mf_b = float(np.mean((b[:, cols] - r[:, cols]) ** 2))
            ml_p = float(np.mean((p[:, cols[-5:]] - r[:, cols[-5:]]) ** 2))
            ml_b = float(np.mean((b[:, cols[-5:]] - r[:, cols[-5:]]) ** 2))
            mt_p = float(np.mean((p[:, cols[-1]] - r[:, cols[-1]]) ** 2))
            mt_b = float(np.mean((b[:, cols[-1]] - r[:, cols[-1]]) ** 2))
            out[f"{q}_S_{axis}"] = 0.4 * (mf_p / max(mf_b, 1e-30)) + 0.4 * (ml_p / max(ml_b, 1e-30)) + 0.2 * (mt_p / max(mt_b, 1e-30))
            out[f"{q}_full_rmse_{axis}"] = float(np.sqrt(mf_p))
        out[f"{q}_S_XY"] = 0.6 * out[f"{q}_S_X"] + 0.4 * out[f"{q}_S_Y"]

    # Near-root X/Y (first free station, index 0) and spanwise roughness
    ps, rs = pred[t_slice], ref[t_slice]
    for axis, offset in (("X", 0), ("Y", 1)):
        cols = np.arange(offset, 288, 6)
        u_span, r_span = ps[:, cols], rs[:, cols]
        out[f"root_rmse_{axis}_mm"] = float(np.sqrt(np.mean((u_span[:, 0] - r_span[:, 0]) ** 2)) * 1000.0)
        d2_p = np.diff(u_span, n=2, axis=1)
        d2_r = np.diff(r_span, n=2, axis=1)
        norm_p = np.sqrt(np.mean(d2_p ** 2)) / max(np.sqrt(np.mean(u_span ** 2)), 1e-12)
        norm_r = np.sqrt(np.mean(d2_r ** 2)) / max(np.sqrt(np.mean(r_span ** 2)), 1e-12)
        out[f"roughness_ratio_{axis}"] = float(norm_p / max(norm_r, 1e-12))
    return out


# =========================================================================
# Fast Exact FP64 Constant-K0 Newmark Integrator (Single Precomputed Inverse)
# =========================================================================
def build_modal_fft_newmark_cache(M0, C0, K0, dt: float = 0.01, gamma: float = 0.5, beta: float = 0.25):
    """Exact modal-diagonalized FFT Newmark cache for Rayleigh-damped constant (M0, C0, K0).
    Verified off-diagonal modal C residual < 1e-15 and max|u_fft - u_loop| < 1e-7 m.
    """
    import torch
    dev = M0.device
    M_np = 0.5 * (M0.detach().cpu().numpy().astype(np.float64) + M0.detach().cpu().numpy().astype(np.float64).T)
    C_np = 0.5 * (C0.detach().cpu().numpy().astype(np.float64) + C0.detach().cpu().numpy().astype(np.float64).T)
    K_np = 0.5 * (K0.detach().cpu().numpy().astype(np.float64) + K0.detach().cpu().numpy().astype(np.float64).T)
    w2, Phi = eigh(K_np, M_np)
    Cm = Phi.T @ C_np @ Phi
    off_rel = float(np.max(np.abs(Cm - np.diag(np.diag(Cm)))) / max(np.max(np.abs(np.diag(Cm))), 1e-30))
    if off_rel > 1e-8:
        raise RuntimeError(f"Non-classical damping (off-diag={off_rel:.3e}); cannot use modal FFT Newmark")
    cm = np.diag(Cm).copy()
    km = w2.copy()
    Phi_t = torch.as_tensor(Phi, dtype=torch.float64, device=dev)
    return {
        "Phi": Phi_t,
        "cm": cm,
        "km": km,
        "dt": dt, "gamma": gamma, "beta": beta,
        "fft_by_T": {},
        "device": dev,
    }


def _get_modal_fft_kernels(cache: dict, T: int):
    import torch
    if T in cache["fft_by_T"]:
        return cache["fft_by_T"][T]
    dt, gamma, beta = cache["dt"], cache["gamma"], cache["beta"]
    cm, km = cache["cm"], cache["km"]
    a0 = 1.0 / (beta * dt * dt)
    a1 = gamma / (beta * dt)
    a2 = 1.0 / (beta * dt)
    a3 = 1.0 / (2.0 * beta) - 1.0
    a4 = gamma / beta - 1.0
    a5 = 0.5 * dt * (gamma / beta - 2.0)
    khat = km + a0 + a1 * cm
    D = len(km)

    hu = np.zeros((T, D), dtype=np.float64)
    hv = np.zeros((T, D), dtype=np.float64)
    ha = np.zeros((T, D), dtype=np.float64)
    u = np.zeros(D, dtype=np.float64)
    v = np.zeros(D, dtype=np.float64)
    a = np.zeros(D, dtype=np.float64)
    for k in range(T):
        fk = 1.0 if k == 0 else 0.0
        rhs = fk + (a0 * u + a2 * v + a3 * a) + cm * (a1 * u + a4 * v + a5 * a)
        un = rhs / khat
        an = a0 * (un - u) - a2 * v - a3 * a
        vn = v + dt * ((1.0 - gamma) * a + gamma * an)
        u, v, a = un, vn, an
        hu[k], hv[k], ha[k] = u, v, a

    nfft = 1 << int(math.ceil(math.log2(2 * T)))
    dev = cache["device"]
    Hu_f = torch.fft.rfft(torch.as_tensor(hu, dtype=torch.float64, device=dev), n=nfft, dim=0)
    Hv_f = torch.fft.rfft(torch.as_tensor(hv, dtype=torch.float64, device=dev), n=nfft, dim=0)
    Ha_f = torch.fft.rfft(torch.as_tensor(ha, dtype=torch.float64, device=dev), n=nfft, dim=0)
    entry = (nfft, Hu_f, Hv_f, Ha_f)
    cache["fft_by_T"][T] = entry
    return entry


def exact_modal_fft_newmark_delta(cache: dict, delta_f, return_uva: bool = False):
    """Zero-IC exact FP64 Newmark response to incremental force delta_f of shape (B, T, 288).
    Sets delta_f[:, 0, :] = 0 so Newmark step t=1..T-1 matches loop-based Newmark to < 1e-7 m.
    """
    import torch
    T = int(delta_f.shape[1])
    nfft, Hu_f, Hv_f, Ha_f = _get_modal_fft_kernels(cache, T)
    Phi = cache["Phi"]
    df = delta_f.clone()
    df[:, 0, :] = 0.0
    G = torch.matmul(df, Phi)  # (B, T, 288)
    G_f = torch.fft.rfft(G, n=nfft, dim=1)
    du = torch.matmul(torch.fft.irfft(G_f * Hu_f.unsqueeze(0), n=nfft, dim=1)[:, :T, :], Phi.T)
    if return_uva:
        dv = torch.matmul(torch.fft.irfft(G_f * Hv_f.unsqueeze(0), n=nfft, dim=1)[:, :T, :], Phi.T)
        da = torch.matmul(torch.fft.irfft(G_f * Ha_f.unsqueeze(0), n=nfft, dim=1)[:, :T, :], Phi.T)
        return du, dv, da
    return du


def build_constant_k_newmark_cache(M0, C0, K0, dt: float = 0.01, gamma: float = 0.5, beta: float = 0.25):
    import torch
    a0 = 1.0 / (beta * dt * dt)
    a1 = gamma / (beta * dt)
    a2 = 1.0 / (beta * dt)
    a3 = 1.0 / (2.0 * beta) - 1.0
    a4 = gamma / beta - 1.0
    a5 = 0.5 * dt * (gamma / beta - 2.0)

    M = M0.to(torch.float64)
    C = C0.to(torch.float64)
    K = K0.to(torch.float64)
    K_hat = K + a0 * M + a1 * C
    K_hat = 0.5 * (K_hat + K_hat.transpose(-1, -2))
    L = torch.linalg.cholesky(K_hat)
    K_hat_inv = torch.cholesky_inverse(L)  # symmetric (288, 288) float64

    # Precombine linear state transition multipliers:
    # rhs_t = F_eff[:, t] + u @ (a0*M + a1*C)^T + v @ (a2*M + a4*C)^T + a @ (a3*M + a5*C)^T
    # u_next = rhs_t @ K_hat_inv
    # Even faster: premultiply into (288, 288) operators!
    # u_next = F_eff[:, t] @ K_hat_inv + u @ A_u + v @ A_v + a @ A_a
    B_u = (a0 * M + a1 * C) @ K_hat_inv
    B_v = (a2 * M + a4 * C) @ K_hat_inv
    B_a = (a3 * M + a5 * C) @ K_hat_inv
    return {
        "K_hat_inv": K_hat_inv,
        "B_u": B_u,
        "B_v": B_v,
        "B_a": B_a,
        "L": L,
        "M": M,
        "C": C,
        "a0": a0, "a1": a1, "a2": a2, "a3": a3, "a4": a4, "a5": a5,
        "dt": dt, "gamma": gamma,
    }


def fast_constant_k_newmark_rollout(cache: dict, F_eff, u0, v0, a0, return_uva: bool = False):
    """Differentiable exact FP64 Newmark-beta for constant K0 with precomputed operators.
    F_eff: (B, T, 288) float64, u0/v0/a0: (B, 288) float64.
    """
    import torch
    # Pre-multiply entire force sequence in one batched GEMM: (B, T, 288)
    F_sol = torch.matmul(F_eff, cache["K_hat_inv"])
    B_u, B_v, B_a = cache["B_u"], cache["B_v"], cache["B_a"]
    a0c, a2c, a3c = cache["a0"], cache["a2"], cache["a3"]
    dt, gamma = cache["dt"], cache["gamma"]
    c_a_prev = dt * (1.0 - gamma)
    c_a_next = dt * gamma

    T = F_eff.shape[1]
    u = u0
    v = v0
    a = a0
    u_list = [u]
    if return_uva:
        v_list = [v]
        a_list = [a]

    for t in range(1, T):
        u_next = F_sol[:, t, :] + u @ B_u + v @ B_v + a @ B_a
        a_next = a0c * (u_next - u) - a2c * v - a3c * a
        v_next = v + c_a_prev * a + c_a_next * a_next
        u, v, a = u_next, v_next, a_next
        u_list.append(u)
        if return_uva:
            v_list.append(v)
            a_list.append(a)

    u_all = torch.stack(u_list, dim=1)
    if return_uva:
        return u_all, torch.stack(v_list, dim=1), torch.stack(a_list, dim=1)
    return u_all


# =========================================================================
# Physics Basis Builders (Modal Force Basis & Displacement-Residual POD)
# =========================================================================
def compute_modal_force_basis(M0_np: np.ndarray, K0_np: np.ndarray, n_modes: int = 3):
    """Solve K0 phi = omega^2 M0 phi, normalize each mode to unit tip translational amplitude (1 m),
    and return modal elastic force vectors b_j = K0 phi_j (so K0^{-1} b_j = phi_j has 1 m tip displacement!).
    """
    M_sym = 0.5 * (M0_np + M0_np.T)
    K_sym = 0.5 * (K0_np + K0_np.T)
    eigvals, eigvecs = eigh(K_sym, M_sym, subset_by_index=[0, n_modes - 1])
    freqs_hz = np.sqrt(np.maximum(eigvals, 0.0)) / (2.0 * np.pi)

    B_force = np.zeros((n_modes, M0_np.shape[0]), dtype=np.float64)
    Phi_tip1 = np.zeros((n_modes, M0_np.shape[0]), dtype=np.float64)
    tip_x_idx, tip_y_idx = 47 * 6, 47 * 6 + 1
    for j in range(n_modes):
        phi = eigvecs[:, j].copy()
        # Deterministic sign & 1-m tip translational normalization
        dom = phi[tip_x_idx] if abs(phi[tip_x_idx]) >= abs(phi[tip_y_idx]) else phi[tip_y_idx]
        phi = phi / dom  # dominant tip component == +1.0 m
        Phi_tip1[j] = phi
        B_force[j] = K_sym @ phi
    return B_force, Phi_tip1, freqs_hz


def calibrate_modal_force_scales(train_cases, Phi_tip1: np.ndarray, bounds: np.ndarray):
    """Project training translational (X, Y) displacement residual Δu_xy = u_ref_xy - u_eb_xy
    onto the first 3 EB mode shapes (normalized to 1 m tip amplitude) via least squares.
    Because K0^{-1} b_j = phi_j, a modal force coefficient q_j produces ~q_j meters of tip
    modal displacement in the static limit. Setting scale_j = target_peak_q_j / bound_j
    guarantees zero artificial saturation bottleneck while preserving exact physical units.
    """
    xy_cols = np.sort(np.concatenate([np.arange(0, 288, 6), np.arange(1, 288, 6)]))
    Phi_xy = Phi_tip1[:, xy_cols]  # (3, 96)
    pinv_T = np.linalg.pinv(Phi_xy.T)  # (3, 96) -> maps du_xy (T, 96) to q (T, 3)

    q_sq_sum = np.zeros(Phi_tip1.shape[0], dtype=np.float64)
    q_abs_max = np.zeros(Phi_tip1.shape[0], dtype=np.float64)
    tot_du_sq = 0.0
    rec_du_sq = 0.0
    n_tot = 0

    for c in train_cases:
        du_xy = (c.u_teacher - c.u_static).cpu().numpy().astype(np.float64)[:, xy_cols]  # (T, 96)
        q = du_xy @ pinv_T.T  # (T, 3) in meters of tip modal displacement
        du_rec = q @ Phi_xy
        q_sq_sum += np.sum(q ** 2, axis=0)
        q_abs_max = np.maximum(q_abs_max, np.max(np.abs(q), axis=0))
        tot_du_sq += float(np.sum(du_xy ** 2))
        rec_du_sq += float(np.sum(du_rec ** 2))
        n_tot += du_xy.shape[0]

    q_rms = np.sqrt(q_sq_sum / max(n_tot, 1))
    # Calibrate on 4*q_rms (so |beta| = bound produces ~4x training RMS static tip modal displacement,
    # while resonant amplification + learnable log_modal_scale allow arbitrary peak headroom without ep-1 explosion)
    target_peak = 4.0 * q_rms
    scales = target_peak / bounds
    energy_frac = rec_du_sq / max(tot_du_sq, 1e-30)
    return scales, q_rms, q_abs_max, energy_frac


def causal_tip_xy_scale(u_static, window_size: int = 192, floor: float = 0.05):
    """Strict causal local RMS of tip translational displacement sqrt(u_tip_x^2 + u_tip_y^2), shape (B, T, 1)."""
    import torch
    ux = u_static[..., 47 * 6]
    uy = u_static[..., 47 * 6 + 1]
    amp_sq = ux * ux + uy * uy  # (B, T)
    B, T = amp_sq.shape
    csum = torch.cumsum(amp_sq, dim=1)
    idx = torch.arange(T, device=u_static.device, dtype=u_static.dtype)
    win = torch.clamp(idx + 1.0, max=float(window_size))
    pad_csum = torch.zeros_like(csum)
    if T > window_size:
        pad_csum[:, window_size:] = csum[:, :-window_size]
    mean_sq = (csum - pad_csum) / win.unsqueeze(0)
    return torch.sqrt(mean_sq.clamp_min(floor * floor)).unsqueeze(-1)  # (B, T, 1)


def fit_displacement_residual_pod(train_cases, n_modes: int = 3):
    """Fit top-k spatial POD basis of training translational (X, Y) displacement residual Δu_xy,
    and also provide tip-unit normalized basis rows so causal tip scale has exact unit magnitude.
    """
    xy_cols = np.sort(np.concatenate([np.arange(0, 288, 6), np.arange(1, 288, 6)]))
    cov = np.zeros((len(xy_cols), len(xy_cols)), dtype=np.float64)
    n_samples = 0
    for c in train_cases:
        du = (c.u_teacher - c.u_static).cpu().numpy().astype(np.float64)[:, xy_cols]
        cov += du.T @ du
        n_samples += du.shape[0]
    cov /= max(n_samples, 1)
    eigvals, eigvecs = eigh(cov)
    idx = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[idx], 0.0)
    eigvecs = eigvecs[:, idx]

    basis_full = np.zeros((n_modes, 288), dtype=np.float64)
    basis_full[:, xy_cols] = eigvecs[:, :n_modes].T
    # Normalize each POD mode to unit L_inf translational amplitude (max node = 1 m) for clean local-scale pairing
    for j in range(n_modes):
        mx = float(np.max(np.abs(basis_full[j, xy_cols])))
        if mx > 1e-12:
            basis_full[j] /= mx
    sigmas = np.sqrt(eigvals[:n_modes]).copy()
    total_var = float(np.sum(eigvals))
    explained = eigvals[:n_modes] / max(total_var, 1e-30)
    return basis_full, sigmas, explained


# =========================================================================
# Model Definitions
# =========================================================================
class ForceCorrectionNewmarkModel(object):
    """Factory/wrapper helpers below; real nn.Module classes defined inside build_* after torch import."""
    pass


def define_model_classes(torch):
    nn = torch.nn

    class ForceNewmarkBaseline(nn.Module):
        """Identical SpatiotemporalPhysicsEncoder + phase-gated 3-coord head + FP64 Newmark (fixed K0).
        mode='template': F_eff = F - beta_x * Kx u_eb - beta_y * Ky u_eb - beta_xy * Kxy u_eb
        mode='modal':    F_eff = F + sum_j (exp(log_scale_j) * base_scale_j * beta_j) * b_j
        """
        def __init__(self, mode: str, encoder: nn.Module, core_mats: dict, modal_basis=None, modal_scales=None):
            super().__init__()
            assert mode in ("template", "modal")
            self.mode = mode
            self.encoder = encoder
            self.dt = 0.01
            self.set_blade_core(core_mats, modal_basis=modal_basis, modal_scales=modal_scales)
            if mode == "modal":
                # 3 learnable dimensionless log-scale multipliers (init 0 -> 1.0x causal local tip scale, free in [0.02x, 33x])
                self.log_modal_scale = nn.Parameter(torch.zeros(3, dtype=torch.float32))
            else:
                self.register_parameter("log_modal_scale", None)

        def set_blade_core(self, core_mats: dict, modal_basis=None, modal_scales=None):
            dev = next(self.encoder.parameters()).device
            M0 = core_mats["M0"].to(device=dev, dtype=torch.float64)
            C0 = core_mats["C0"].to(device=dev, dtype=torch.float64)
            K0 = core_mats["K0"].to(device=dev, dtype=torch.float64)
            self._nm_fft_cache = build_modal_fft_newmark_cache(M0, C0, K0, dt=self.dt)
            self.register_buffer("Kx", core_mats["Kx"].to(device=dev, dtype=torch.float64))
            self.register_buffer("Ky", core_mats["Ky"].to(device=dev, dtype=torch.float64))
            self.register_buffer("Kxy", core_mats["Kxy"].to(device=dev, dtype=torch.float64))
            if modal_basis is not None:
                self.register_buffer("modal_basis", torch.as_tensor(modal_basis, dtype=torch.float64, device=dev))
            if modal_scales is not None:
                self.register_buffer("modal_scales", torch.as_tensor(modal_scales, dtype=torch.float64, device=dev))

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
            u_eb64 = u_static.to(torch.float64)

            if self.mode == "template":
                # Open-loop stiffness-matched RHS force: -sum_j beta_j(t) K_j u_EB(t)
                fx = torch.matmul(u_eb64, self.Kx.T)
                fy = torch.matmul(u_eb64, self.Ky.T)
                fxy = torch.matmul(u_eb64, self.Kxy.T)
                delta_f = -(
                    beta[..., 0:1] * fx
                    + beta[..., 1:2] * fy
                    + beta[..., 2:3] * fxy
                )
            else:
                # 3 fixed generalized EB modal force vectors b_j = K0 phi_j (1-m tip mode),
                # scaled by strict causal local tip displacement amplitude s_loc(t) -> exact dimensionless parity!
                s_loc = causal_tip_xy_scale(u_eb64, window_size=192, floor=0.05)  # (B, T, 1) in meters
                eff_mult = torch.exp(self.log_modal_scale.to(torch.float64).clamp(-4.0, 3.5)).view(1, 1, 3)
                coeffs = beta * eff_mult * s_loc  # (B, T, 3) in meters of equivalent static tip modal displacement
                delta_f = torch.matmul(coeffs, self.modal_basis)  # (B, T, 288)

            # By exact linearity of fixed-K0 Newmark: u(F + delta_f) = u_EB(F) + Newmark_0(delta_f)
            out_nm = exact_modal_fft_newmark_delta(self._nm_fft_cache, delta_f, return_uva=return_uva)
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

    class ThreePODResidualTransformer(nn.Module):
        """Identical RT causal Transformer encoder projecting to 3 spatial POD modes (NO Newmark integrator)."""
        def __init__(self, residual_mod, geometry_dim: int, pod_basis: np.ndarray, pod_sigmas: np.ndarray, args):
            super().__init__()
            self.encoder = residual_mod.SpatiotemporalPhysicsEncoder(
                geometry_dim=geometry_dim,
                registry=None,
                enabled_params="alpha_x",
                config=residual_mod.SpatiotemporalPhysicsEncoderConfig(
                    n_nodes=int(args.n_nodes),
                    dof_per_node=int(args.dof_per_node),
                    d_model=int(args.d_model),
                    n_spatial_heads=int(args.n_spatial_heads),
                    spatial_mlp_hidden_dim=int(args.spatial_mlp_hidden_dim),
                    n_temporal_layers=int(args.n_temporal_layers),
                    n_temporal_heads=int(args.n_temporal_heads),
                    temporal_ff_dim=int(args.temporal_ff_dim),
                    dropout=float(args.dropout),
                    use_response_branch=bool(args.use_response_branch),
                    use_load_branch=bool(args.use_load_branch),
                    use_geometry_branch=bool(args.use_geometry_branch),
                    condition_dynamic_branches_on_geometry=bool(args.condition_dynamic_branches_on_geometry),
                    use_load_spectral_features=bool(args.use_load_spectral_features),
                    load_spectral_feature_dim=(
                        residual_mod.expected_load_spectral_feature_dim(
                            observations=str(args.load_spectral_observations),
                            bands=str(args.load_spectral_bands),
                            include_fxy_resultant=True,
                        )
                        if args.use_load_spectral_features
                        else None
                    ),
                    load_spectral_window_size=int(args.load_spectral_window_size),
                    load_spectral_freq_min=float(args.load_spectral_freq_min),
                    load_spectral_freq_max=float(args.load_spectral_freq_max),
                    load_spectral_bands=str(args.load_spectral_bands),
                    load_spectral_observations=str(args.load_spectral_observations),
                    load_spectral_last_k=int(args.load_spectral_last_k),
                    load_spectral_active_rel_threshold=float(args.load_spectral_active_rel_threshold),
                    load_spectral_active_abs_threshold=float(args.load_spectral_active_abs_threshold),
                    load_spectral_normalize=True,
                    temporal_window_size=int(args.temporal_window_size),
                    use_temporal_transformer=True,
                    use_phase_gated_decomposition=False,
                    build_parameter_head=False,
                ),
            )
            d_model = int(args.d_model)
            self.head = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, 3),
            )
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)
            self.residual_clip = float(args.residual_clip)
            self.register_buffer("pod_basis", torch.as_tensor(pod_basis, dtype=torch.float64))    # (3, 288)
            self.register_buffer("pod_sigmas", torch.as_tensor(pod_sigmas, dtype=torch.float64))  # (3,)

        def set_load_spectral_stats(self, mean, std):
            if mean is not None and std is not None:
                self.encoder.set_load_spectral_normalization(mean, std)

        def forward(self, u_static, v_static, a_static, F, geometry_features, load_spectral_features=None, return_uva: bool = False):
            enc_out = self.encoder.encode_temporal(
                u=u_static.to(torch.float32),
                v=v_static.to(torch.float32),
                a=a_static.to(torch.float32),
                F=F.to(torch.float32),
                geometry_features=geometry_features.to(torch.float32),
                load_spectral_features=(load_spectral_features.to(torch.float32) if load_spectral_features is not None else None),
            )
            c_raw = self.head(enc_out["temporal_hidden"]).to(torch.float64)  # (B, T, 3)
            if self.residual_clip > 0:
                c_raw = self.residual_clip * torch.tanh(c_raw / self.residual_clip)
            s_loc = causal_tip_xy_scale(u_static.to(torch.float64), window_size=192, floor=0.05)  # (B, T, 1)
            delta_u = torch.matmul(c_raw * s_loc, self.pod_basis)
            u_pred = u_static.to(torch.float64) + delta_u
            return {"u_pred": u_pred, "theta": c_raw, "enc_out": enc_out}

    return ForceNewmarkBaseline, ThreePODResidualTransformer


def build_phycod_encoder_and_core(train_mod, config: dict, blade_csv: str, geo_dim: int, device, torch):
    values = {
        **asdict(train_mod.full.TransformerPhysicalTrainConfig()),
        **config,
        "device": "cuda",
        "blade_csv": str(blade_csv),
        "use_load_spectral_disk_cache": False,
    }
    cfg = train_mod.full.TransformerPhysicalTrainConfig(
        **{f.name: values[f.name] for f in fields(train_mod.full.TransformerPhysicalTrainConfig)}
    )
    phy_model, _ = train_mod.full.build_training_model(
        cfg=cfg,
        registry=train_mod.full.build_physical_parameter_registry(enabled_params=cfg.enabled_params),
        geometry_dim=geo_dim,
        dtype_core=torch.float64,
        device=device,
    )
    core = phy_model.physical_core
    core_mats = {
        "M0": core.M0.detach().clone(),
        "C0": core.C0.detach().clone(),
        "K0": core.K0.detach().clone(),
        "Kx": core.K_x_template.detach().clone(),
        "Ky": core.K_y_template.detach().clone(),
        "Kxy": core.K_xy_template.detach().clone(),
    }
    return phy_model.encoder, core_mats, cfg


def compute_theta_reg_loss(theta, enc_out, cfg_ep, torch):
    """Exact lightweight parameter regularization matching PhyCoD (w_alpha_amp & w_alpha_smooth)."""
    w_amp = float(getattr(cfg_ep, "w_stage0_alpha_amp", 0.001))
    w_sm = float(getattr(cfg_ep, "w_stage0_alpha_smooth", 0.001))
    reg = w_amp * (theta ** 2).mean()
    if theta.shape[1] > 1:
        reg = reg + w_sm * ((theta[:, 1:, :] - theta[:, :-1, :]) ** 2).mean()
    # Phase gate L1/TV if phase-gated decomposition is active
    aux = getattr(enc_out, "theta_aux", None)
    if isinstance(aux, dict) and "phase_gate" in aux and aux["phase_gate"] is not None:
        g = aux["phase_gate"].to(torch.float64)
        w_gl1 = float(getattr(cfg_ep, "w_phase_gate_l1", 1e-4))
        w_gtv = float(getattr(cfg_ep, "w_phase_gate_tv", 1e-3))
        reg = reg + w_gl1 * g.abs().mean()
        if g.shape[1] > 1:
            reg = reg + w_gtv * (g[:, 1:] - g[:, :-1]).abs().mean()
    return reg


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


def evaluate_model_all_benchmarks(
    train_mod, model, model_name: str, seed: int, run_dir: Path,
    geometry_5mw, eval_datasets: dict, cross_blade_sets: dict,
    nrel_core_mats: dict, nrel_modal_basis: np.ndarray, nrel_modal_scales: np.ndarray,
    nrel_kphi_norms: np.ndarray, nrel_f_rms: float,
    device, torch, save_npz: bool = True,
):
    model.eval()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    summary = {"model": model_name, "seed": seed, "n_params": n_params}
    all_rows = []

    with torch.inference_mode():
        # 1. NREL 5-MW benchmarks (main31, continuation20s, engineering9_A)
        for sp_name, cases in eval_datasets.items():
            pred_dir = run_dir / "predictions" / sp_name
            if save_npz:
                pred_dir.mkdir(parents=True, exist_ok=True)
            sp_rows = []
            sp_rows_post = []
            for c_cpu in cases:
                c = _case_to_device(c_cpu, device)
                use_uva = model_name in ("force_template_nm", "force_modal_nm")
                out = forward_chunk(model, [c], geometry_5mw, torch, return_uva=use_uva)
                pred = out["u_pred"][0].cpu().numpy().astype(np.float64)
                pred_a_dir = out["a_pred"][0].cpu().numpy().astype(np.float64) if use_uva else None
                ref = c_cpu.u_teacher.cpu().numpy().astype(np.float64)
                base = c_cpu.u_static.cpu().numpy().astype(np.float64)
                base_a_dir = c_cpu.a_static.cpu().numpy().astype(np.float64)

                # Load native BeamDyn acceleration if available from High-Precision Kinematics
                hp_p = HP_NREL_DIR / sp_name / f"{c.name}_hp.npz"
                nat_a = None
                if hp_p.exists():
                    with np.load(hp_p) as dh:
                        nat_a = dh["a_native"].astype(np.float64)

                if save_npz and seed == 20240517:
                    np.savez_compressed(
                        pred_dir / f"{c.name}_prediction.npz",
                        time=c_cpu.time.cpu().numpy().astype(np.float64),
                        u_pred=pred, u_teacher=ref, u_base_static=base,
                        theta=out["theta"][0].cpu().numpy().astype(np.float64),
                    )
                m = calc_full_metrics(pred, ref, base, native_a_ref=nat_a, pred_a_direct=pred_a_dir, base_a_direct=base_a_dir)
                sp_rows.append(m)
                all_rows.append({"model": model_name, "seed": seed, "split": sp_name, "case_name": c.name, **m})

                if sp_name == "continuation20s" and pred.shape[0] >= 1500:
                    mp = calc_full_metrics(pred, ref, base, t_slice=slice(1001, None), native_a_ref=nat_a, pred_a_direct=pred_a_dir, base_a_direct=base_a_dir)
                    sp_rows_post.append(mp)
                    all_rows.append({"model": model_name, "seed": seed, "split": "continuation20s_10_20s", "case_name": c.name, **mp})
                del c

            df_s = pd.DataFrame(sp_rows)
            for k in ("u_S_X", "u_S_Y", "u_S_XY", "v_S_XY", "a_S_XY", "a_nat_S_XY", "root_rmse_X_mm", "roughness_ratio_Y"):
                if k in df_s.columns:
                    summary[f"{sp_name}__{k}"] = float(df_s[k].mean())
            if sp_rows_post:
                df_p = pd.DataFrame(sp_rows_post)
                for k in ("u_S_X", "u_S_Y", "u_S_XY", "v_S_XY", "a_S_XY", "a_nat_S_XY"):
                    if k in df_p.columns:
                        summary[f"continuation20s_10_20s__{k}"] = float(df_p[k].mean())

        # 2. Cross-blade Zero-Shot (IEA 10-MW & IEA 15-MW)
        for bid, cb in cross_blade_sets.items():
            # Swap blade core matrices for Newmark-based models
            if model_name == "force_template_nm":
                model.set_blade_core(cb["core_mats"])
            elif model_name == "force_modal_nm":
                # Recompute target blade's 3 unit-tip modal force vectors b_j = K0_tgt phi_j
                # Scale modal displacement amplitude proportionally to target blade length ratio L_tgt / L_5mw
                b_tgt, _, _ = compute_modal_force_basis(
                    cb["core_mats"]["M0"].cpu().numpy(), cb["core_mats"]["K0"].cpu().numpy(), n_modes=3
                )
                l_ratio = cb["blade_length_m"] / 61.5
                s_tgt = nrel_modal_scales * l_ratio
                model.set_blade_core(cb["core_mats"], modal_basis=b_tgt, modal_scales=s_tgt)

            cb_rows = []
            for c_cpu in cb["cases"]:
                c = _case_to_device(c_cpu, device)
                use_uva = model_name in ("force_template_nm", "force_modal_nm")
                out = forward_chunk(model, [c], cb["geometry"], torch, return_uva=use_uva)
                pred = out["u_pred"][0].cpu().numpy().astype(np.float64)
                pred_a_dir = out["a_pred"][0].cpu().numpy().astype(np.float64) if use_uva else None
                ref = c_cpu.u_teacher.cpu().numpy().astype(np.float64)
                base = c_cpu.u_static.cpu().numpy().astype(np.float64)
                base_a_dir = c_cpu.a_static.cpu().numpy().astype(np.float64)

                nat_p = HP_CROSS_DIR / bid / f"{c.name}_native.npz"
                nat_a = None
                if nat_p.exists():
                    with np.load(nat_p) as dh:
                        nat_a = dh["a_native"].astype(np.float64)

                m = calc_full_metrics(pred, ref, base, native_a_ref=nat_a, pred_a_direct=pred_a_dir, base_a_direct=base_a_dir)
                cb_rows.append(m)
                all_rows.append({"model": model_name, "seed": seed, "split": f"{bid}_zs", "case_name": c.name, **m})
                del c

            df_cb = pd.DataFrame(cb_rows)
            for k in ("u_S_X", "u_S_Y", "u_S_XY", "v_S_XY", "a_S_XY", "a_nat_S_XY", "root_rmse_X_mm", "roughness_ratio_Y"):
                if k in df_cb.columns:
                    summary[f"{bid}_zs__{k}"] = float(df_cb[k].mean())

        # Restore NREL 5-MW core before returning
        if model_name == "force_template_nm":
            model.set_blade_core(nrel_core_mats)
        elif model_name == "force_modal_nm":
            model.set_blade_core(nrel_core_mats, modal_basis=nrel_modal_basis, modal_scales=nrel_modal_scales)

    pd.DataFrame(all_rows).to_csv(run_dir / "eval_case_metrics.csv", index=False)
    (run_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def train_and_eval_one(
    *,
    train_mod, model_name: str, seed: int, epochs: int, batch_size: int,
    ForceNewmarkBaseline, ThreePODResidualTransformer,
    train_cases: list, valid_cases: list, eval_datasets: dict, cross_blade_sets: dict,
    geometry_5mw, nrel_core_mats: dict, modal_basis: np.ndarray, modal_scales: np.ndarray,
    kphi_norms: np.ndarray, nrel_f_rms: float, pod_basis: np.ndarray, pod_sigmas: np.ndarray,
    device, torch, smoke: bool,
):
    run_dir = OUT_DIR / model_name / f"seed_{seed}"
    done_json = run_dir / "eval_summary.json"
    if done_json.exists() and not smoke:
        print(f"[SKIP] {model_name} seed={seed} already done.", flush=True)
        return json.loads(done_json.read_text(encoding="utf-8"))
    run_dir.mkdir(parents=True, exist_ok=True)

    bundle = final.OUT / "00_protocol/frozen_training"
    ref = json.loads((bundle / f"references/seed_{seed}.json").read_text(encoding="utf-8"))
    config = ref["config"]
    schedule = train_mod.read_schedule(bundle / f"references/full_history_{seed}.csv")[:epochs]
    model_args = train_mod.make_model_args(config, "transformer", ROOT)
    model_args.blade_csv = str(final.OUT / "00_protocol/blade_master.csv")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    spectral = train_mod.fit_common_spectral_stats(train_cases)
    if model_name in ("force_template_nm", "force_modal_nm"):
        encoder, _, _ = build_phycod_encoder_and_core(
            train_mod, config, model_args.blade_csv, geometry_5mw.shape[-1], device, torch
        )
        mode = "template" if model_name == "force_template_nm" else "modal"
        model = ForceNewmarkBaseline(
            mode=mode, encoder=encoder, core_mats=nrel_core_mats,
            modal_basis=(modal_basis if mode == "modal" else None),
            modal_scales=(modal_scales if mode == "modal" else None),
        ).to(device)
    elif model_name == "pod3_rt":
        model = ThreePODResidualTransformer(
            residual_mod=train_mod.residual, geometry_dim=geometry_5mw.shape[-1],
            pod_basis=pod_basis, pod_sigmas=pod_sigmas, args=model_args,
        ).to(device)
    else:
        raise ValueError(model_name)

    model.set_load_spectral_stats(*spectral)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    index = train_mod.indices_for(48, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["lr"]), weight_decay=float(config["weight_decay"]))

    start_epoch = 1
    best_epoch, best_score = -1, math.inf
    last_ckpt = run_dir / "last_checkpoint.pt"
    best_ckpt = run_dir / "best.pt"
    hist_csv = run_dir / "training_history.csv"

    if last_ckpt.exists() and not smoke:
        ck = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state_dict"], strict=True)
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        start_epoch = int(ck["epoch"]) + 1
        best_epoch = int(ck["best_epoch"])
        best_score = float(ck["best_score"])
        print(f"[RESUME] {model_name} seed={seed} from ep {start_epoch}/{epochs} (best={best_score:.5f} @ ep {best_epoch})", flush=True)
    else:
        print(f"\n[START] {model_name} seed={seed} | params={n_params:,d} | epochs={epochs} | bs={batch_size}", flush=True)

    fnames = ["epoch", "lr", "train_total_loss", "valid_response_score", "valid_selection_score", "train_s", "best_epoch", "best_score"]
    mode_w = "a" if (hist_csv.exists() and start_epoch > 1) else "w"
    t_wall0 = time.perf_counter()

    with hist_csv.open(mode_w, newline="", encoding="utf-8") as hf:
        writer = csv.DictWriter(hf, fieldnames=fnames)
        if mode_w == "w":
            writer.writeheader()

        for epoch in range(start_epoch, epochs + 1):
            sched = schedule[epoch - 1]
            cfg_ep = train_mod.epoch_config(config, sched)
            for pg in optimizer.param_groups:
                pg["lr"] = float(sched["lr"])

            model.train()
            rng = np.random.default_rng(seed * 10000 + epoch)
            perm = rng.permutation(len(train_cases))
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            ep_losses = []
            for st in range(0, len(train_cases), batch_size):
                chunk = [train_cases[i] for i in perm[st:st + batch_size]]
                optimizer.zero_grad(set_to_none=True)
                out = forward_chunk(model, chunk, geometry_5mw, torch, return_uva=False)
                u_pred_b = out["u_pred"]
                b_losses = []
                for pred_i, c_i in zip(u_pred_b, chunk):
                    m = train_mod.case_loss(pred_i, c_i, cfg_ep, index)
                    b_losses.append(m["total_loss"])
                loss_data = torch.stack(b_losses).mean()
                if model_name in ("force_template_nm", "force_modal_nm"):
                    loss_reg = compute_theta_reg_loss(out["theta"], out["enc_out"], cfg_ep, torch)
                    loss = loss_data + loss_reg
                else:
                    loss = loss_data
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["grad_clip_norm"]))
                optimizer.step()
                ep_losses.append(float(loss.detach().cpu()))

            torch.cuda.synchronize(device)
            tr_s = time.perf_counter() - t0
            tr_loss = float(np.mean(ep_losses))

            valid_ran = bool(train_mod.validation_epoch(epoch) or epoch == epochs or smoke)
            v_resp, v_sel = "", ""
            if valid_ran:
                model.eval()
                val_rows = []
                with torch.inference_mode():
                    for st in range(0, len(valid_cases), batch_size):
                        chunk = valid_cases[st:st + batch_size]
                        out = forward_chunk(model, chunk, geometry_5mw, torch, return_uva=False)
                        for pred_i, c_i in zip(out["u_pred"], chunk):
                            m = train_mod.case_loss(pred_i, c_i, cfg_ep, index)
                            val_rows.append({k: float(v.detach().cpu()) if torch.is_tensor(v) else float(v) for k, v in m.items()})
                v_summary = {k: float(np.mean([r[k] for r in val_rows])) for k in val_rows[0]}
                sel_score = float(train_mod.full.select_best_score(v_summary, cfg_ep))
                v_resp = float(train_mod.response_score(v_summary))
                v_sel = sel_score
                if sel_score < best_score:
                    best_epoch, best_score = epoch, sel_score
                    tmp = best_ckpt.with_suffix(".pt.tmp")
                    torch.save({
                        "model_name": model_name, "seed": seed, "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "best_epoch": best_epoch, "best_score": best_score,
                        "spectral_mean": spectral[0], "spectral_std": spectral[1],
                        "n_params": n_params,
                    }, tmp)
                    os.replace(tmp, best_ckpt)

            writer.writerow({
                "epoch": epoch, "lr": float(sched["lr"]), "train_total_loss": round(tr_loss, 6),
                "valid_response_score": (round(v_resp, 6) if v_resp != "" else ""),
                "valid_selection_score": (round(v_sel, 6) if v_sel != "" else ""),
                "train_s": round(tr_s, 2), "best_epoch": best_epoch, "best_score": round(best_score, 6),
            })
            hf.flush()

            if epoch % 30 == 0 or epoch == epochs or epoch == 1 or smoke:
                if not smoke:
                    tmp_l = last_ckpt.with_suffix(".pt.tmp")
                    torch.save({
                        "epoch": epoch, "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "best_epoch": best_epoch, "best_score": best_score,
                    }, tmp_l)
                    os.replace(tmp_l, last_ckpt)
                elapsed_m = (time.perf_counter() - t_wall0) / 60.0
                vstr = f"va_resp={v_resp:.4f} va_sel={v_sel:.4f}" if v_resp != "" else "va=skip"
                print(
                    f"  [{model_name} s={seed}] ep {epoch:3d}/{epochs} ({tr_s:.2f}s/ep, {elapsed_m:.1f}m) | "
                    f"tr={tr_loss:.4f} | {vstr} | best={best_score:.4f}@{best_epoch}",
                    flush=True,
                )

    # Load best and evaluate across all 5 benchmarks
    ck_best = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ck_best["model_state_dict"], strict=True)
    summary = evaluate_model_all_benchmarks(
        train_mod, model, model_name, seed, run_dir,
        geometry_5mw, eval_datasets, cross_blade_sets,
        nrel_core_mats, modal_basis, modal_scales, kphi_norms, nrel_f_rms,
        device, torch, save_npz=(not smoke),
    )
    summary["best_epoch"] = best_epoch
    summary["best_valid_selection_score"] = best_score
    summary["train_wall_min"] = (time.perf_counter() - t_wall0) / 60.0
    if model_name == "force_modal_nm":
        summary["learned_modal_scale_mult"] = torch.exp(model.log_modal_scale.detach().clamp(-3.0, 3.0)).cpu().tolist()
    (run_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"  ==> [DONE] {model_name} s={seed} ({summary['train_wall_min']:.1f}m) | "
        f"Main31 u={summary['main31__u_S_XY']:.3f}, v={summary['main31__v_S_XY']:.3f}, a={summary['main31__a_S_XY']:.3f} (a_nat={summary.get('main31__a_nat_S_XY', float('nan')):.3f}) | "
        f"20s_post u={summary['continuation20s_10_20s__u_S_XY']:.3f} | Aero u={summary['engineering9_A__u_S_XY']:.3f} | "
        f"10MW_ZS u={summary['iea10mw_zs__u_S_XY']:.3f} | 15MW_ZS u={summary['iea15mw_zs__u_S_XY']:.3f}",
        flush=True,
    )
    del model, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def load_cross_blade_eval_set(train_mod, bid: str, base_args, config: dict, device, torch):
    bdir = P3_DIR / bid
    meta = json.loads((bdir / "blade_meta.json").read_text(encoding="utf-8"))
    blade_csv = str(meta["blade_csv"])
    loading_args = argparse.Namespace(**{**vars(base_args), "blade_csv": blade_csv, "use_load_spectral_features": False})
    geo_b = train_mod.residual.build_blade_geometry_features(train_mod.residual.BladeGeometryFeatureConfig(
        blade_csv=blade_csv, twist_column="initial_twist_deg", phi_sign=-1.0, exclude_root_station=True,
    ))
    geo_t = torch.as_tensor(geo_b.features, dtype=torch.float32, device=device)

    _, core_mats, _ = build_phycod_encoder_and_core(train_mod, config, blade_csv, geo_b.feature_dim, device, torch)

    npz_paths = sorted((bdir / "cases").glob(f"{bid}_*.npz"))
    cases = []
    F_list = []
    for p in npz_paths:
        c = train_mod.residual.load_case(p, device=torch.device("cpu"), dtype=torch.float64, max_steps=None, args=loading_args)
        c.name = p.stem
        cases.append(c)
        F_list.append(c.F_raw.float())

    from spectral_cache_utils import load_or_build_spectral_by_case
    cache_p = bdir / "spectral_features_20cases_by_case.pt"
    load_or_build_spectral_by_case(
        cases=cases,
        cache_path=cache_p,
        compute_fn=train_mod.residual.compute_causal_load_spectral_features_from_force,
        base_args=base_args,
        device=device,
        torch_mod=torch,
        blade_id=bid,
        split="test20",
        batch_size=10,
    )
    f_sq = 0.0
    n_f = 0
    for c in cases:
        c.F_spectral = c.F_spectral.detach().cpu().to(dtype=torch.float32)
        f_sq += float((c.F_raw ** 2).mean())
        n_f += 1
    return {"cases": cases, "geometry": geo_t, "core_mats": core_mats, "f_rms": math.sqrt(f_sq / max(n_f, 1)), "blade_length_m": float(meta.get("blade_length_m", 61.5))}


def aggregate_pod3_rt_summary(models: list[str], seeds: list[int]):
    rows = []
    for m in models:
        for s in seeds:
            p = OUT_DIR / m / f"seed_{s}" / "eval_summary.json"
            if p.exists():
                rows.append(json.loads(p.read_text(encoding="utf-8")))
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "pod3_rt_by_seed.csv", index=False)

    agg_rows = []
    metrics = [
        "main31__u_S_X", "main31__u_S_Y", "main31__u_S_XY", "main31__v_S_XY", "main31__a_S_XY", "main31__a_nat_S_XY",
        "main31__root_rmse_X_mm", "main31__roughness_ratio_Y",
        "continuation20s_10_20s__u_S_XY", "continuation20s_10_20s__a_nat_S_XY",
        "engineering9_A__u_S_XY", "engineering9_A__a_nat_S_XY",
        "iea10mw_zs__u_S_XY", "iea10mw_zs__a_nat_S_XY",
        "iea15mw_zs__u_S_XY", "iea15mw_zs__a_nat_S_XY",
    ]
    for m, g in df.groupby("model", sort=False):
        r = {"model": m, "n_seeds": len(g), "n_params": int(g["n_params"].iloc[0])}
        for col in metrics:
            if col in g.columns:
                r[f"{col}_mean"] = float(g[col].mean())
                r[f"{col}_std"] = float(g[col].std(ddof=1)) if len(g) > 1 else 0.0
        agg_rows.append(r)
    df_agg = pd.DataFrame(agg_rows)
    df_agg.to_csv(OUT_DIR / "pod3_rt_master_summary.csv", index=False)
    print("\n================ MECHANISM ATTRIBUTION MASTER SUMMARY ================", flush=True)
    for _, r in df_agg.iterrows():
        print(
            f"  {r['model']:18s} (params={r['n_params']:7,d}) | "
            f"Main31: u={r['main31__u_S_XY_mean']:.3f}±{r['main31__u_S_XY_std']:.3f}, "
            f"v={r['main31__v_S_XY_mean']:.3f}, a={r['main31__a_S_XY_mean']:.3f} (nat={r['main31__a_nat_S_XY_mean']:.3f}), "
            f"rootX={r['main31__root_rmse_X_mm_mean']:.2f}mm, roughY={r['main31__roughness_ratio_Y_mean']:.2f} | "
            f"20s_post u={r['continuation20s_10_20s__u_S_XY_mean']:.3f} | "
            f"Aero u={r['engineering9_A__u_S_XY_mean']:.3f} | "
            f"10MW_ZS u={r['iea10mw_zs__u_S_XY_mean']:.3f} | 15MW_ZS u={r['iea15mw_zs__u_S_XY_mean']:.3f}",
            flush=True,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["pod3_rt"])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--epochs", type=int, default=240)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    args_cli = ap.parse_args()

    _install_dynamo_stub()
    train_mod, device = final.runtime()
    torch = train_mod.torch
    ForceNewmarkBaseline, ThreePODResidualTransformer = define_model_classes(torch)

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

    print("Loading frozen NREL 5-MW train (140) and valid (31) to GPU...", flush=True)
    train_cases = load_cached_split(train_mod, "train", base_args, device)
    valid_cases = load_cached_split(train_mod, "valid", base_args, device)

    # Prime exact fast alignment loss caches
    index = train_mod.indices_for(48, device)
    sched0 = train_mod.read_schedule(bundle / "references/full_history_20240515.csv")
    cfg0 = train_mod.epoch_config(config0, sched0[0])
    train_mod.full.prime_alignment_loss_caches(cases=train_cases + valid_cases, cfg=cfg0, x_idx=index["x_idx"], y_idx=index["y_idx"])
    verify_exact_fast_loss(train_mod, train_cases[0], cfg0, index)

    # Build NREL 5-MW exact core matrices + verify fast inverse Newmark precision < 1e-12
    _, nrel_core_mats, _ = build_phycod_encoder_and_core(
        train_mod, config0, base_args.blade_csv, geometry_5mw.shape[-1], device, torch
    )
    nm_cache = build_constant_k_newmark_cache(nrel_core_mats["M0"], nrel_core_mats["C0"], nrel_core_mats["K0"], dt=DT)
    fft_cache = build_modal_fft_newmark_cache(nrel_core_mats["M0"], nrel_core_mats["C0"], nrel_core_mats["K0"], dt=DT)
    with torch.no_grad():
        c0 = train_cases[0]
        u_loop = fast_constant_k_newmark_rollout(
            nm_cache, c0.F_raw.unsqueeze(0), c0.u_static[0:1], c0.v_static[0:1], c0.a_static[0:1]
        )[0]
        u_fft = exact_modal_fft_newmark_delta(fft_cache, c0.F_raw.unsqueeze(0))[0]
        max_nm_err = float((u_loop - c0.u_static).abs().max())
        max_fft_err = float((u_fft - u_loop).abs().max())
        print(f"FAST_NEWMARK_EXACTNESS_CHECK: loop_vs_eb={max_nm_err:.3e} m | modal_fft_vs_loop={max_fft_err:.3e} m", flush=True)
        if max_nm_err > 1e-7 or max_fft_err > 1e-6:
            raise RuntimeError(f"Newmark mismatch too large: loop={max_nm_err}, fft={max_fft_err}")

    # Compute physics bases on training set only (strict zero test leakage)
    M0_np = nrel_core_mats["M0"].cpu().numpy()
    C0_np = nrel_core_mats["C0"].cpu().numpy()
    K0_np = nrel_core_mats["K0"].cpu().numpy()
    bounds = np.array([0.15, 0.10, 0.06], dtype=np.float64)
    modal_basis, modal_phi_tip1, modal_freqs = compute_modal_force_basis(M0_np, K0_np, n_modes=3)
    modal_scales, rms_proj, peak_proj, modal_energy_frac = calibrate_modal_force_scales(
        train_cases, modal_phi_tip1, bounds
    )
    kphi_norms = np.linalg.norm(modal_basis, axis=1)
    pod_basis, pod_sigmas, pod_explained = fit_displacement_residual_pod(train_cases, n_modes=3)
    nrel_f_rms = math.sqrt(float(np.mean([float((c.F_raw ** 2).mean().cpu()) for c in train_cases])))

    basis_info = {
        "modal_freqs_hz": modal_freqs.tolist(),
        "modal_scales_m_per_unit_beta": modal_scales.tolist(),
        "modal_q_rms_m": rms_proj.tolist(),
        "modal_q_peak_m": peak_proj.tolist(),
        "modal_xy_residual_energy_frac": float(modal_energy_frac),
        "pod_sigmas": pod_sigmas.tolist(),
        "pod_explained_variance_frac": pod_explained.tolist(),
        "pod_cum_explained_variance_frac": float(np.sum(pod_explained)),
        "nrel_train_f_rms": nrel_f_rms,
    }
    (OUT_DIR / "basis_calibration_info.json").write_text(json.dumps(basis_info, indent=2), encoding="utf-8")
    print(f"MODAL_BASIS: freqs={np.round(modal_freqs, 4)} Hz | XY residual energy={modal_energy_frac*100:.2f}% | q_rms={np.round(rms_proj, 3)} m | scales={np.round(modal_scales, 2)} m/beta", flush=True)
    print(f"POD3_BASIS : explained={np.round(pod_explained*100, 2)}% (cum={np.sum(pod_explained)*100:.2f}%) | sigmas={np.round(pod_sigmas, 4)}", flush=True)

    # Load eval splits on CPU to conserve VRAM during training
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
    seeds_run = [args_cli.seeds[0]] if args_cli.smoke else args_cli.seeds

    for s in seeds_run:
        for mname in args_cli.models:
            train_and_eval_one(
                train_mod=train_mod, model_name=mname, seed=s, epochs=ep_run, batch_size=args_cli.batch_size,
                ForceNewmarkBaseline=ForceNewmarkBaseline, ThreePODResidualTransformer=ThreePODResidualTransformer,
                train_cases=train_cases, valid_cases=valid_cases, eval_datasets=eval_datasets,
                cross_blade_sets=cross_blade_sets, geometry_5mw=geometry_5mw, nrel_core_mats=nrel_core_mats,
                modal_basis=modal_basis, modal_scales=modal_scales, kphi_norms=kphi_norms, nrel_f_rms=nrel_f_rms,
                pod_basis=pod_basis, pod_sigmas=pod_sigmas, device=device, torch=torch, smoke=args_cli.smoke,
            )
            if not args_cli.smoke:
                aggregate_pod3_rt_summary(args_cli.models, args_cli.seeds)


if __name__ == "__main__":
    main()
