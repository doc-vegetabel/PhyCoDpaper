from __future__ import annotations
import sys
from pathlib import Path
for _p in (Path(__file__).resolve().parents[2], Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import argparse
import copy
import csv
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]

import sys

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.student.transformer.blade_geometry_features import (  # noqa: E402
    BladeGeometryFeatureConfig,
    build_blade_geometry_features,
)
from src.student.transformer.physical_parameter_registry import (  # noqa: E402
    build_physical_parameter_registry,
)
from src.student.transformer.spatiotemporal_physics_encoder import (  # noqa: E402
    SpatiotemporalPhysicsEncoder,
    SpatiotemporalPhysicsEncoderConfig,
    compute_causal_load_spectral_features_from_force,
    expected_load_spectral_feature_dim,
)
from src.student.transformer.frequency_losses import (  # noqa: E402
    adaptive_phase_window_loss,
    frequency_alignment_loss,
    peak_and_lag_alignment_loss,
)


@dataclass
class ResidualCase:
    path: Path
    name: str
    time: torch.Tensor
    u_teacher: torch.Tensor
    u_static: torch.Tensor
    v_static: torch.Tensor
    a_static: torch.Tensor
    F_raw: torch.Tensor
    F_spectral: Optional[torch.Tensor]
    base_full_mse: float
    base_x_mse: float
    base_y_mse: float
    base_last5_x_mse: float
    base_last5_y_mse: float


@dataclass(frozen=True)
class WindowRef:
    case_idx: int
    start: int
    end: int


@dataclass(frozen=True)
class StepRef:
    case_idx: int
    start: int
    end: int
    target: int


def _parse_case_paths(value: str) -> list[Path]:
    def clean(item: str) -> str:
        return item.strip().lstrip("\ufeff")

    text = clean(str(value))
    maybe_file = Path(text)
    if maybe_file.exists() and maybe_file.is_file():
        return [Path(clean(x)).resolve() for x in maybe_file.read_text(encoding="utf-8-sig").splitlines() if clean(x)]
    return [Path(clean(x)).resolve() for x in text.split(",") if clean(x)]


def _component_indices(n_nodes: int, component: str) -> np.ndarray:
    comp = {"x": 0, "y": 1, "z": 2, "rx": 3, "ry": 4, "rz": 5}[component]
    return np.asarray([i * 6 + comp for i in range(n_nodes)], dtype=np.int64)


def _last_k_component_indices(n_nodes: int, component: str, last_k: int = 5) -> np.ndarray:
    idx = _component_indices(n_nodes, component)
    return idx[-int(last_k):]


def _smooth_rms(series: torch.Tensor, *, dt: float, window_seconds: float) -> torch.Tensor:
    if series.ndim != 1:
        raise ValueError(f"Expected 1D series, got {tuple(series.shape)}")
    win = max(1, int(round(float(window_seconds) / max(float(dt), 1.0e-12))))
    if win <= 1:
        return torch.abs(series)
    pad_l = win // 2
    pad_r = win - 1 - pad_l
    x = series.view(1, 1, -1)
    x = torch.nn.functional.pad(x, (pad_l, pad_r), mode="replicate")
    y = torch.nn.functional.avg_pool1d(x * x, kernel_size=win, stride=1)
    return torch.sqrt(torch.clamp(y.view(-1), min=1.0e-12))


def _causal_local_response_scale(u: torch.Tensor, *, window_size: int, floor: float) -> torch.Tensor:
    """Old residual baselines used a local window amplitude as the residual scale."""
    if u.ndim != 3:
        raise ValueError(f"Expected [batch,time,dof], got {tuple(u.shape)}")
    win = max(1, int(window_size))
    amp = torch.amax(torch.abs(u), dim=-1)
    if win > 1:
        x = amp.unsqueeze(1)
        x = torch.nn.functional.pad(x, (win - 1, 0), mode="replicate")
        amp = torch.nn.functional.max_pool1d(x, kernel_size=win, stride=1).squeeze(1)
    return torch.clamp(amp.unsqueeze(-1), min=float(floor))


def _case_name(path: Path) -> str:
    name = path.stem
    suffix = "_phi_base_training_case"
    return name[: -len(suffix)] if name.endswith(suffix) else name


def _compute_load_spectral(
    F_raw: torch.Tensor,
    *,
    args: argparse.Namespace,
    device: torch.device,
) -> Optional[torch.Tensor]:
    if not args.use_load_spectral_features:
        return None
    F = F_raw.to(device=device, dtype=torch.float32).unsqueeze(0)
    spec = compute_causal_load_spectral_features_from_force(
        F=F,
        n_nodes=args.n_nodes,
        dof_per_node=args.dof_per_node,
        window_size=int(args.load_spectral_window_size),
        dt=float(args.dt),
        freq_min=float(args.load_spectral_freq_min),
        freq_max=float(args.load_spectral_freq_max),
        bands=str(args.load_spectral_bands),
        observations=str(args.load_spectral_observations),
        last_k=int(args.load_spectral_last_k),
        active_rel_threshold=float(args.load_spectral_active_rel_threshold),
        active_abs_threshold=float(args.load_spectral_active_abs_threshold),
    )
    return spec.squeeze(0)


def load_case(
    path: Path,
    *,
    device: torch.device,
    dtype: torch.dtype,
    max_steps: Optional[int],
    args: argparse.Namespace,
) -> ResidualCase:
    data = np.load(path)
    time = np.asarray(data["time"], dtype=np.float64)
    u_teacher = np.asarray(data["u_teacher"], dtype=np.float64)
    u_static = np.asarray(data["u_base"], dtype=np.float64)
    v_static = np.asarray(data["v_base"], dtype=np.float64)
    a_static = np.asarray(data["a_base"], dtype=np.float64)
    F_raw = np.asarray(data["F_raw"], dtype=np.float64)
    if max_steps is not None:
        n = int(max_steps)
        time = time[:n]
        u_teacher = u_teacher[:n]
        u_static = u_static[:n]
        v_static = v_static[:n]
        a_static = a_static[:n]
        F_raw = F_raw[:n]
    if not (u_teacher.shape == u_static.shape == v_static.shape == a_static.shape == F_raw.shape):
        raise ValueError(f"Shape mismatch in {path}")
    if u_teacher.shape[1] != int(args.n_nodes) * int(args.dof_per_node):
        raise ValueError(f"Expected {args.n_nodes * args.dof_per_node} DOF, got {u_teacher.shape[1]}")
    n_nodes = int(args.n_nodes)
    x_idx = _component_indices(n_nodes, "x")
    y_idx = _component_indices(n_nodes, "y")
    last5_x_idx = _last_k_component_indices(n_nodes, "x", 5)
    last5_y_idx = _last_k_component_indices(n_nodes, "y", 5)
    diff = u_static - u_teacher
    F_tensor = torch.as_tensor(F_raw, dtype=dtype, device=device)
    return ResidualCase(
        path=path,
        name=_case_name(path),
        time=torch.as_tensor(time, dtype=dtype, device=device),
        u_teacher=torch.as_tensor(u_teacher, dtype=dtype, device=device),
        u_static=torch.as_tensor(u_static, dtype=dtype, device=device),
        v_static=torch.as_tensor(v_static, dtype=dtype, device=device),
        a_static=torch.as_tensor(a_static, dtype=dtype, device=device),
        F_raw=F_tensor,
        F_spectral=_compute_load_spectral(F_tensor, args=args, device=device),
        base_full_mse=float(np.mean(diff**2)),
        base_x_mse=float(np.mean(diff[:, x_idx] ** 2)),
        base_y_mse=float(np.mean(diff[:, y_idx] ** 2)),
        base_last5_x_mse=float(np.mean(diff[:, last5_x_idx] ** 2)),
        base_last5_y_mse=float(np.mean(diff[:, last5_y_idx] ** 2)),
    )


def load_cases_with_progress(
    paths: list[Path],
    *,
    split_name: str,
    device: torch.device,
    dtype: torch.dtype,
    max_steps: Optional[int],
    args: argparse.Namespace,
    output_dir: Path,
) -> list[ResidualCase]:
    total = len(paths)
    total_bytes = sum(p.stat().st_size for p in paths if p.exists())
    loaded_bytes = 0
    cases: list[ResidualCase] = []
    csv_path = output_dir / f"{split_name}_case_load_progress.csv"
    json_path = output_dir / f"{split_name}_case_load_progress.json"
    fieldnames = [
        "split",
        "index",
        "total",
        "case_name",
        "path",
        "npz_mb",
        "steps",
        "seconds",
        "elapsed_seconds",
        "eta_seconds",
        "loaded_mb",
        "total_mb",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
    t0 = time.time()
    print(f"[Load {split_name}] start cases={total} total_npz={total_bytes / 1048576.0:.1f} MB", flush=True)
    for i, path in enumerate(paths, start=1):
        case_t0 = time.time()
        size = path.stat().st_size if path.exists() else 0
        case = load_case(path, device=device, dtype=dtype, max_steps=max_steps, args=args)
        cases.append(case)
        loaded_bytes += size
        seconds = time.time() - case_t0
        elapsed = time.time() - t0
        eta = elapsed / max(i, 1) * max(total - i, 0)
        row = {
            "split": split_name,
            "index": i,
            "total": total,
            "case_name": case.name,
            "path": str(path),
            "npz_mb": size / 1048576.0,
            "steps": int(case.u_static.shape[0]),
            "seconds": seconds,
            "elapsed_seconds": elapsed,
            "eta_seconds": eta,
            "loaded_mb": loaded_bytes / 1048576.0,
            "total_mb": total_bytes / 1048576.0,
        }
        with csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writerow(row)
        json_path.write_text(
            json.dumps(
                {
                    **row,
                    "done": i == total,
                    "progress": i / max(total, 1),
                    "csv": str(csv_path),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(
            f"[Load {split_name} {i:03d}/{total:03d}] {case.name} "
            f"npz={size / 1048576.0:.1f}MB steps={int(case.u_static.shape[0])} "
            f"case={seconds:.2f}s elapsed={elapsed:.1f}s eta={eta:.1f}s",
            flush=True,
        )
    print(f"[Load {split_name}] done cases={len(cases)} elapsed={time.time() - t0:.1f}s", flush=True)
    return cases


def fit_residual_scale(cases: list[ResidualCase], *, floor: float) -> torch.Tensor:
    residuals = [c.u_teacher - c.u_static for c in cases]
    cat = torch.cat(residuals, dim=0)
    scale = torch.sqrt(torch.mean(cat * cat, dim=0))
    return torch.clamp(scale, min=float(floor))


def fit_spectral_stats(cases: list[ResidualCase]) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    specs = [c.F_spectral for c in cases if c.F_spectral is not None]
    if not specs:
        return None, None
    cat = torch.cat(specs, dim=0).to(dtype=torch.float32)
    mean = torch.mean(cat, dim=0)
    std = torch.std(cat, dim=0, unbiased=False)
    return mean, torch.clamp(std, min=1.0e-6)


def build_window_refs(cases: list[ResidualCase], *, window_size: int, stride: int) -> list[WindowRef]:
    refs: list[WindowRef] = []
    win = max(1, int(window_size))
    st = max(1, int(stride))
    for case_idx, case in enumerate(cases):
        n = int(case.u_static.shape[0])
        if n <= win:
            refs.append(WindowRef(case_idx=case_idx, start=0, end=n))
            continue
        starts = list(range(0, n - win + 1, st))
        final_start = n - win
        if not starts or starts[-1] != final_start:
            starts.append(final_start)
        refs.extend(WindowRef(case_idx=case_idx, start=s, end=s + win) for s in starts)
    return refs


def build_step_refs(cases: list[ResidualCase], *, window_size: int, stride: int) -> list[StepRef]:
    refs: list[StepRef] = []
    win = max(1, int(window_size))
    st = max(1, int(stride))
    for case_idx, case in enumerate(cases):
        n = int(case.u_static.shape[0])
        if n <= win:
            continue
        starts = list(range(0, n - win, st))
        refs.extend(StepRef(case_idx=case_idx, start=s, end=s + win, target=s + win) for s in starts)
    return refs


def make_window_batch(
    cases: list[ResidualCase],
    refs: list[WindowRef],
) -> dict[str, torch.Tensor | None]:
    u_static = torch.stack([cases[r.case_idx].u_static[r.start:r.end] for r in refs], dim=0)
    v_static = torch.stack([cases[r.case_idx].v_static[r.start:r.end] for r in refs], dim=0)
    a_static = torch.stack([cases[r.case_idx].a_static[r.start:r.end] for r in refs], dim=0)
    u_teacher = torch.stack([cases[r.case_idx].u_teacher[r.start:r.end] for r in refs], dim=0)
    F_raw = torch.stack([cases[r.case_idx].F_raw[r.start:r.end] for r in refs], dim=0)
    if cases[refs[0].case_idx].F_spectral is None:
        F_spectral = None
    else:
        F_spectral = torch.stack([cases[r.case_idx].F_spectral[r.start:r.end] for r in refs], dim=0)
    return {
        "u_static": u_static,
        "v_static": v_static,
        "a_static": a_static,
        "u_teacher": u_teacher,
        "F_raw": F_raw,
        "F_spectral": F_spectral,
    }


def make_step_batch(
    cases: list[ResidualCase],
    refs: list[StepRef],
) -> dict[str, torch.Tensor | None]:
    u_static = torch.stack([cases[r.case_idx].u_static[r.start:r.end] for r in refs], dim=0)
    v_static = torch.stack([cases[r.case_idx].v_static[r.start:r.end] for r in refs], dim=0)
    a_static = torch.stack([cases[r.case_idx].a_static[r.start:r.end] for r in refs], dim=0)
    F_raw = torch.stack([cases[r.case_idx].F_raw[r.start:r.end] for r in refs], dim=0)
    u_static_target = torch.stack([cases[r.case_idx].u_static[r.target] for r in refs], dim=0)
    u_teacher_target = torch.stack([cases[r.case_idx].u_teacher[r.target] for r in refs], dim=0)
    if cases[refs[0].case_idx].F_spectral is None:
        F_spectral = None
    else:
        F_spectral = torch.stack([cases[r.case_idx].F_spectral[r.start:r.end] for r in refs], dim=0)
    return {
        "u_static": u_static,
        "v_static": v_static,
        "a_static": a_static,
        "u_static_target": u_static_target,
        "u_teacher_target": u_teacher_target,
        "F_raw": F_raw,
        "F_spectral": F_spectral,
    }


def _stitch_weight(length: int, *, device: torch.device, dtype: torch.dtype, mode: str) -> torch.Tensor:
    n = max(1, int(length))
    if n == 1 or mode == "uniform":
        return torch.ones(n, 1, device=device, dtype=dtype)
    if mode == "hann":
        w = torch.hann_window(n, periodic=False, device=device, dtype=dtype)
        w = torch.clamp(w, min=1.0e-3)
        return w.view(n, 1)
    if mode == "triangular":
        x = torch.linspace(-1.0, 1.0, n, device=device, dtype=dtype)
        w = 1.0 - torch.abs(x)
        w = torch.clamp(w, min=1.0e-3)
        return w.view(n, 1)
    raise ValueError(f"Unknown stitch window mode: {mode!r}")


def predict_case_windowed(
    *,
    model: FullOrderResidualBaseline,
    case: ResidualCase,
    geometry: torch.Tensor,
    args: argparse.Namespace,
) -> torch.Tensor:
    """Deployable windowed inference: predict residual windows and overlap-add them.

    This path uses only static response, force, geometry, and cached load features.
    Teacher data is not used for window selection or stitching.
    """
    model.eval()
    n = int(case.u_static.shape[0])
    win_arg = int(args.eval_window_size) if int(args.eval_window_size) > 0 else int(args.residual_window_size)
    stride_arg = int(args.eval_window_stride) if int(args.eval_window_stride) > 0 else int(args.residual_window_stride)
    win = min(max(1, win_arg), n)
    stride = max(1, stride_arg)
    if n <= win:
        starts = [0]
    else:
        starts = list(range(0, n - win + 1, stride))
        final_start = n - win
        if not starts or starts[-1] != final_start:
            starts.append(final_start)

    residual_sum = torch.zeros_like(case.u_static)
    weight_sum = torch.zeros(n, 1, device=case.u_static.device, dtype=case.u_static.dtype)
    batch_size = max(1, int(args.batch_size))
    with torch.no_grad():
        for offset in range(0, len(starts), batch_size):
            batch_starts = starts[offset:offset + batch_size]
            windows = [slice(start, min(n, start + win)) for start in batch_starts]
            u_static = torch.stack([case.u_static[sl] for sl in windows], dim=0)
            v_static = torch.stack([case.v_static[sl] for sl in windows], dim=0)
            a_static = torch.stack([case.a_static[sl] for sl in windows], dim=0)
            F_raw = torch.stack([case.F_raw[sl] for sl in windows], dim=0)
            F_spectral = torch.stack([case.F_spectral[sl] for sl in windows], dim=0) if case.F_spectral is not None else None
            out = model(
                u_static=u_static,
                v_static=v_static,
                a_static=a_static,
                F=F_raw,
                geometry_features=geometry,
                load_spectral_features=F_spectral,
            )
            for i, start in enumerate(batch_starts):
                end = min(n, start + win)
                sl = slice(start, end)
                residual = out["residual"][i].to(dtype=case.u_static.dtype)
                w = _stitch_weight(
                    end - start,
                    device=case.u_static.device,
                    dtype=case.u_static.dtype,
                    mode=str(args.stitch_window),
                )
                residual_sum[sl] += residual * w
                weight_sum[sl] += w
    residual = residual_sum / torch.clamp(weight_sum, min=1.0e-12)
    return case.u_static + residual


def predict_case_onestep(
    *,
    model: FullOrderResidualBaseline,
    case: ResidualCase,
    geometry: torch.Tensor,
    args: argparse.Namespace,
) -> torch.Tensor:
    """Original hybrid-baseline style inference: history window -> next-step residual."""
    model.eval()
    n = int(case.u_static.shape[0])
    win_arg = int(args.eval_window_size) if int(args.eval_window_size) > 0 else int(args.residual_window_size)
    win = min(max(1, win_arg), n)
    pred = case.u_static.clone()
    if n <= win:
        return pred
    targets = list(range(win, n))
    batch_size = max(1, int(args.eval_batch_size) if int(args.eval_batch_size) > 0 else int(args.batch_size))
    with torch.no_grad():
        for offset in range(0, len(targets), batch_size):
            batch_targets = targets[offset:offset + batch_size]
            windows = [slice(t - win, t) for t in batch_targets]
            u_static = torch.stack([case.u_static[sl] for sl in windows], dim=0)
            v_static = torch.stack([case.v_static[sl] for sl in windows], dim=0)
            a_static = torch.stack([case.a_static[sl] for sl in windows], dim=0)
            F_raw = torch.stack([case.F_raw[sl] for sl in windows], dim=0)
            u_static_target = torch.stack([case.u_static[t] for t in batch_targets], dim=0)
            F_spectral = torch.stack([case.F_spectral[sl] for sl in windows], dim=0) if case.F_spectral is not None else None
            out = model.forward_one_step(
                u_static=u_static,
                v_static=v_static,
                a_static=a_static,
                F=F_raw,
                u_static_target=u_static_target,
                geometry_features=geometry,
                load_spectral_features=F_spectral,
            )
            pred[torch.as_tensor(batch_targets, dtype=torch.long, device=pred.device)] = out["u_pred"].to(dtype=pred.dtype)
    return pred


def compute_prediction_metrics(
    *,
    pred: torch.Tensor,
    case: ResidualCase,
    args: argparse.Namespace,
    indices: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    teacher = case.u_teacher.to(dtype=pred.dtype)
    static = case.u_static.to(dtype=pred.dtype)
    if str(getattr(args, "loss_protocol", "legacy_residual")) == "matched_phycod":
        return compute_matched_phycod_loss_and_metrics(
            pred=pred,
            teacher=teacher,
            static=static,
            args=args,
            indices=indices,
        )
    diff = pred - teacher
    eps = torch.as_tensor(1.0e-12, dtype=pred.dtype, device=pred.device)
    full_mse = torch.mean(diff * diff)
    x_mse = torch.mean(diff[:, indices["x"]] ** 2)
    y_mse = torch.mean(diff[:, indices["y"]] ** 2)
    last5_x_mse = torch.mean(diff[:, indices["last5_x"]] ** 2)
    last5_y_mse = torch.mean(diff[:, indices["last5_y"]] ** 2)
    full_denom_raw = torch.clamp(torch.as_tensor(case.base_full_mse, dtype=pred.dtype, device=pred.device), min=eps)
    x_denom_raw = torch.clamp(torch.as_tensor(case.base_x_mse, dtype=pred.dtype, device=pred.device), min=eps)
    y_denom_raw = torch.clamp(torch.as_tensor(case.base_y_mse, dtype=pred.dtype, device=pred.device), min=eps)
    last5_x_denom_raw = torch.clamp(torch.as_tensor(case.base_last5_x_mse, dtype=pred.dtype, device=pred.device), min=eps)
    last5_y_denom_raw = torch.clamp(torch.as_tensor(case.base_last5_y_mse, dtype=pred.dtype, device=pred.device), min=eps)
    ratio_floor = torch.as_tensor(float(args.ratio_mse_floor), dtype=pred.dtype, device=pred.device)
    last5_ratio_floor = torch.as_tensor(float(args.last5_ratio_mse_floor), dtype=pred.dtype, device=pred.device)
    full_ratio = full_mse / torch.clamp(full_denom_raw, min=ratio_floor)
    x_ratio = x_mse / torch.clamp(x_denom_raw, min=ratio_floor)
    y_ratio = y_mse / torch.clamp(y_denom_raw, min=ratio_floor)
    last5_x_ratio = last5_x_mse / torch.clamp(last5_x_denom_raw, min=last5_ratio_floor)
    last5_y_ratio = last5_y_mse / torch.clamp(last5_y_denom_raw, min=last5_ratio_floor)

    scale = _causal_local_response_scale(
        static.unsqueeze(0),
        window_size=int(args.local_scale_window_size),
        floor=float(args.local_scale_floor),
    )[0].to(dtype=pred.dtype)
    residual_norm = (pred - static) / torch.clamp(scale, min=float(args.local_scale_floor))
    target_norm = (teacher - static) / torch.clamp(scale, min=float(args.local_scale_floor))
    norm_diff = residual_norm - target_norm
    norm_full = torch.mean(norm_diff * norm_diff)
    norm_x = torch.mean(norm_diff[:, indices["x"]] ** 2)
    norm_y = torch.mean(norm_diff[:, indices["y"]] ** 2)
    norm_last5_x = torch.mean(norm_diff[:, indices["last5_x"]] ** 2)
    norm_last5_y = torch.mean(norm_diff[:, indices["last5_y"]] ** 2)

    res_amp = torch.mean(residual_norm * residual_norm)
    res_smooth = torch.mean((residual_norm[1:] - residual_norm[:-1]) ** 2) if residual_norm.shape[0] > 1 else res_amp * 0.0
    local_response = _causal_local_response_scale(
        static.unsqueeze(0),
        window_size=int(args.local_scale_window_size),
        floor=float(args.local_scale_floor),
    )[0].squeeze(-1)
    small_mask = (local_response < float(args.small_response_silence_threshold)).to(dtype=pred.dtype)
    silence = (
        torch.sum(torch.mean(residual_norm * residual_norm, dim=-1) * small_mask) / torch.clamp(torch.sum(small_mask), min=1.0)
        if torch.sum(small_mask) > 0
        else res_amp * 0.0
    )

    pred_last5_x = torch.mean(pred[:, indices["last5_x"]], dim=-1)
    teacher_last5_x = torch.mean(teacher[:, indices["last5_x"]], dim=-1)
    pred_center = pred_last5_x - torch.mean(pred_last5_x)
    teacher_center = teacher_last5_x - torch.mean(teacher_last5_x)
    pred_env = _smooth_rms(pred_center, dt=float(args.dt), window_seconds=float(args.envelope_window_seconds))
    teacher_env = _smooth_rms(teacher_center, dt=float(args.dt), window_seconds=float(args.envelope_window_seconds))
    env_scale = torch.clamp(torch.mean(torch.abs(teacher_center)), min=float(args.envelope_scale_floor))
    env_error = torch.mean(torch.abs(pred_env - teacher_env)) / env_scale
    env_loss = torch.mean(((pred_env - teacher_env) / env_scale) ** 2)

    loss = (
        float(args.w_full) * norm_full
        + float(args.w_x) * norm_x
        + float(args.w_y) * norm_y
        + float(args.w_last5_x) * norm_last5_x
        + float(args.w_last5_y) * norm_last5_y
        + float(args.w_envelope_x) * env_loss
        + float(args.w_residual_amp) * res_amp
        + float(args.w_residual_smooth) * res_smooth
        + float(args.w_small_response_silence) * silence
    )
    return {
        "loss": loss.detach(),
        "norm_full": norm_full.detach(),
        "norm_x": norm_x.detach(),
        "norm_y": norm_y.detach(),
        "norm_last5_x": norm_last5_x.detach(),
        "norm_last5_y": norm_last5_y.detach(),
        "full_ratio": full_ratio.detach(),
        "x_ratio": x_ratio.detach(),
        "y_ratio": y_ratio.detach(),
        "last5_x_ratio": last5_x_ratio.detach(),
        "last5_y_ratio": last5_y_ratio.detach(),
        "full_ratio_raw": (full_mse / full_denom_raw).detach(),
        "x_ratio_raw": (x_mse / x_denom_raw).detach(),
        "y_ratio_raw": (y_mse / y_denom_raw).detach(),
        "last5_x_ratio_raw": (last5_x_mse / last5_x_denom_raw).detach(),
        "last5_y_ratio_raw": (last5_y_mse / last5_y_denom_raw).detach(),
        "full_rmse": torch.sqrt(torch.clamp(full_mse, min=0.0)).detach(),
        "x_rmse": torch.sqrt(torch.clamp(x_mse, min=0.0)).detach(),
        "y_rmse": torch.sqrt(torch.clamp(y_mse, min=0.0)).detach(),
        "last5_x_rmse": torch.sqrt(torch.clamp(last5_x_mse, min=0.0)).detach(),
        "last5_y_rmse": torch.sqrt(torch.clamp(last5_y_mse, min=0.0)).detach(),
        "envelope_x_error": env_error.detach(),
        "envelope_x_loss": env_loss.detach(),
        "residual_amp": res_amp.detach(),
        "residual_smooth": res_smooth.detach(),
        "small_response_silence": silence.detach(),
    }


class FullOrderResidualBaseline(nn.Module):
    def __init__(
        self,
        *,
        temporal_model: str,
        geometry_dim: int,
        residual_scale: torch.Tensor,
        args: argparse.Namespace,
    ) -> None:
        super().__init__()
        self.temporal_model = temporal_model
        self.n_dofs = int(args.n_nodes) * int(args.dof_per_node)
        use_transformer = temporal_model == "transformer"
        self.encoder = SpatiotemporalPhysicsEncoder(
            geometry_dim=geometry_dim,
            registry=None,
            enabled_params="alpha_x",
            config=SpatiotemporalPhysicsEncoderConfig(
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
                    expected_load_spectral_feature_dim(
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
                use_temporal_transformer=use_transformer,
                use_phase_gated_decomposition=False,
                build_parameter_head=False,
            ),
        )
        if temporal_model == "lstm":
            self.temporal = nn.LSTM(
                int(args.d_model),
                int(args.d_model),
                num_layers=int(args.lstm_layers),
                batch_first=True,
                dropout=float(args.dropout) if int(args.lstm_layers) > 1 else 0.0,
            )
        else:
            self.temporal = nn.Identity()
        self.head = nn.Sequential(
            nn.LayerNorm(int(args.d_model)),
            nn.Linear(int(args.d_model), int(args.temporal_ff_dim)),
            nn.GELU(),
            nn.Dropout(float(args.dropout)),
            nn.Linear(int(args.temporal_ff_dim), self.n_dofs),
        )
        self.register_buffer("residual_scale", residual_scale.view(1, 1, -1).to(dtype=torch.float32))
        self.residual_scale_mode = str(args.residual_scale_mode)
        self.local_scale_window_size = int(args.local_scale_window_size)
        self.local_scale_floor = float(args.local_scale_floor)
        self.residual_clip = float(args.residual_clip)
        if bool(args.zero_init_head):
            final = self.head[-1]
            if isinstance(final, nn.Linear):
                nn.init.zeros_(final.weight)
                nn.init.zeros_(final.bias)

    def set_load_spectral_stats(self, mean: Optional[torch.Tensor], std: Optional[torch.Tensor]) -> None:
        if mean is None or std is None:
            return
        self.encoder.load_spectral_mean.copy_(mean.to(device=self.encoder.load_spectral_mean.device))
        self.encoder.load_spectral_std.copy_(std.to(device=self.encoder.load_spectral_std.device))

    def forward(
        self,
        *,
        u_static: torch.Tensor,
        v_static: torch.Tensor,
        a_static: torch.Tensor,
        F: torch.Tensor,
        geometry_features: torch.Tensor,
        load_spectral_features: Optional[torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        enc = self.encoder.encode_temporal(
            u=u_static,
            v=v_static,
            a=a_static,
            F=F,
            geometry_features=geometry_features,
            load_spectral_features=load_spectral_features,
        )
        hidden = enc["temporal_hidden"]
        if self.temporal_model == "lstm":
            hidden, _ = self.temporal(hidden)
        residual_norm = self.head(hidden)
        if self.residual_clip > 0:
            residual_norm = self.residual_clip * torch.tanh(residual_norm / self.residual_clip)
        local_scale = _causal_local_response_scale(
            u_static,
            window_size=self.local_scale_window_size,
            floor=self.local_scale_floor,
        ).to(device=u_static.device, dtype=u_static.dtype)
        if self.residual_scale_mode == "global_per_dof":
            scale = self.residual_scale.to(device=u_static.device, dtype=u_static.dtype)
        elif self.residual_scale_mode == "local_window":
            scale = local_scale
        else:
            raise ValueError(f"Unknown residual_scale_mode={self.residual_scale_mode!r}")
        residual = residual_norm.to(dtype=u_static.dtype) * scale
        return {
            "u_pred": u_static + residual,
            "residual_norm": residual_norm,
            "residual": residual,
            "residual_scale_used": scale,
            "local_response_scale": local_scale,
        }

    def forward_one_step(
        self,
        *,
        u_static: torch.Tensor,
        v_static: torch.Tensor,
        a_static: torch.Tensor,
        F: torch.Tensor,
        u_static_target: torch.Tensor,
        geometry_features: torch.Tensor,
        load_spectral_features: Optional[torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        enc = self.encoder.encode_temporal(
            u=u_static,
            v=v_static,
            a=a_static,
            F=F,
            geometry_features=geometry_features,
            load_spectral_features=load_spectral_features,
        )
        hidden = enc["temporal_hidden"]
        if self.temporal_model == "lstm":
            hidden, _ = self.temporal(hidden)
        last_hidden = hidden[:, -1, :]
        residual_norm = self.head(last_hidden)
        if self.residual_clip > 0:
            residual_norm = self.residual_clip * torch.tanh(residual_norm / self.residual_clip)
        if self.residual_scale_mode == "global_per_dof":
            scale = self.residual_scale[:, :, :].squeeze(0).to(device=u_static.device, dtype=u_static.dtype)
        elif self.residual_scale_mode == "local_window":
            scale = torch.amax(torch.abs(u_static), dim=(1, 2), keepdim=False).view(-1, 1)
            scale = torch.clamp(scale, min=float(self.local_scale_floor)).to(device=u_static.device, dtype=u_static.dtype)
        else:
            raise ValueError(f"Unknown residual_scale_mode={self.residual_scale_mode!r}")
        residual = residual_norm.to(dtype=u_static.dtype) * scale
        return {
            "u_pred": u_static_target + residual,
            "residual_norm": residual_norm,
            "residual": residual,
            "residual_scale_used": scale,
            "local_response_scale": scale,
        }


def _batch_envelope_metrics(
    *,
    pred: torch.Tensor,
    teacher: torch.Tensor,
    dof_indices: torch.Tensor,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, torch.Tensor]:
    pred_sig = torch.mean(pred[..., dof_indices], dim=-1)
    teacher_sig = torch.mean(teacher[..., dof_indices], dim=-1)
    errors: list[torch.Tensor] = []
    losses: list[torch.Tensor] = []
    for b in range(pred_sig.shape[0]):
        pred_center = pred_sig[b] - torch.mean(pred_sig[b])
        teacher_center = teacher_sig[b] - torch.mean(teacher_sig[b])
        pred_env = _smooth_rms(
            pred_center,
            dt=float(args.dt),
            window_seconds=float(getattr(args, "envelope_window_seconds", 0.64)),
        )
        teacher_env = _smooth_rms(
            teacher_center,
            dt=float(args.dt),
            window_seconds=float(getattr(args, "envelope_window_seconds", 0.64)),
        )
        scale = torch.clamp(
            torch.mean(torch.abs(teacher_center)),
            min=float(getattr(args, "envelope_scale_floor", 1.0)),
        )
        errors.append(torch.mean(torch.abs(pred_env - teacher_env)) / scale)
        losses.append(torch.mean(((pred_env - teacher_env) / scale) ** 2))
    return torch.stack(errors).mean(), torch.stack(losses).mean()


def _zero_like_metric(reference: torch.Tensor) -> torch.Tensor:
    return torch.zeros((), dtype=reference.dtype, device=reference.device)


def compute_matched_phycod_loss_and_metrics(
    *,
    pred: torch.Tensor,
    teacher: torch.Tensor,
    static: torch.Tensor,
    args: argparse.Namespace,
    indices: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """PhyCoD-matched response-domain objective for no-core residual baselines."""
    if pred.ndim == 2:
        pred = pred.unsqueeze(0)
    if teacher.ndim == 2:
        teacher = teacher.unsqueeze(0)
    if static.ndim == 2:
        static = static.unsqueeze(0)
    if pred.shape != teacher.shape or pred.shape != static.shape:
        raise ValueError(
            f"pred/teacher/static shape mismatch: {tuple(pred.shape)}, "
            f"{tuple(teacher.shape)}, {tuple(static.shape)}"
        )

    teacher = teacher.to(device=pred.device, dtype=pred.dtype)
    static = static.to(device=pred.device, dtype=pred.dtype)
    idx_x = indices["x"].to(device=pred.device, dtype=torch.long)
    idx_y = indices["y"].to(device=pred.device, dtype=torch.long)
    idx_last5_x = indices["last5_x"].to(device=pred.device, dtype=torch.long)
    idx_last5_y = indices["last5_y"].to(device=pred.device, dtype=torch.long)
    if "tip_y" in indices:
        tip_y_idx = indices["tip_y"].to(device=pred.device, dtype=torch.long)
    else:
        tip_y_idx = idx_y[-1]

    eps = torch.as_tensor(1.0e-12, dtype=pred.dtype, device=pred.device)
    ratio_floor = torch.as_tensor(float(getattr(args, "ratio_mse_floor", 1.0e-12)), dtype=pred.dtype, device=pred.device)
    last5_ratio_floor = torch.as_tensor(
        float(getattr(args, "last5_ratio_mse_floor", 1.0e-12)),
        dtype=pred.dtype,
        device=pred.device,
    )

    diff = pred - teacher
    base_diff = static - teacher
    full_mse = torch.mean(diff * diff)
    x_mse = torch.mean(diff[..., idx_x] ** 2)
    y_mse = torch.mean(diff[..., idx_y] ** 2)
    last5_x_mse = torch.mean(diff[..., idx_last5_x] ** 2)
    last5_y_mse = torch.mean(diff[..., idx_last5_y] ** 2)
    tip_y_mse = torch.mean(diff[..., tip_y_idx] ** 2)

    base_full_mse = torch.mean(base_diff * base_diff)
    base_x_mse = torch.mean(base_diff[..., idx_x] ** 2)
    base_y_mse = torch.mean(base_diff[..., idx_y] ** 2)
    base_last5_x_mse = torch.mean(base_diff[..., idx_last5_x] ** 2)
    base_last5_y_mse = torch.mean(base_diff[..., idx_last5_y] ** 2)
    base_tip_y_mse = torch.mean(base_diff[..., tip_y_idx] ** 2)

    full_ratio = full_mse / torch.clamp(base_full_mse, min=ratio_floor)
    x_ratio = x_mse / torch.clamp(base_x_mse, min=ratio_floor)
    y_ratio = y_mse / torch.clamp(base_y_mse, min=ratio_floor)
    last5_x_ratio = last5_x_mse / torch.clamp(base_last5_x_mse, min=last5_ratio_floor)
    last5_y_ratio = last5_y_mse / torch.clamp(base_last5_y_mse, min=last5_ratio_floor)
    tip_y_ratio = tip_y_mse / torch.clamp(base_tip_y_mse, min=ratio_floor)

    x_guard = torch.relu(x_ratio - (1.0 + float(getattr(args, "x_guard_tol", 0.0)))) ** 2
    response_loss = (
        float(getattr(args, "w_x", 0.0)) * x_ratio
        + float(getattr(args, "w_y", 0.0)) * y_ratio
        + float(getattr(args, "w_last5_x", 0.0)) * last5_x_ratio
        + float(getattr(args, "w_last5_y", 0.0)) * last5_y_ratio
        + float(getattr(args, "w_tip_y", 0.0)) * tip_y_ratio
        + float(getattr(args, "w_x_guard", 0.0)) * x_guard
    )

    zero = _zero_like_metric(pred)
    need_freq = any(
        float(getattr(args, name, 0.0)) != 0.0
        for name in ("w_spec_x", "w_spec_y", "w_peak_x", "w_peak_y")
    )
    if need_freq and pred.shape[1] >= 4:
        freq_x = frequency_alignment_loss(
            pred=pred,
            target=teacher,
            dt=float(args.dt),
            dof_indices=idx_x,
            freq_min=float(getattr(args, "freq_min", 0.05)),
            freq_max=float(getattr(args, "freq_max", 5.0)),
            peak_temperature=float(getattr(args, "freq_peak_temperature", 0.02)),
        )
        freq_y = frequency_alignment_loss(
            pred=pred,
            target=teacher,
            dt=float(args.dt),
            dof_indices=idx_y,
            freq_min=float(getattr(args, "freq_min", 0.05)),
            freq_max=float(getattr(args, "freq_max", 5.0)),
            peak_temperature=float(getattr(args, "freq_peak_temperature", 0.02)),
        )
    else:
        freq_x = {"spec_loss": zero, "peak_loss": zero, "pred_peak_hz": zero.detach(), "target_peak_hz": zero.detach()}
        freq_y = {"spec_loss": zero, "peak_loss": zero, "pred_peak_hz": zero.detach(), "target_peak_hz": zero.detach()}
    spectrum_loss = (
        float(getattr(args, "w_spec_x", 0.0)) * freq_x["spec_loss"]
        + float(getattr(args, "w_spec_y", 0.0)) * freq_y["spec_loss"]
        + float(getattr(args, "w_peak_x", 0.0)) * freq_x["peak_loss"]
        + float(getattr(args, "w_peak_y", 0.0)) * freq_y["peak_loss"]
    )

    need_align = any(
        float(getattr(args, name, 0.0)) != 0.0
        for name in ("w_peak_time_x", "w_peak_time_y", "w_lag_x", "w_lag_y")
    )
    if need_align and pred.shape[1] >= 8:
        align_x = peak_and_lag_alignment_loss(
            pred=pred,
            target=teacher,
            dt=float(args.dt),
            dof_indices=idx_x,
            observations=str(getattr(args, "alignment_observations", "tip,last5")),
            last_k=int(getattr(args, "alignment_last_k", 5)),
            peak_start_time=float(getattr(args, "peak_time_start", 0.0)),
            peak_end_time=getattr(args, "peak_time_end", None),
            peak_window_seconds=float(getattr(args, "peak_time_window_seconds", 0.35)),
            peak_temperature=float(getattr(args, "peak_time_temperature", 0.08)),
            peak_min_distance_seconds=float(getattr(args, "peak_time_min_distance_seconds", 0.30)),
            peak_prominence_std=float(getattr(args, "peak_time_prominence_std", 0.15)),
            peak_max_events=int(getattr(args, "peak_time_max_events", 16)),
            lag_start_time=float(getattr(args, "lag_start", 0.0)),
            lag_end_time=getattr(args, "lag_end", None),
            lag_window_seconds=float(getattr(args, "lag_window_seconds", 2.56)),
            lag_stride_seconds=float(getattr(args, "lag_stride_seconds", 1.28)),
            max_lag_seconds=float(getattr(args, "max_lag_seconds", 0.80)),
            lag_temperature=float(getattr(args, "lag_temperature", 0.05)),
        )
        align_y = peak_and_lag_alignment_loss(
            pred=pred,
            target=teacher,
            dt=float(args.dt),
            dof_indices=idx_y,
            observations=str(getattr(args, "alignment_observations", "tip,last5")),
            last_k=int(getattr(args, "alignment_last_k", 5)),
            peak_start_time=float(getattr(args, "peak_time_start", 0.0)),
            peak_end_time=getattr(args, "peak_time_end", None),
            peak_window_seconds=float(getattr(args, "peak_time_window_seconds", 0.35)),
            peak_temperature=float(getattr(args, "peak_time_temperature", 0.08)),
            peak_min_distance_seconds=float(getattr(args, "peak_time_min_distance_seconds", 0.30)),
            peak_prominence_std=float(getattr(args, "peak_time_prominence_std", 0.15)),
            peak_max_events=int(getattr(args, "peak_time_max_events", 16)),
            lag_start_time=float(getattr(args, "lag_start", 0.0)),
            lag_end_time=getattr(args, "lag_end", None),
            lag_window_seconds=float(getattr(args, "lag_window_seconds", 2.56)),
            lag_stride_seconds=float(getattr(args, "lag_stride_seconds", 1.28)),
            max_lag_seconds=float(getattr(args, "max_lag_seconds", 0.80)),
            lag_temperature=float(getattr(args, "lag_temperature", 0.05)),
        )
    else:
        align_x = {"peak_time_loss": zero, "lag_loss": zero}
        align_y = {"peak_time_loss": zero, "lag_loss": zero}
    peak_time_loss = (
        float(getattr(args, "w_peak_time_x", 0.0)) * align_x["peak_time_loss"]
        + float(getattr(args, "w_peak_time_y", 0.0)) * align_y["peak_time_loss"]
    )
    lag_loss = (
        float(getattr(args, "w_lag_x", 0.0)) * align_x["lag_loss"]
        + float(getattr(args, "w_lag_y", 0.0)) * align_y["lag_loss"]
    )

    envelope_x_error, envelope_x_loss = _batch_envelope_metrics(
        pred=pred,
        teacher=teacher,
        dof_indices=idx_last5_x,
        args=args,
    )
    envelope_y_error, envelope_y_loss = _batch_envelope_metrics(
        pred=pred,
        teacher=teacher,
        dof_indices=idx_last5_y,
        args=args,
    )
    envelope_loss = (
        float(getattr(args, "w_envelope_x", 0.0)) * envelope_x_loss
        + float(getattr(args, "w_envelope_y", 0.0)) * envelope_y_loss
    )

    adaptive_phase_loss = zero
    if bool(getattr(args, "use_adaptive_phase_window_loss", False)) and pred.shape[1] >= 8:
        adaptive_x = adaptive_phase_window_loss(
            pred,
            teacher,
            dt=float(args.dt),
            dof_indices=idx_x,
            static_reference=static,
            observations=str(getattr(args, "phase_window_observations", "tip,last5")),
            last_k=int(getattr(args, "phase_window_last_k", 5)),
            gate=None,
            start_time=float(getattr(args, "phase_window_start", 0.0)),
            end_time=getattr(args, "phase_window_end", None),
            window_seconds=float(getattr(args, "phase_window_size_seconds", 1.92)),
            stride_seconds=float(getattr(args, "phase_window_stride_seconds", 0.64)),
            top_k=int(getattr(args, "phase_window_top_k", 6)),
            score_temperature=float(getattr(args, "phase_window_score_temperature", 0.25)),
            gate_target_score_ref=float(getattr(args, "phase_window_gate_score_ref", 0.12)),
            max_lag_seconds=float(getattr(args, "phase_window_max_lag_seconds", 0.50)),
            lag_temperature=float(getattr(args, "phase_window_lag_temperature", 0.04)),
            freq_min=float(getattr(args, "phase_window_freq_min", 0.05)),
            freq_max=getattr(args, "phase_window_freq_max", 5.0),
            compute_complex_terms=False,
        )
        adaptive_y = adaptive_phase_window_loss(
            pred,
            teacher,
            dt=float(args.dt),
            dof_indices=idx_y,
            static_reference=static,
            observations=str(getattr(args, "phase_window_observations", "tip,last5")),
            last_k=int(getattr(args, "phase_window_last_k", 5)),
            gate=None,
            start_time=float(getattr(args, "phase_window_start", 0.0)),
            end_time=getattr(args, "phase_window_end", None),
            window_seconds=float(getattr(args, "phase_window_size_seconds", 1.92)),
            stride_seconds=float(getattr(args, "phase_window_stride_seconds", 0.64)),
            top_k=int(getattr(args, "phase_window_top_k", 6)),
            score_temperature=float(getattr(args, "phase_window_score_temperature", 0.25)),
            gate_target_score_ref=float(getattr(args, "phase_window_gate_score_ref", 0.12)),
            max_lag_seconds=float(getattr(args, "phase_window_max_lag_seconds", 0.50)),
            lag_temperature=float(getattr(args, "phase_window_lag_temperature", 0.04)),
            freq_min=float(getattr(args, "phase_window_freq_min", 0.05)),
            freq_max=getattr(args, "phase_window_freq_max", 5.0),
            compute_complex_terms=False,
        )
        adaptive_phase_loss = (
            float(getattr(args, "w_adaptive_phase_x", 0.0)) * adaptive_x["loss"]
            + float(getattr(args, "w_adaptive_phase_y", 0.0)) * adaptive_y["loss"]
        )

    freq_loss = spectrum_loss + peak_time_loss + lag_loss + adaptive_phase_loss
    total_loss = response_loss + freq_loss + envelope_loss
    return {
        "loss": total_loss,
        "total_loss": total_loss.detach(),
        "response_loss": response_loss.detach(),
        "data_loss": response_loss.detach(),
        "freq_loss": freq_loss.detach(),
        "spectrum_loss": spectrum_loss.detach(),
        "peak_time_loss": peak_time_loss.detach(),
        "lag_loss": lag_loss.detach(),
        "adaptive_phase_loss": adaptive_phase_loss.detach(),
        "full_ratio": full_ratio.detach(),
        "x_ratio": x_ratio.detach(),
        "y_ratio": y_ratio.detach(),
        "last5_x_ratio": last5_x_ratio.detach(),
        "last5_y_ratio": last5_y_ratio.detach(),
        "tip_y_ratio": tip_y_ratio.detach(),
        "full_ratio_raw": (full_mse / torch.clamp(base_full_mse, min=eps)).detach(),
        "x_ratio_raw": (x_mse / torch.clamp(base_x_mse, min=eps)).detach(),
        "y_ratio_raw": (y_mse / torch.clamp(base_y_mse, min=eps)).detach(),
        "last5_x_ratio_raw": (last5_x_mse / torch.clamp(base_last5_x_mse, min=eps)).detach(),
        "last5_y_ratio_raw": (last5_y_mse / torch.clamp(base_last5_y_mse, min=eps)).detach(),
        "full_rmse": torch.sqrt(torch.clamp(full_mse, min=0.0)).detach(),
        "x_rmse": torch.sqrt(torch.clamp(x_mse, min=0.0)).detach(),
        "y_rmse": torch.sqrt(torch.clamp(y_mse, min=0.0)).detach(),
        "last5_x_rmse": torch.sqrt(torch.clamp(last5_x_mse, min=0.0)).detach(),
        "last5_y_rmse": torch.sqrt(torch.clamp(last5_y_mse, min=0.0)).detach(),
        "envelope_x_error": envelope_x_error.detach(),
        "envelope_x_loss": envelope_x_loss.detach(),
        "envelope_y_error": envelope_y_error.detach(),
        "envelope_y_loss": envelope_y_loss.detach(),
        "x_guard": x_guard.detach(),
        "norm_full": full_ratio.detach(),
        "norm_x": x_ratio.detach(),
        "norm_y": y_ratio.detach(),
        "norm_last5_x": last5_x_ratio.detach(),
        "norm_last5_y": last5_y_ratio.detach(),
        "residual_amp": zero.detach(),
        "residual_smooth": zero.detach(),
        "small_response_silence": zero.detach(),
    }
def compute_loss_and_metrics(
    *,
    out: dict[str, torch.Tensor],
    case: ResidualCase,
    args: argparse.Namespace,
    indices: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    pred = out["u_pred"][0] if out["u_pred"].ndim == 3 else out["u_pred"]
    residual_norm = out["residual_norm"][0] if out["residual_norm"].ndim == 3 else out["residual_norm"]
    residual_scale_used = out["residual_scale_used"][0] if out["residual_scale_used"].ndim == 3 else out["residual_scale_used"]
    teacher = case.u_teacher.to(dtype=pred.dtype)
    static = case.u_static.to(dtype=pred.dtype)
    if str(getattr(args, "loss_protocol", "legacy_residual")) == "matched_phycod":
        return compute_matched_phycod_loss_and_metrics(
            pred=pred,
            teacher=teacher,
            static=static,
            args=args,
            indices=indices,
        )
    diff = pred - teacher
    eps = torch.as_tensor(1.0e-12, dtype=pred.dtype, device=pred.device)
    full_mse = torch.mean(diff * diff)
    x_mse = torch.mean(diff[:, indices["x"]] ** 2)
    y_mse = torch.mean(diff[:, indices["y"]] ** 2)
    last5_x_mse = torch.mean(diff[:, indices["last5_x"]] ** 2)
    last5_y_mse = torch.mean(diff[:, indices["last5_y"]] ** 2)
    full_denom_raw = torch.clamp(torch.as_tensor(case.base_full_mse, dtype=pred.dtype, device=pred.device), min=eps)
    x_denom_raw = torch.clamp(torch.as_tensor(case.base_x_mse, dtype=pred.dtype, device=pred.device), min=eps)
    y_denom_raw = torch.clamp(torch.as_tensor(case.base_y_mse, dtype=pred.dtype, device=pred.device), min=eps)
    last5_x_denom_raw = torch.clamp(torch.as_tensor(case.base_last5_x_mse, dtype=pred.dtype, device=pred.device), min=eps)
    last5_y_denom_raw = torch.clamp(torch.as_tensor(case.base_last5_y_mse, dtype=pred.dtype, device=pred.device), min=eps)
    ratio_floor = torch.as_tensor(float(args.ratio_mse_floor), dtype=pred.dtype, device=pred.device)
    last5_ratio_floor = torch.as_tensor(float(args.last5_ratio_mse_floor), dtype=pred.dtype, device=pred.device)
    full_ratio = full_mse / torch.clamp(full_denom_raw, min=ratio_floor)
    x_ratio = x_mse / torch.clamp(x_denom_raw, min=ratio_floor)
    y_ratio = y_mse / torch.clamp(y_denom_raw, min=ratio_floor)
    last5_x_ratio = last5_x_mse / torch.clamp(last5_x_denom_raw, min=last5_ratio_floor)
    last5_y_ratio = last5_y_mse / torch.clamp(last5_y_denom_raw, min=last5_ratio_floor)
    full_ratio_raw = full_mse / full_denom_raw
    x_ratio_raw = x_mse / x_denom_raw
    y_ratio_raw = y_mse / y_denom_raw
    last5_x_ratio_raw = last5_x_mse / last5_x_denom_raw
    last5_y_ratio_raw = last5_y_mse / last5_y_denom_raw

    target_norm = (teacher - static) / torch.clamp(residual_scale_used, min=float(args.local_scale_floor))
    norm_diff = residual_norm - target_norm
    norm_full = torch.mean(norm_diff * norm_diff)
    norm_x = torch.mean(norm_diff[:, indices["x"]] ** 2)
    norm_y = torch.mean(norm_diff[:, indices["y"]] ** 2)
    norm_last5_x = torch.mean(norm_diff[:, indices["last5_x"]] ** 2)
    norm_last5_y = torch.mean(norm_diff[:, indices["last5_y"]] ** 2)

    res_amp = torch.mean(residual_norm * residual_norm)
    res_smooth = torch.mean((residual_norm[1:] - residual_norm[:-1]) ** 2) if residual_norm.shape[0] > 1 else res_amp * 0.0
    local_response = out["local_response_scale"][0] if out["local_response_scale"].ndim == 3 else out["local_response_scale"]
    small_mask = (local_response.squeeze(-1) < float(args.small_response_silence_threshold)).to(dtype=pred.dtype)
    if torch.sum(small_mask) > 0:
        silence = torch.sum(torch.mean(residual_norm * residual_norm, dim=-1) * small_mask) / torch.clamp(torch.sum(small_mask), min=1.0)
    else:
        silence = res_amp * 0.0

    pred_last5_x = torch.mean(pred[:, indices["last5_x"]], dim=-1)
    teacher_last5_x = torch.mean(teacher[:, indices["last5_x"]], dim=-1)
    pred_center = pred_last5_x - torch.mean(pred_last5_x)
    teacher_center = teacher_last5_x - torch.mean(teacher_last5_x)
    pred_env = _smooth_rms(pred_center, dt=float(args.dt), window_seconds=float(args.envelope_window_seconds))
    teacher_env = _smooth_rms(teacher_center, dt=float(args.dt), window_seconds=float(args.envelope_window_seconds))
    env_scale = torch.clamp(torch.mean(torch.abs(teacher_center)), min=float(args.envelope_scale_floor))
    env_error = torch.mean(torch.abs(pred_env - teacher_env)) / env_scale
    env_loss = torch.mean(((pred_env - teacher_env) / env_scale) ** 2)

    loss = (
        float(args.w_full) * norm_full
        + float(args.w_x) * norm_x
        + float(args.w_y) * norm_y
        + float(args.w_last5_x) * norm_last5_x
        + float(args.w_last5_y) * norm_last5_y
        + float(args.w_envelope_x) * env_loss
        + float(args.w_residual_amp) * res_amp
        + float(args.w_residual_smooth) * res_smooth
        + float(args.w_small_response_silence) * silence
    )
    return {
        "loss": loss,
        "norm_full": norm_full.detach(),
        "norm_x": norm_x.detach(),
        "norm_y": norm_y.detach(),
        "norm_last5_x": norm_last5_x.detach(),
        "norm_last5_y": norm_last5_y.detach(),
        "full_ratio": full_ratio.detach(),
        "x_ratio": x_ratio.detach(),
        "y_ratio": y_ratio.detach(),
        "last5_x_ratio": last5_x_ratio.detach(),
        "last5_y_ratio": last5_y_ratio.detach(),
        "full_ratio_raw": full_ratio_raw.detach(),
        "x_ratio_raw": x_ratio_raw.detach(),
        "y_ratio_raw": y_ratio_raw.detach(),
        "last5_x_ratio_raw": last5_x_ratio_raw.detach(),
        "last5_y_ratio_raw": last5_y_ratio_raw.detach(),
        "full_rmse": torch.sqrt(torch.clamp(full_mse, min=0.0)).detach(),
        "x_rmse": torch.sqrt(torch.clamp(x_mse, min=0.0)).detach(),
        "y_rmse": torch.sqrt(torch.clamp(y_mse, min=0.0)).detach(),
        "last5_x_rmse": torch.sqrt(torch.clamp(last5_x_mse, min=0.0)).detach(),
        "last5_y_rmse": torch.sqrt(torch.clamp(last5_y_mse, min=0.0)).detach(),
        "envelope_x_error": env_error.detach(),
        "envelope_x_loss": env_loss.detach(),
        "residual_amp": res_amp.detach(),
        "residual_smooth": res_smooth.detach(),
        "small_response_silence": silence.detach(),
    }


def compute_window_loss_and_metrics(
    *,
    out: dict[str, torch.Tensor],
    u_teacher: torch.Tensor,
    u_static: torch.Tensor,
    args: argparse.Namespace,
    indices: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    pred = out["u_pred"]
    residual_norm = out["residual_norm"]
    residual_scale_used = out["residual_scale_used"]
    teacher = u_teacher.to(dtype=pred.dtype)
    static = u_static.to(dtype=pred.dtype)
    if str(getattr(args, "loss_protocol", "legacy_residual")) == "matched_phycod":
        return compute_matched_phycod_loss_and_metrics(
            pred=pred,
            teacher=teacher,
            static=static,
            args=args,
            indices=indices,
        )
    diff = pred - teacher
    eps = torch.as_tensor(1.0e-12, dtype=pred.dtype, device=pred.device)

    full_mse = torch.mean(diff * diff)
    x_mse = torch.mean(diff[:, :, indices["x"]] ** 2)
    y_mse = torch.mean(diff[:, :, indices["y"]] ** 2)
    last5_x_mse = torch.mean(diff[:, :, indices["last5_x"]] ** 2)
    last5_y_mse = torch.mean(diff[:, :, indices["last5_y"]] ** 2)
    base_diff = static - teacher
    base_full_mse = torch.mean(base_diff * base_diff)
    base_x_mse = torch.mean(base_diff[:, :, indices["x"]] ** 2)
    base_y_mse = torch.mean(base_diff[:, :, indices["y"]] ** 2)
    base_last5_x_mse = torch.mean(base_diff[:, :, indices["last5_x"]] ** 2)
    base_last5_y_mse = torch.mean(base_diff[:, :, indices["last5_y"]] ** 2)

    ratio_floor = torch.as_tensor(float(args.ratio_mse_floor), dtype=pred.dtype, device=pred.device)
    last5_ratio_floor = torch.as_tensor(float(args.last5_ratio_mse_floor), dtype=pred.dtype, device=pred.device)
    full_ratio = full_mse / torch.clamp(base_full_mse, min=ratio_floor)
    x_ratio = x_mse / torch.clamp(base_x_mse, min=ratio_floor)
    y_ratio = y_mse / torch.clamp(base_y_mse, min=ratio_floor)
    last5_x_ratio = last5_x_mse / torch.clamp(base_last5_x_mse, min=last5_ratio_floor)
    last5_y_ratio = last5_y_mse / torch.clamp(base_last5_y_mse, min=last5_ratio_floor)
    full_ratio_raw = full_mse / torch.clamp(base_full_mse, min=eps)
    x_ratio_raw = x_mse / torch.clamp(base_x_mse, min=eps)
    y_ratio_raw = y_mse / torch.clamp(base_y_mse, min=eps)
    last5_x_ratio_raw = last5_x_mse / torch.clamp(base_last5_x_mse, min=eps)
    last5_y_ratio_raw = last5_y_mse / torch.clamp(base_last5_y_mse, min=eps)

    target_norm = (teacher - static) / torch.clamp(residual_scale_used, min=float(args.local_scale_floor))
    norm_diff = residual_norm - target_norm
    norm_full = torch.mean(norm_diff * norm_diff)
    norm_x = torch.mean(norm_diff[:, :, indices["x"]] ** 2)
    norm_y = torch.mean(norm_diff[:, :, indices["y"]] ** 2)
    norm_last5_x = torch.mean(norm_diff[:, :, indices["last5_x"]] ** 2)
    norm_last5_y = torch.mean(norm_diff[:, :, indices["last5_y"]] ** 2)

    res_amp = torch.mean(residual_norm * residual_norm)
    res_smooth = torch.mean((residual_norm[:, 1:] - residual_norm[:, :-1]) ** 2) if residual_norm.shape[1] > 1 else res_amp * 0.0
    local_response = out["local_response_scale"].squeeze(-1)
    small_mask = (local_response < float(args.small_response_silence_threshold)).to(dtype=pred.dtype)
    if torch.sum(small_mask) > 0:
        silence = torch.sum(torch.mean(residual_norm * residual_norm, dim=-1) * small_mask) / torch.clamp(torch.sum(small_mask), min=1.0)
    else:
        silence = res_amp * 0.0

    pred_last5_x = torch.mean(pred[:, :, indices["last5_x"]], dim=-1)
    teacher_last5_x = torch.mean(teacher[:, :, indices["last5_x"]], dim=-1)
    env_errors = []
    env_losses = []
    for b in range(pred_last5_x.shape[0]):
        pred_center = pred_last5_x[b] - torch.mean(pred_last5_x[b])
        teacher_center = teacher_last5_x[b] - torch.mean(teacher_last5_x[b])
        pred_env = _smooth_rms(pred_center, dt=float(args.dt), window_seconds=float(args.envelope_window_seconds))
        teacher_env = _smooth_rms(teacher_center, dt=float(args.dt), window_seconds=float(args.envelope_window_seconds))
        env_scale = torch.clamp(torch.mean(torch.abs(teacher_center)), min=float(args.envelope_scale_floor))
        env_errors.append(torch.mean(torch.abs(pred_env - teacher_env)) / env_scale)
        env_losses.append(torch.mean(((pred_env - teacher_env) / env_scale) ** 2))
    env_error = torch.stack(env_errors).mean()
    env_loss = torch.stack(env_losses).mean()

    loss = (
        float(args.w_full) * norm_full
        + float(args.w_x) * norm_x
        + float(args.w_y) * norm_y
        + float(args.w_last5_x) * norm_last5_x
        + float(args.w_last5_y) * norm_last5_y
        + float(args.w_envelope_x) * env_loss
        + float(args.w_residual_amp) * res_amp
        + float(args.w_residual_smooth) * res_smooth
        + float(args.w_small_response_silence) * silence
    )
    return {
        "loss": loss,
        "norm_full": norm_full.detach(),
        "norm_x": norm_x.detach(),
        "norm_y": norm_y.detach(),
        "norm_last5_x": norm_last5_x.detach(),
        "norm_last5_y": norm_last5_y.detach(),
        "full_ratio": full_ratio.detach(),
        "x_ratio": x_ratio.detach(),
        "y_ratio": y_ratio.detach(),
        "last5_x_ratio": last5_x_ratio.detach(),
        "last5_y_ratio": last5_y_ratio.detach(),
        "full_ratio_raw": full_ratio_raw.detach(),
        "x_ratio_raw": x_ratio_raw.detach(),
        "y_ratio_raw": y_ratio_raw.detach(),
        "last5_x_ratio_raw": last5_x_ratio_raw.detach(),
        "last5_y_ratio_raw": last5_y_ratio_raw.detach(),
        "full_rmse": torch.sqrt(torch.clamp(full_mse, min=0.0)).detach(),
        "x_rmse": torch.sqrt(torch.clamp(x_mse, min=0.0)).detach(),
        "y_rmse": torch.sqrt(torch.clamp(y_mse, min=0.0)).detach(),
        "last5_x_rmse": torch.sqrt(torch.clamp(last5_x_mse, min=0.0)).detach(),
        "last5_y_rmse": torch.sqrt(torch.clamp(last5_y_mse, min=0.0)).detach(),
        "envelope_x_error": env_error.detach(),
        "envelope_x_loss": env_loss.detach(),
        "residual_amp": res_amp.detach(),
        "residual_smooth": res_smooth.detach(),
        "small_response_silence": silence.detach(),
    }


def compute_step_loss_and_metrics(
    *,
    out: dict[str, torch.Tensor],
    u_teacher_target: torch.Tensor,
    u_static_target: torch.Tensor,
    args: argparse.Namespace,
    indices: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    pred = out["u_pred"]
    residual_norm = out["residual_norm"]
    scale = out["residual_scale_used"]
    teacher = u_teacher_target.to(dtype=pred.dtype)
    static = u_static_target.to(dtype=pred.dtype)
    if str(getattr(args, "loss_protocol", "legacy_residual")) == "matched_phycod":
        return compute_matched_phycod_loss_and_metrics(
            pred=pred.unsqueeze(1),
            teacher=teacher.unsqueeze(1),
            static=static.unsqueeze(1),
            args=args,
            indices=indices,
        )
    diff = pred - teacher
    eps = torch.as_tensor(1.0e-12, dtype=pred.dtype, device=pred.device)

    full_mse = torch.mean(diff * diff)
    x_mse = torch.mean(diff[:, indices["x"]] ** 2)
    y_mse = torch.mean(diff[:, indices["y"]] ** 2)
    last5_x_mse = torch.mean(diff[:, indices["last5_x"]] ** 2)
    last5_y_mse = torch.mean(diff[:, indices["last5_y"]] ** 2)
    base_diff = static - teacher
    base_full_mse = torch.mean(base_diff * base_diff)
    base_x_mse = torch.mean(base_diff[:, indices["x"]] ** 2)
    base_y_mse = torch.mean(base_diff[:, indices["y"]] ** 2)
    base_last5_x_mse = torch.mean(base_diff[:, indices["last5_x"]] ** 2)
    base_last5_y_mse = torch.mean(base_diff[:, indices["last5_y"]] ** 2)
    ratio_floor = torch.as_tensor(float(args.ratio_mse_floor), dtype=pred.dtype, device=pred.device)
    last5_ratio_floor = torch.as_tensor(float(args.last5_ratio_mse_floor), dtype=pred.dtype, device=pred.device)
    full_ratio = full_mse / torch.clamp(base_full_mse, min=ratio_floor)
    x_ratio = x_mse / torch.clamp(base_x_mse, min=ratio_floor)
    y_ratio = y_mse / torch.clamp(base_y_mse, min=ratio_floor)
    last5_x_ratio = last5_x_mse / torch.clamp(base_last5_x_mse, min=last5_ratio_floor)
    last5_y_ratio = last5_y_mse / torch.clamp(base_last5_y_mse, min=last5_ratio_floor)

    target_norm = (teacher - static) / torch.clamp(scale, min=float(args.local_scale_floor))
    norm_diff = residual_norm - target_norm
    norm_full = torch.mean(norm_diff * norm_diff)
    norm_x = torch.mean(norm_diff[:, indices["x"]] ** 2)
    norm_y = torch.mean(norm_diff[:, indices["y"]] ** 2)
    norm_last5_x = torch.mean(norm_diff[:, indices["last5_x"]] ** 2)
    norm_last5_y = torch.mean(norm_diff[:, indices["last5_y"]] ** 2)
    res_amp = torch.mean(residual_norm * residual_norm)
    res_smooth = res_amp * 0.0
    small_mask = (scale.squeeze(-1) < float(args.small_response_silence_threshold)).to(dtype=pred.dtype)
    if torch.sum(small_mask) > 0:
        silence = torch.sum(torch.mean(residual_norm * residual_norm, dim=-1) * small_mask) / torch.clamp(torch.sum(small_mask), min=1.0)
    else:
        silence = res_amp * 0.0
    env_error = res_amp * 0.0
    env_loss = res_amp * 0.0

    loss = (
        float(args.w_full) * norm_full
        + float(args.w_x) * norm_x
        + float(args.w_y) * norm_y
        + float(args.w_last5_x) * norm_last5_x
        + float(args.w_last5_y) * norm_last5_y
        + float(args.w_residual_amp) * res_amp
        + float(args.w_residual_smooth) * res_smooth
        + float(args.w_small_response_silence) * silence
    )
    return {
        "loss": loss,
        "norm_full": norm_full.detach(),
        "norm_x": norm_x.detach(),
        "norm_y": norm_y.detach(),
        "norm_last5_x": norm_last5_x.detach(),
        "norm_last5_y": norm_last5_y.detach(),
        "full_ratio": full_ratio.detach(),
        "x_ratio": x_ratio.detach(),
        "y_ratio": y_ratio.detach(),
        "last5_x_ratio": last5_x_ratio.detach(),
        "last5_y_ratio": last5_y_ratio.detach(),
        "full_ratio_raw": (full_mse / torch.clamp(base_full_mse, min=eps)).detach(),
        "x_ratio_raw": (x_mse / torch.clamp(base_x_mse, min=eps)).detach(),
        "y_ratio_raw": (y_mse / torch.clamp(base_y_mse, min=eps)).detach(),
        "last5_x_ratio_raw": (last5_x_mse / torch.clamp(base_last5_x_mse, min=eps)).detach(),
        "last5_y_ratio_raw": (last5_y_mse / torch.clamp(base_last5_y_mse, min=eps)).detach(),
        "full_rmse": torch.sqrt(torch.clamp(full_mse, min=0.0)).detach(),
        "x_rmse": torch.sqrt(torch.clamp(x_mse, min=0.0)).detach(),
        "y_rmse": torch.sqrt(torch.clamp(y_mse, min=0.0)).detach(),
        "last5_x_rmse": torch.sqrt(torch.clamp(last5_x_mse, min=0.0)).detach(),
        "last5_y_rmse": torch.sqrt(torch.clamp(last5_y_mse, min=0.0)).detach(),
        "envelope_x_error": env_error.detach(),
        "envelope_x_loss": env_loss.detach(),
        "residual_amp": res_amp.detach(),
        "residual_smooth": res_smooth.detach(),
        "small_response_silence": silence.detach(),
    }


def evaluate(
    *,
    model: FullOrderResidualBaseline,
    cases: list[ResidualCase],
    geometry: torch.Tensor,
    args: argparse.Namespace,
    indices: dict[str, torch.Tensor],
    train: bool,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> dict[str, float]:
    model.train(mode=train)
    sums: dict[str, float] = {}
    n = 0
    random_cases = list(cases)
    if train:
        random.shuffle(random_cases)
    for case in random_cases:
        u_static = case.u_static.unsqueeze(0)
        v_static = case.v_static.unsqueeze(0)
        a_static = case.a_static.unsqueeze(0)
        F = case.F_raw.unsqueeze(0)
        F_spectral = case.F_spectral.unsqueeze(0) if case.F_spectral is not None else None
        if train:
            assert optimizer is not None
            optimizer.zero_grad(set_to_none=True)
            out = model(
                u_static=u_static,
                v_static=v_static,
                a_static=a_static,
                F=F,
                geometry_features=geometry,
                load_spectral_features=F_spectral,
            )
            metrics = compute_loss_and_metrics(out=out, case=case, args=args, indices=indices)
            metrics["loss"].backward()
            if float(args.grad_clip_norm) > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip_norm))
            optimizer.step()
        else:
            with torch.no_grad():
                if str(args.prediction_mode) == "one_step":
                    pred = predict_case_onestep(
                        model=model,
                        case=case,
                        geometry=geometry,
                        args=args,
                    )
                    metrics = compute_prediction_metrics(pred=pred, case=case, args=args, indices=indices)
                elif str(args.eval_sampling) == "windows":
                    pred = predict_case_windowed(
                        model=model,
                        case=case,
                        geometry=geometry,
                        args=args,
                    )
                    metrics = compute_prediction_metrics(pred=pred, case=case, args=args, indices=indices)
                else:
                    out = model(
                        u_static=u_static,
                        v_static=v_static,
                        a_static=a_static,
                        F=F,
                        geometry_features=geometry,
                        load_spectral_features=F_spectral,
                    )
                    metrics = compute_loss_and_metrics(out=out, case=case, args=args, indices=indices)
        for k, v in metrics.items():
            sums[k] = sums.get(k, 0.0) + float(v.detach().cpu().item())
        n += 1
    return {k: v / max(n, 1) for k, v in sums.items()}


def train_one_epoch_full_case_batches(
    *,
    model: FullOrderResidualBaseline,
    cases: list[ResidualCase],
    geometry: torch.Tensor,
    args: argparse.Namespace,
    indices: dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
) -> dict[str, float]:
    model.train()
    shuffled = list(cases)
    random.shuffle(shuffled)
    batch_size = max(1, int(getattr(args, "case_batch_size", 0)) or int(args.batch_size))
    max_batches = int(args.max_batches_per_epoch)
    sums: dict[str, float] = {}
    n_batches = 0
    n_cases = 0

    for offset in range(0, len(shuffled), batch_size):
        chunk = shuffled[offset:offset + batch_size]
        by_length: dict[int, list[ResidualCase]] = {}
        for case in chunk:
            by_length.setdefault(int(case.u_static.shape[0]), []).append(case)
        for batch_cases in by_length.values():
            if max_batches > 0 and n_batches >= max_batches:
                break
            u_static = torch.stack([case.u_static for case in batch_cases], dim=0)
            v_static = torch.stack([case.v_static for case in batch_cases], dim=0)
            a_static = torch.stack([case.a_static for case in batch_cases], dim=0)
            u_teacher = torch.stack([case.u_teacher for case in batch_cases], dim=0)
            F_raw = torch.stack([case.F_raw for case in batch_cases], dim=0)
            if batch_cases[0].F_spectral is None:
                F_spectral = None
            else:
                F_spectral = torch.stack([case.F_spectral for case in batch_cases], dim=0)

            optimizer.zero_grad(set_to_none=True)
            out = model(
                u_static=u_static,
                v_static=v_static,
                a_static=a_static,
                F=F_raw,
                geometry_features=geometry,
                load_spectral_features=F_spectral,
            )
            metrics = compute_window_loss_and_metrics(
                out=out,
                u_teacher=u_teacher,
                u_static=u_static,
                args=args,
                indices=indices,
            )
            metrics["loss"].backward()
            if float(args.grad_clip_norm) > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip_norm))
            optimizer.step()
            for key, value in metrics.items():
                sums[key] = sums.get(key, 0.0) + float(value.detach().cpu().item())
            n_batches += 1
            n_cases += len(batch_cases)
        if max_batches > 0 and n_batches >= max_batches:
            break

    out = {key: value / max(n_batches, 1) for key, value in sums.items()}
    out["num_case_batches"] = float(n_batches)
    out["num_cases"] = float(n_cases)
    return out
def train_one_epoch_windows(
    *,
    model: FullOrderResidualBaseline,
    cases: list[ResidualCase],
    window_refs: list[WindowRef],
    geometry: torch.Tensor,
    args: argparse.Namespace,
    indices: dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
) -> dict[str, float]:
    model.train()
    refs = list(window_refs)
    random.shuffle(refs)
    batch_size = max(1, int(args.batch_size))
    max_batches = int(args.max_batches_per_epoch)
    batches: list[list[WindowRef]] = [refs[i:i + batch_size] for i in range(0, len(refs), batch_size)]
    if max_batches > 0:
        batches = batches[:max_batches]
    sums: dict[str, float] = {}
    n = 0
    for batch_refs in batches:
        batch = make_window_batch(cases, batch_refs)
        optimizer.zero_grad(set_to_none=True)
        out = model(
            u_static=batch["u_static"],
            v_static=batch["v_static"],
            a_static=batch["a_static"],
            F=batch["F_raw"],
            geometry_features=geometry,
            load_spectral_features=batch["F_spectral"],
        )
        metrics = compute_window_loss_and_metrics(
            out=out,
            u_teacher=batch["u_teacher"],
            u_static=batch["u_static"],
            args=args,
            indices=indices,
        )
        metrics["loss"].backward()
        if float(args.grad_clip_norm) > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip_norm))
        optimizer.step()
        for k, v in metrics.items():
            sums[k] = sums.get(k, 0.0) + float(v.detach().cpu().item())
        n += 1
    out = {k: v / max(n, 1) for k, v in sums.items()}
    out["num_window_batches"] = float(n)
    out["num_windows"] = float(len(refs))
    return out


def train_one_epoch_steps(
    *,
    model: FullOrderResidualBaseline,
    cases: list[ResidualCase],
    step_refs: list[StepRef],
    geometry: torch.Tensor,
    args: argparse.Namespace,
    indices: dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
) -> dict[str, float]:
    model.train()
    refs = list(step_refs)
    random.shuffle(refs)
    batch_size = max(1, int(args.batch_size))
    max_batches = int(args.max_batches_per_epoch)
    batches: list[list[StepRef]] = [refs[i:i + batch_size] for i in range(0, len(refs), batch_size)]
    if max_batches > 0:
        batches = batches[:max_batches]
    sums: dict[str, float] = {}
    n = 0
    for batch_refs in batches:
        batch = make_step_batch(cases, batch_refs)
        optimizer.zero_grad(set_to_none=True)
        out = model.forward_one_step(
            u_static=batch["u_static"],
            v_static=batch["v_static"],
            a_static=batch["a_static"],
            F=batch["F_raw"],
            u_static_target=batch["u_static_target"],
            geometry_features=geometry,
            load_spectral_features=batch["F_spectral"],
        )
        metrics = compute_step_loss_and_metrics(
            out=out,
            u_teacher_target=batch["u_teacher_target"],
            u_static_target=batch["u_static_target"],
            args=args,
            indices=indices,
        )
        metrics["loss"].backward()
        if float(args.grad_clip_norm) > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip_norm))
        optimizer.step()
        for k, v in metrics.items():
            sums[k] = sums.get(k, 0.0) + float(v.detach().cpu().item())
        n += 1
    out = {k: v / max(n, 1) for k, v in sums.items()}
    out["num_step_batches"] = float(n)
    out["num_step_windows"] = float(len(refs))
    return out


def select_true_metric_score(metrics: dict[str, float]) -> float:
    return (
        0.25 * float(metrics["x_ratio"])
        + 0.25 * float(metrics["y_ratio"])
        + 0.25 * float(metrics["last5_x_ratio"])
        + 0.10 * float(metrics["last5_y_ratio"])
        + 0.10 * float(metrics["full_ratio"])
        + 0.05 * float(metrics["envelope_x_error"])
    )


def _metric_value(metrics: dict[str, float], name: str, default: float = 0.0) -> float:
    return float(metrics.get(name, default))


def _piecewise_amplitude_curriculum_multiplier(
    *,
    epoch: int,
    mid_epoch: int,
    full_epoch: int,
    mid_multiplier: float,
    full_multiplier: float,
) -> float:
    epoch = int(epoch)
    mid_epoch = int(mid_epoch)
    full_epoch = int(full_epoch)
    mid_multiplier = float(mid_multiplier)
    full_multiplier = float(full_multiplier)
    if mid_epoch <= 1:
        first_stage = mid_multiplier
    elif epoch <= 1:
        first_stage = 1.0
    elif epoch >= mid_epoch:
        first_stage = mid_multiplier
    else:
        frac = float(epoch - 1) / float(mid_epoch - 1)
        first_stage = 1.0 + frac * (mid_multiplier - 1.0)
    if epoch <= mid_epoch:
        return float(first_stage)
    if full_epoch <= mid_epoch or epoch >= full_epoch:
        return float(full_multiplier)
    frac = float(epoch - mid_epoch) / float(full_epoch - mid_epoch)
    return float(mid_multiplier + frac * (full_multiplier - mid_multiplier))


def _phase_progress_amplitude_curriculum_multiplier(
    *,
    q: float,
    start_q: float,
    mid_q: float,
    full_q: float,
    mid_multiplier: float,
    full_multiplier: float,
) -> float:
    try:
        q = float(q)
    except Exception:
        q = float("nan")
    if not math.isfinite(q):
        return 1.0
    start_q = float(start_q)
    mid_q = float(mid_q)
    full_q = float(full_q)
    mid_multiplier = float(mid_multiplier)
    full_multiplier = float(full_multiplier)
    if q <= start_q:
        return 1.0
    if q >= full_q:
        return full_multiplier
    if mid_q <= start_q:
        mid_q = start_q + 1.0e-6
    if full_q <= mid_q:
        full_q = mid_q + 1.0e-6
    if q <= mid_q:
        frac = (q - start_q) / max(mid_q - start_q, 1.0e-12)
        return float(1.0 + frac * (mid_multiplier - 1.0))
    frac = (q - mid_q) / max(full_q - mid_q, 1.0e-12)
    return float(mid_multiplier + frac * (full_multiplier - mid_multiplier))


def update_phase_progress_state(
    *,
    state: dict[str, float],
    valid_metrics: dict[str, float],
    args: argparse.Namespace,
    epoch: int,
) -> dict[str, float]:
    # Matched supervision uses the full alignment aggregate, without a gate term.
    matched = str(getattr(args, "loss_protocol", "legacy_residual")) == "matched_phycod"
    freq = _metric_value(valid_metrics, "freq_loss" if matched else "spectrum_loss")
    lag = _metric_value(valid_metrics, "lag_loss")
    peak = _metric_value(valid_metrics, "peak_time_loss")
    if not bool(state.get("baseline_initialized", 0.0)):
        fixed_freq = float(getattr(args, "amplitude_curriculum_phase_progress_baseline_freq_loss", -1.0))
        fixed_lag = float(getattr(args, "amplitude_curriculum_phase_progress_baseline_lag_loss", -1.0))
        fixed_peak = float(getattr(args, "amplitude_curriculum_phase_progress_baseline_peak_time_loss", -1.0))
        use_fixed = (
            math.isfinite(fixed_freq) and fixed_freq > 0.0
            and math.isfinite(fixed_lag) and fixed_lag > 0.0
            and math.isfinite(fixed_peak) and fixed_peak > 0.0
        )
        state["baseline_freq_loss"] = max(fixed_freq if use_fixed else freq, 1.0e-12)
        state["baseline_lag_loss"] = max(fixed_lag if use_fixed else lag, 1.0e-12)
        state["baseline_peak_time_loss"] = max(fixed_peak if use_fixed else peak, 1.0e-12)
        state["baseline_external"] = 1.0 if use_fixed else 0.0
        state["baseline_initialized"] = 1.0
        if not use_fixed:
            freq_ratio = lag_ratio = peak_ratio = 1.0
        else:
            freq_ratio = freq / max(float(state["baseline_freq_loss"]), 1.0e-12)
            lag_ratio = lag / max(float(state["baseline_lag_loss"]), 1.0e-12)
            peak_ratio = peak / max(float(state["baseline_peak_time_loss"]), 1.0e-12)
    else:
        freq_ratio = freq / max(float(state["baseline_freq_loss"]), 1.0e-12)
        lag_ratio = lag / max(float(state["baseline_lag_loss"]), 1.0e-12)
        peak_ratio = peak / max(float(state["baseline_peak_time_loss"]), 1.0e-12)
    phase_ready_score = 0.5 * freq_ratio + 0.3 * lag_ratio + 0.2 * peak_ratio
    plateau = float(getattr(args, "amplitude_curriculum_phase_progress_plateau", 0.65))
    q = (1.0 - phase_ready_score) / max(1.0 - plateau, 1.0e-6)
    q = max(0.0, min(1.0, float(q)))
    state.update(
        {
            "epoch": float(epoch),
            "freq_ratio": float(freq_ratio),
            "lag_ratio": float(lag_ratio),
            "peak_time_ratio": float(peak_ratio),
            "phase_ready_score": float(phase_ready_score),
            "phase_progress_q": float(q),
            "phase_progress_plateau": float(plateau),
        }
    )
    return state


def make_epoch_loss_args(
    args: argparse.Namespace,
    *,
    epoch: int,
    phase_progress_state: Optional[dict[str, float]] = None,
) -> tuple[argparse.Namespace, dict[str, float]]:
    epoch_args = copy.copy(args)
    metrics = {
        "amplitude_curriculum_enabled": 0.0,
        "amplitude_curriculum_mode_code": 0.0,
        "amplitude_curriculum_phase_score_used": float("nan"),
        "amplitude_curriculum_phase_progress_q_used": float("nan"),
        "amplitude_curriculum_phase_progress_source_epoch": float("nan"),
        "amplitude_curriculum_env_x_multiplier": 1.0,
        "amplitude_curriculum_last5_x_multiplier": 1.0,
        "amplitude_curriculum_peak_x_multiplier": 1.0,
        "effective_w_envelope_x": float(getattr(args, "w_envelope_x", 0.0)),
        "effective_w_last5_x": float(getattr(args, "w_last5_x", 0.0)),
        "effective_w_peak_x": float(getattr(args, "w_peak_x", 0.0)),
    }
    if not bool(getattr(args, "use_amplitude_curriculum", False)):
        return epoch_args, metrics

    mode = str(getattr(args, "amplitude_curriculum_mode", "fixed_epoch")).strip().lower()
    if mode in {"phase_progress", "phase-ready", "phase_ready"}:
        state = phase_progress_state or {}
        q_used = float(state.get("phase_progress_q", float("nan")))
        phase_score_used = float(state.get("phase_ready_score", float("nan")))
        source_epoch = float(state.get("epoch", float("nan")))
        start_q = float(getattr(args, "amplitude_curriculum_phase_progress_start", 0.63))
        mid_q = float(getattr(args, "amplitude_curriculum_phase_progress_mid", 0.8))
        full_q = float(getattr(args, "amplitude_curriculum_phase_progress_full", 1.0))
        env_mult = _phase_progress_amplitude_curriculum_multiplier(
            q=q_used,
            start_q=start_q,
            mid_q=mid_q,
            full_q=full_q,
            mid_multiplier=float(getattr(args, "amplitude_curriculum_env_x_mid_multiplier", 1.2)),
            full_multiplier=float(getattr(args, "amplitude_curriculum_env_x_full_multiplier", 1.6)),
        )
        last5_mult = _phase_progress_amplitude_curriculum_multiplier(
            q=q_used,
            start_q=start_q,
            mid_q=mid_q,
            full_q=full_q,
            mid_multiplier=float(getattr(args, "amplitude_curriculum_last5_x_mid_multiplier", 1.1)),
            full_multiplier=float(getattr(args, "amplitude_curriculum_last5_x_full_multiplier", 1.25)),
        )
        peak_mult = _phase_progress_amplitude_curriculum_multiplier(
            q=q_used,
            start_q=start_q,
            mid_q=mid_q,
            full_q=full_q,
            mid_multiplier=float(getattr(args, "amplitude_curriculum_peak_x_mid_multiplier", 1.05)),
            full_multiplier=float(getattr(args, "amplitude_curriculum_peak_x_full_multiplier", 1.15)),
        )
        metrics.update(
            {
                "amplitude_curriculum_mode_code": 2.0,
                "amplitude_curriculum_phase_score_used": float(phase_score_used),
                "amplitude_curriculum_phase_progress_q_used": float(q_used),
                "amplitude_curriculum_phase_progress_source_epoch": float(source_epoch),
            }
        )
    else:
        env_mult = _piecewise_amplitude_curriculum_multiplier(
            epoch=epoch,
            mid_epoch=int(getattr(args, "amplitude_curriculum_mid_epoch", 8)),
            full_epoch=int(getattr(args, "amplitude_curriculum_full_epoch", 16)),
            mid_multiplier=float(getattr(args, "amplitude_curriculum_env_x_mid_multiplier", 1.2)),
            full_multiplier=float(getattr(args, "amplitude_curriculum_env_x_full_multiplier", 1.6)),
        )
        last5_mult = _piecewise_amplitude_curriculum_multiplier(
            epoch=epoch,
            mid_epoch=int(getattr(args, "amplitude_curriculum_mid_epoch", 8)),
            full_epoch=int(getattr(args, "amplitude_curriculum_full_epoch", 16)),
            mid_multiplier=float(getattr(args, "amplitude_curriculum_last5_x_mid_multiplier", 1.1)),
            full_multiplier=float(getattr(args, "amplitude_curriculum_last5_x_full_multiplier", 1.25)),
        )
        peak_mult = _piecewise_amplitude_curriculum_multiplier(
            epoch=epoch,
            mid_epoch=int(getattr(args, "amplitude_curriculum_mid_epoch", 8)),
            full_epoch=int(getattr(args, "amplitude_curriculum_full_epoch", 16)),
            mid_multiplier=float(getattr(args, "amplitude_curriculum_peak_x_mid_multiplier", 1.05)),
            full_multiplier=float(getattr(args, "amplitude_curriculum_peak_x_full_multiplier", 1.15)),
        )
        metrics["amplitude_curriculum_mode_code"] = 1.0

    epoch_args.w_envelope_x = float(args.w_envelope_x) * env_mult
    epoch_args.w_last5_x = float(args.w_last5_x) * last5_mult
    epoch_args.w_peak_x = float(args.w_peak_x) * peak_mult
    metrics.update(
        {
            "amplitude_curriculum_enabled": 1.0,
            "amplitude_curriculum_env_x_multiplier": float(env_mult),
            "amplitude_curriculum_last5_x_multiplier": float(last5_mult),
            "amplitude_curriculum_peak_x_multiplier": float(peak_mult),
            "effective_w_envelope_x": float(epoch_args.w_envelope_x),
            "effective_w_last5_x": float(epoch_args.w_last5_x),
            "effective_w_peak_x": float(epoch_args.w_peak_x),
        }
    )
    return epoch_args, metrics


def select_checkpoint_score(metrics: dict[str, float], args: argparse.Namespace) -> float:
    mode = str(getattr(args, "best_score_mode", "true_metric"))
    if mode == "teacher_goal":
        return (
            float(getattr(args, "best_teacher_goal_global_x_weight", 0.28)) * _metric_value(metrics, "x_ratio")
            + float(getattr(args, "best_teacher_goal_global_y_weight", 0.15)) * _metric_value(metrics, "y_ratio")
            + float(getattr(args, "best_teacher_goal_last5_x_mse_weight", 0.25)) * _metric_value(metrics, "last5_x_ratio")
            + float(getattr(args, "best_teacher_goal_last5_y_mse_weight", 0.14)) * _metric_value(metrics, "last5_y_ratio")
            + float(getattr(args, "best_teacher_goal_freq_weight", 0.04)) * _metric_value(metrics, "spectrum_loss")
            + float(getattr(args, "best_teacher_goal_phase_lag_weight", 0.03))
            * (_metric_value(metrics, "peak_time_loss") + _metric_value(metrics, "lag_loss"))
            + float(getattr(args, "best_teacher_goal_last5_x_envelope_weight", 0.12)) * _metric_value(metrics, "envelope_x_loss")
            + float(getattr(args, "best_teacher_goal_last5_y_envelope_weight", 0.02)) * _metric_value(metrics, "envelope_y_loss")
        )
    if mode != "true_metric":
        raise ValueError(f"Unknown best_score_mode={mode!r}")
    return select_true_metric_score(metrics)


def is_checkpoint_eligible(
    epoch: int,
    metrics: dict[str, float],
    args: argparse.Namespace,
) -> tuple[bool, str]:
    best_start_epoch = max(1, int(getattr(args, "best_start_epoch", 1)))
    if int(epoch) < best_start_epoch:
        return False, "before_best_start_epoch"
    if bool(getattr(args, "use_x_constraint_for_best", False)):
        x_ratio = _metric_value(metrics, "x_ratio", math.inf)
        x_limit = float(getattr(args, "x_best_constraint_max", math.inf))
        if x_ratio > x_limit:
            return False, "x_constraint"
    return True, "PASS"
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train full-order direct residual baselines.")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--train-case-paths", required=True)
    p.add_argument("--valid-case-paths", required=True)
    p.add_argument("--temporal-model", choices=["lstm", "transformer"], required=True)
    p.add_argument("--prediction-mode", choices=["one_step", "window_sequence"], default="one_step")
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--train-sampling", choices=["windows", "full_case"], default="windows")
    p.add_argument("--eval-sampling", choices=["windows", "full_case"], default="windows")
    p.add_argument("--residual-window-size", type=int, default=192)
    p.add_argument("--residual-window-stride", type=int, default=32)
    p.add_argument("--eval-window-size", type=int, default=0)
    p.add_argument("--eval-window-stride", type=int, default=0)
    p.add_argument("--eval-batch-size", type=int, default=0)
    p.add_argument("--stitch-window", choices=["hann", "triangular", "uniform"], default="hann")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-batches-per-epoch", type=int, default=0)
    p.add_argument("--lr", type=float, default=6.0e-5)
    p.add_argument("--weight-decay", type=float, default=1.0e-4)
    p.add_argument("--grad-clip-norm", type=float, default=1.0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=20240515)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--dt", type=float, default=0.01)
    p.add_argument("--n-nodes", type=int, default=48)
    p.add_argument("--dof-per-node", type=int, default=6)
    p.add_argument("--blade-csv", default=str(PROJECT_ROOT / "data" / "raw" / "nrel5mw" / "blade_master.csv"))
    p.add_argument("--twist-column", default="initial_twist_deg")
    p.add_argument("--phi-sign", type=float, default=-1.0)
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--n-spatial-heads", type=int, default=4)
    p.add_argument("--spatial-mlp-hidden-dim", type=int, default=128)
    p.add_argument("--n-temporal-heads", type=int, default=4)
    p.add_argument("--n-temporal-layers", type=int, default=2)
    p.add_argument("--temporal-ff-dim", type=int, default=128)
    p.add_argument("--lstm-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--temporal-window-size", type=int, default=192)
    p.add_argument("--use-response-branch", action="store_true", default=True)
    p.add_argument("--no-response-branch", dest="use_response_branch", action="store_false")
    p.add_argument("--use-load-branch", action="store_true", default=True)
    p.add_argument("--no-load-branch", dest="use_load_branch", action="store_false")
    p.add_argument("--use-geometry-branch", action="store_true", default=True)
    p.add_argument("--no-geometry-branch", dest="use_geometry_branch", action="store_false")
    p.add_argument("--condition-dynamic-branches-on-geometry", action="store_true", default=True)
    p.add_argument("--no-condition-dynamic-branches-on-geometry", dest="condition_dynamic_branches_on_geometry", action="store_false")
    p.add_argument("--use-load-spectral-features", action="store_true", default=True)
    p.add_argument("--no-load-spectral-features", dest="use_load_spectral_features", action="store_false")
    p.add_argument("--load-spectral-window-size", type=int, default=192)
    p.add_argument("--load-spectral-freq-min", type=float, default=0.05)
    p.add_argument("--load-spectral-freq-max", type=float, default=5.0)
    p.add_argument("--load-spectral-bands", default="0.05-0.20,0.20-0.45,0.45-0.80,0.80-1.50,1.50-5.00")
    p.add_argument("--load-spectral-observations", default="tip,last5,mean")
    p.add_argument("--load-spectral-last-k", type=int, default=5)
    p.add_argument("--load-spectral-active-rel-threshold", type=float, default=1.0e-3)
    p.add_argument("--load-spectral-active-abs-threshold", type=float, default=1.0e-12)
    p.add_argument("--residual-scale-mode", choices=["local_window", "global_per_dof"], default="local_window")
    p.add_argument("--local-scale-window-size", type=int, default=192)
    p.add_argument("--local-scale-floor", type=float, default=1.0e-3)
    p.add_argument("--residual-scale-floor", type=float, default=1.0e-3)
    p.add_argument("--residual-clip", type=float, default=6.0)
    p.add_argument("--zero-init-head", action="store_true", default=True)
    p.add_argument("--no-zero-init-head", dest="zero_init_head", action="store_false")
    p.add_argument("--ratio-mse-floor", type=float, default=1.0e-4)
    p.add_argument("--last5-ratio-mse-floor", type=float, default=1.0e-4)
    p.add_argument("--w-full", type=float, default=0.10)
    p.add_argument("--w-x", type=float, default=0.25)
    p.add_argument("--w-y", type=float, default=0.25)
    p.add_argument("--w-last5-x", type=float, default=0.25)
    p.add_argument("--w-last5-y", type=float, default=0.10)
    p.add_argument("--w-envelope-x", type=float, default=0.08)
    p.add_argument("--w-residual-amp", type=float, default=1.0e-4)
    p.add_argument("--w-residual-smooth", type=float, default=1.0e-4)
    p.add_argument("--w-small-response-silence", type=float, default=1.0e-3)
    p.add_argument("--small-response-silence-threshold", type=float, default=0.10)
    p.add_argument("--envelope-window-seconds", type=float, default=0.64)
    p.add_argument("--envelope-scale-floor", type=float, default=1.0)
    p.add_argument("--use-amplitude-curriculum", action="store_true", default=False)
    p.add_argument("--no-amplitude-curriculum", dest="use_amplitude_curriculum", action="store_false")
    p.add_argument("--amplitude-curriculum-mode", default="fixed_epoch")
    p.add_argument("--amplitude-curriculum-mid-epoch", type=int, default=8)
    p.add_argument("--amplitude-curriculum-full-epoch", type=int, default=16)
    p.add_argument("--amplitude-curriculum-env-x-mid-multiplier", type=float, default=1.2)
    p.add_argument("--amplitude-curriculum-env-x-full-multiplier", type=float, default=1.6)
    p.add_argument("--amplitude-curriculum-last5-x-mid-multiplier", type=float, default=1.1)
    p.add_argument("--amplitude-curriculum-last5-x-full-multiplier", type=float, default=1.25)
    p.add_argument("--amplitude-curriculum-peak-x-mid-multiplier", type=float, default=1.05)
    p.add_argument("--amplitude-curriculum-peak-x-full-multiplier", type=float, default=1.15)
    p.add_argument("--amplitude-curriculum-phase-progress-plateau", type=float, default=0.65)
    p.add_argument("--amplitude-curriculum-phase-progress-start", type=float, default=0.63)
    p.add_argument("--amplitude-curriculum-phase-progress-mid", type=float, default=0.8)
    p.add_argument("--amplitude-curriculum-phase-progress-full", type=float, default=1.0)
    p.add_argument("--amplitude-curriculum-phase-progress-baseline-freq-loss", type=float, default=-1.0)
    p.add_argument("--amplitude-curriculum-phase-progress-baseline-lag-loss", type=float, default=-1.0)
    p.add_argument("--amplitude-curriculum-phase-progress-baseline-peak-time-loss", type=float, default=-1.0)
    p.add_argument("--loss-protocol", choices=["legacy_residual", "matched_phycod"], default="legacy_residual")
    p.add_argument("--valid-every", type=int, default=1)
    p.add_argument("--case-batch-size", type=int, default=0)
    p.add_argument("--best-score-mode", choices=["true_metric", "teacher_goal"], default="true_metric")
    p.add_argument("--best-start-epoch", type=int, default=1)
    p.add_argument("--use-x-constraint-for-best", action="store_true", default=False)
    p.add_argument("--no-x-constraint-for-best", dest="use_x_constraint_for_best", action="store_false")
    p.add_argument("--x-best-constraint-max", type=float, default=math.inf)
    p.add_argument("--best-teacher-goal-global-x-weight", type=float, default=0.28)
    p.add_argument("--best-teacher-goal-global-y-weight", type=float, default=0.15)
    p.add_argument("--best-teacher-goal-last5-x-mse-weight", type=float, default=0.25)
    p.add_argument("--best-teacher-goal-last5-y-mse-weight", type=float, default=0.14)
    p.add_argument("--best-teacher-goal-freq-weight", type=float, default=0.04)
    p.add_argument("--best-teacher-goal-phase-lag-weight", type=float, default=0.03)
    p.add_argument("--best-teacher-goal-last5-x-envelope-weight", type=float, default=0.12)
    p.add_argument("--best-teacher-goal-last5-y-envelope-weight", type=float, default=0.02)
    p.add_argument("--w-tip-y", type=float, default=0.0)
    p.add_argument("--w-x-guard", type=float, default=0.0)
    p.add_argument("--x-guard-tol", type=float, default=0.0)
    p.add_argument("--w-spec-x", type=float, default=0.0)
    p.add_argument("--w-spec-y", type=float, default=0.0)
    p.add_argument("--w-peak-x", type=float, default=0.0)
    p.add_argument("--w-peak-y", type=float, default=0.0)
    p.add_argument("--freq-min", type=float, default=0.05)
    p.add_argument("--freq-max", type=float, default=5.0)
    p.add_argument("--freq-peak-temperature", type=float, default=0.02)
    p.add_argument("--alignment-observations", default="tip,last5")
    p.add_argument("--alignment-last-k", type=int, default=5)
    p.add_argument("--w-peak-time-x", type=float, default=0.0)
    p.add_argument("--w-peak-time-y", type=float, default=0.0)
    p.add_argument("--peak-time-start", type=float, default=0.0)
    p.add_argument("--peak-time-end", type=float, default=None)
    p.add_argument("--peak-time-window-seconds", type=float, default=0.35)
    p.add_argument("--peak-time-temperature", type=float, default=0.08)
    p.add_argument("--peak-time-min-distance-seconds", type=float, default=0.30)
    p.add_argument("--peak-time-prominence-std", type=float, default=0.15)
    p.add_argument("--peak-time-max-events", type=int, default=16)
    p.add_argument("--w-lag-x", type=float, default=0.0)
    p.add_argument("--w-lag-y", type=float, default=0.0)
    p.add_argument("--lag-start", type=float, default=0.0)
    p.add_argument("--lag-end", type=float, default=None)
    p.add_argument("--lag-window-seconds", type=float, default=2.56)
    p.add_argument("--lag-stride-seconds", type=float, default=1.28)
    p.add_argument("--max-lag-seconds", type=float, default=0.80)
    p.add_argument("--lag-temperature", type=float, default=0.05)
    p.add_argument("--w-envelope-y", type=float, default=0.0)
    p.add_argument("--use-adaptive-phase-window-loss", action="store_true", default=False)
    p.add_argument("--no-adaptive-phase-window-loss", dest="use_adaptive_phase_window_loss", action="store_false")
    p.add_argument("--phase-window-observations", default="tip,last5")
    p.add_argument("--phase-window-last-k", type=int, default=5)
    p.add_argument("--phase-window-start", type=float, default=0.0)
    p.add_argument("--phase-window-end", type=float, default=None)
    p.add_argument("--phase-window-size-seconds", type=float, default=1.92)
    p.add_argument("--phase-window-stride-seconds", type=float, default=0.64)
    p.add_argument("--phase-window-top-k", type=int, default=6)
    p.add_argument("--phase-window-score-temperature", type=float, default=0.25)
    p.add_argument("--phase-window-gate-score-ref", type=float, default=0.12)
    p.add_argument("--phase-window-max-lag-seconds", type=float, default=0.50)
    p.add_argument("--phase-window-lag-temperature", type=float, default=0.04)
    p.add_argument("--phase-window-freq-min", type=float, default=0.05)
    p.add_argument("--phase-window-freq-max", type=float, default=5.0)
    p.add_argument("--w-adaptive-phase-x", type=float, default=0.0)
    p.add_argument("--w-adaptive-phase-y", type=float, default=0.0)
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    random.seed(int(args.seed))
    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    dtype = torch.float32
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    train_paths = _parse_case_paths(args.train_case_paths)
    valid_paths = _parse_case_paths(args.valid_case_paths)
    max_steps = int(args.max_steps) if int(args.max_steps) > 0 else None

    print("=" * 100)
    print("[Train] Full-order residual baseline")
    print("=" * 100)
    print(f"  temporal_model = {args.temporal_model}")
    print(f"  prediction_mode = {args.prediction_mode}")
    print(f"  residual_scale = {args.residual_scale_mode}")
    print(f"  loss_protocol  = {args.loss_protocol}")
    print(f"  train_sampling = {args.train_sampling}")
    if args.train_sampling == "windows":
        print(
            f"  windows        = size={int(args.residual_window_size)}, "
            f"stride={int(args.residual_window_stride)}, batch={int(args.batch_size)}"
        )
    if args.eval_sampling == "windows":
        eval_win = int(args.eval_window_size) if int(args.eval_window_size) > 0 else int(args.residual_window_size)
        eval_stride = int(args.eval_window_stride) if int(args.eval_window_stride) > 0 else int(args.residual_window_stride)
        print(f"  eval_windows   = size={eval_win}, stride={eval_stride}, stitch={args.stitch_window}")
    else:
        print("  eval_windows   = disabled; full_case validation")
    if args.train_sampling == "full_case":
        case_batch = max(1, int(args.case_batch_size) if int(args.case_batch_size) > 0 else int(args.batch_size))
        print(f"  case_batch     = {case_batch}")
    print(f"  valid_every    = {max(1, int(args.valid_every))}")
    print(f"  best_score_mode = {args.best_score_mode}")
    print(f"  output_dir     = {out_dir}")
    print(f"  train/valid    = {len(train_paths)}/{len(valid_paths)}")
    print(f"  device         = {device}")
    if args.prediction_mode == "one_step" and args.train_sampling != "windows":
        raise ValueError("--prediction-mode one_step requires --train-sampling windows.")
    if str(args.loss_protocol) == "matched_phycod":
        if str(args.prediction_mode) != "window_sequence":
            raise ValueError("--loss-protocol matched_phycod requires --prediction-mode window_sequence.")
        if str(args.train_sampling) != "full_case" or str(args.eval_sampling) != "full_case":
            raise ValueError("--loss-protocol matched_phycod requires full_case train/eval sampling.")

    train_cases = load_cases_with_progress(
        train_paths,
        split_name="train",
        device=device,
        dtype=dtype,
        max_steps=max_steps,
        args=args,
        output_dir=out_dir,
    )
    valid_cases = load_cases_with_progress(
        valid_paths,
        split_name="valid",
        device=device,
        dtype=dtype,
        max_steps=max_steps,
        args=args,
        output_dir=out_dir,
    )
    window_refs: list[WindowRef] = []
    step_refs: list[StepRef] = []
    if args.train_sampling == "windows":
        effective_window = min(int(args.residual_window_size), min(int(c.u_static.shape[0]) for c in train_cases))
        if effective_window != int(args.residual_window_size):
            print(f"  effective_window = {effective_window} (limited by max_steps/case length)")
        if args.prediction_mode == "one_step":
            step_refs = build_step_refs(
                train_cases,
                window_size=effective_window,
                stride=int(args.residual_window_stride),
            )
            print(f"  train_step_windows = {len(step_refs)}")
        else:
            window_refs = build_window_refs(
                train_cases,
                window_size=effective_window,
                stride=int(args.residual_window_stride),
            )
            print(f"  train_windows  = {len(window_refs)}")

    geo = build_blade_geometry_features(
        BladeGeometryFeatureConfig(
            blade_csv=str(args.blade_csv),
            twist_column=str(args.twist_column),
            phi_sign=float(args.phi_sign),
            exclude_root_station=True,
        )
    )
    geometry = torch.as_tensor(geo.features, dtype=dtype, device=device)
    residual_scale = fit_residual_scale(train_cases, floor=float(args.residual_scale_floor)).to(device=device, dtype=dtype)
    spectral_mean, spectral_std = fit_spectral_stats(train_cases)

    model = FullOrderResidualBaseline(
        temporal_model=str(args.temporal_model),
        geometry_dim=int(geometry.shape[-1]),
        residual_scale=residual_scale,
        args=args,
    ).to(device)
    model.set_load_spectral_stats(spectral_mean, spectral_std)

    n_nodes = int(args.n_nodes)
    indices = {
        "x": torch.as_tensor(_component_indices(n_nodes, "x"), dtype=torch.long, device=device),
        "y": torch.as_tensor(_component_indices(n_nodes, "y"), dtype=torch.long, device=device),
        "last5_x": torch.as_tensor(_last_k_component_indices(n_nodes, "x", 5), dtype=torch.long, device=device),
        "last5_y": torch.as_tensor(_last_k_component_indices(n_nodes, "y", 5), dtype=torch.long, device=device),
        "tip_y": torch.as_tensor(_component_indices(n_nodes, "y")[-1], dtype=torch.long, device=device),
    }
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    history_path = out_dir / "training_history.csv"
    best_score = math.inf
    best_epoch = -1
    best_path = out_dir / "best_fullorder_residual_baseline.pt"
    start = time.time()
    rows: list[dict[str, float | int | str]] = []
    last_valid_metrics: Optional[dict[str, float]] = None
    phase_progress_state: dict[str, float] = {}
    valid_every = max(1, int(args.valid_every))
    for epoch in range(1, int(args.epochs) + 1):
        epoch_args, curriculum_metrics = make_epoch_loss_args(
            args,
            epoch=epoch,
            phase_progress_state=phase_progress_state,
        )
        if args.train_sampling == "windows" and args.prediction_mode == "one_step":
            train_metrics = train_one_epoch_steps(
                model=model,
                cases=train_cases,
                step_refs=step_refs,
                geometry=geometry,
                args=epoch_args,
                indices=indices,
                optimizer=optimizer,
            )
        elif args.train_sampling == "windows":
            train_metrics = train_one_epoch_windows(
                model=model,
                cases=train_cases,
                window_refs=window_refs,
                geometry=geometry,
                args=epoch_args,
                indices=indices,
                optimizer=optimizer,
            )
        else:
            train_metrics = train_one_epoch_full_case_batches(
                model=model,
                cases=train_cases,
                geometry=geometry,
                args=epoch_args,
                indices=indices,
                optimizer=optimizer,
            )
        valid_ran = epoch == 1 or epoch == int(args.epochs) or (epoch % valid_every == 0)
        if valid_ran:
            valid_metrics = evaluate(
                model=model,
                cases=valid_cases,
                geometry=geometry,
                args=epoch_args,
                indices=indices,
                train=False,
            )
            last_valid_metrics = valid_metrics
            if bool(getattr(args, "use_amplitude_curriculum", False)) and str(getattr(args, "amplitude_curriculum_mode", "")).strip().lower() in {"phase_progress", "phase-ready", "phase_ready"}:
                phase_progress_state = update_phase_progress_state(
                    state=phase_progress_state,
                    valid_metrics=valid_metrics,
                    args=args,
                    epoch=epoch,
                )
        elif last_valid_metrics is not None:
            valid_metrics = dict(last_valid_metrics)
        else:
            valid_metrics = evaluate(
                model=model,
                cases=valid_cases,
                geometry=geometry,
                args=epoch_args,
                indices=indices,
                train=False,
            )
            last_valid_metrics = valid_metrics
            valid_ran = True
        score = select_checkpoint_score(valid_metrics, args)
        best_eligible, best_gate_reason = is_checkpoint_eligible(epoch, valid_metrics, args)
        if valid_ran and best_eligible and score < best_score:
            best_score = float(score)
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "args": vars(args),
                    "best_epoch": best_epoch,
                    "best_score": best_score,
                    "residual_scale": residual_scale.detach().cpu(),
                    "spectral_mean": spectral_mean.detach().cpu() if spectral_mean is not None else None,
                    "spectral_std": spectral_std.detach().cpu() if spectral_std is not None else None,
                },
                best_path,
            )
        row: dict[str, float | int | str] = {
            "epoch": epoch,
            "score": float(score),
            "best_score": best_score,
            "best_epoch": best_epoch,
            "valid_ran": int(valid_ran),
            "best_eligible": int(best_eligible),
            "best_gate_reason": best_gate_reason,
            "loss_protocol": str(args.loss_protocol),
            "best_score_mode": str(args.best_score_mode),
            "wall_seconds": time.time() - start,
        }
        for k, v in curriculum_metrics.items():
            row[k] = float(v)
        for prefix, metrics in (("train", train_metrics), ("valid", valid_metrics)):
            for k, v in metrics.items():
                row[f"{prefix}_{k}"] = float(v)
        rows.append(row)
        valid_tag = "ran" if valid_ran else "skipped"
        print(
            f"[Epoch {epoch:04d}] score={score:.6e} best={best_score:.6e}@{best_epoch} "
            f"valid={valid_tag} gate={best_gate_reason} "
            f"norm valid x/y/l5x={valid_metrics['norm_x']:.3e}/{valid_metrics['norm_y']:.3e}/{valid_metrics['norm_last5_x']:.3e} "
            f"ratio valid x/y/l5x={valid_metrics['x_ratio']:.3f}/{valid_metrics['y_ratio']:.3f}/{valid_metrics['last5_x_ratio']:.3f} "
            f"full={valid_metrics['full_ratio']:.3f} raw_train_x={train_metrics['x_ratio_raw']:.1f} "
            f"env_x={valid_metrics['envelope_x_error']:.3f}"
        )
        with history_path.open("w", newline="") as f:
            fieldnames = list(rows[0].keys())
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    summary = {
        "temporal_model": args.temporal_model,
        "loss_protocol": args.loss_protocol,
        "best_score_mode": args.best_score_mode,
        "best_start_epoch": int(args.best_start_epoch),
        "use_x_constraint_for_best": bool(args.use_x_constraint_for_best),
        "x_best_constraint_max": float(args.x_best_constraint_max),
        "best_epoch": best_epoch,
        "best_score": best_score,
        "best_checkpoint": str(best_path),
        "history_csv": str(history_path),
        "train_cases": [str(p) for p in train_paths],
        "valid_cases": [str(p) for p in valid_paths],
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[Done]")
    print(f"  best_epoch = {best_epoch}")
    print(f"  best_score = {best_score:.6e}")
    print(f"  history    = {history_path}")


if __name__ == "__main__":
    main()









