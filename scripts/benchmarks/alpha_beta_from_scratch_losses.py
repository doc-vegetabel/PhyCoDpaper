from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


ALPHA_BETA_STAGE0_LOG_METRIC_KEYS: tuple[str, ...] = (
    "alpha_beta_stage0_loss",
    "last5_x_envelope_loss",
    "last5_y_envelope_loss",
    "continuous_last5_x_envelope_loss",
    "continuous_last5_x_envelope_error",
    "continuous_last5_x_envelope_rel_error",
    "continuous_last5_x_envelope_weight_mean",
    "continuous_last5_x_envelope_weight_max",
    "continuous_last5_x_envelope_rel_response_mean",
    "last5_x_envelope_error",
    "last5_y_envelope_error",
    "gap_5_40_x",
    "gap_10_40_x",
    "gap_gt40_x",
    "gap_5_40_y",
    "gap_10_40_y",
    "gap_gt40_y",
    "target_weight_mean_x",
    "target_weight_mean_y",
    "target_case_gain_x",
    "target_case_gain_y",
    "alpha_reg_loss",
    "alpha_amp_loss",
    "alpha_smooth_loss",
    "beta_damp_reg_loss",
    "beta_damp_amp_loss",
    "beta_damp_smooth_loss",
    "beta_damp_small_response_silence_loss",
    "beta_damp_last5_x_action_mean",
    "beta_damp_last5_y_action_mean",
    "beta_damp_last5_xy_action_mean",
    "beta_damp_last5_x_small_response_action",
    "beta_damp_last5_y_small_response_action",
    "beta_damp_last5_xy_small_response_action",
    "beta_damp_last5_x_gate_mean",
    "beta_damp_last5_x_gate_max",
    "beta_damp_last5_x_dose_mean",
    "beta_damp_last5_x_budget_mean",
    "beta_damp_last5_x_eff_action_mean",
    "beta_damp_last5_x_eff_small_response_action",
    "beta_damp_last5_x_eff_medium_response_action",
    "beta_damp_last5_x_eff_large_response_action",
)


def _cfg_float(cfg: Any, name: str, default: float) -> float:
    return float(getattr(cfg, name, default))


def _cfg_float_axis(cfg: Any, name: str, axis: str, default: float) -> float:
    axis_name = f"{name}_{axis}"
    value = getattr(cfg, axis_name, None)
    if value is not None:
        return float(value)
    return _cfg_float(cfg, name, default)


def _cfg_bool(cfg: Any, name: str, default: bool = False) -> bool:
    return bool(getattr(cfg, name, default))


def _zero_like(reference: torch.Tensor) -> torch.Tensor:
    return reference.sum() * 0.0


def _series_mean(state: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    if state.ndim != 2:
        raise ValueError(f"state must have shape [T, D], got {tuple(state.shape)}")
    return state[:, indices].mean(dim=1)


def _smooth_rms(series: torch.Tensor, *, dt: float, window_seconds: float) -> torch.Tensor:
    n = int(series.shape[0])
    if n <= 1:
        return torch.sqrt(series * series + 1.0e-12)
    steps = max(3, int(round(float(window_seconds) / max(float(dt), 1.0e-12))))
    steps = min(steps, n if n % 2 == 1 else max(1, n - 1))
    if steps % 2 == 0:
        steps = max(1, steps - 1)
    if steps <= 1:
        return torch.sqrt(series * series + 1.0e-12)
    pad = steps // 2
    x = series.reshape(1, 1, -1)
    x2 = F.pad(x * x, (pad, pad), mode="replicate")
    avg = F.avg_pool1d(x2, kernel_size=steps, stride=1)
    return torch.sqrt(avg.reshape(-1).clamp_min(1.0e-12))


def _causal_ema_center(series: torch.Tensor, *, dt: float, ema_seconds: float) -> torch.Tensor:
    series = series.reshape(-1)
    if series.numel() <= 1:
        return series - series.detach()
    tau = max(float(ema_seconds), float(dt), 1.0e-12)
    decay = torch.as_tensor(
        float(torch.exp(torch.as_tensor(-float(dt) / tau)).item()),
        dtype=series.dtype,
        device=series.device,
    )
    center = series[0].detach()
    centers = []
    for i in range(series.shape[0]):
        centers.append(center)
        center = decay * center + (1.0 - decay) * series[i].detach()
    return series - torch.stack(centers)


def _time_derivative(series: torch.Tensor, *, dt: float) -> torch.Tensor:
    series = series.reshape(-1)
    if series.numel() <= 1:
        return torch.zeros_like(series)
    out = torch.empty_like(series)
    scale = 1.0 / max(float(dt), 1.0e-12)
    out[0] = (series[1] - series[0]) * scale
    out[1:] = (series[1:] - series[:-1]) * scale
    return out


def _beta_gate_proxy(
    *,
    response_series: torch.Tensor,
    cfg: Any,
    dt: float,
    axis: str,
) -> torch.Tensor:
    """Approximate the deployable beta core gate for diagnostics only."""
    response_series = response_series.reshape(-1)
    if axis != "x":
        return torch.zeros_like(response_series)
    if not _cfg_bool(cfg, "beta_damp_core_turning_gate", False):
        return torch.ones_like(response_series)
    mode = str(getattr(cfg, "beta_damp_core_gate_mode", "turning")).strip().lower()
    if mode not in {"turning", "approach", "high_velocity"}:
        return torch.zeros_like(response_series)

    window = _cfg_float(cfg, "beta_damp_core_turning_window_seconds", 0.24)
    centered = _causal_ema_center(
        response_series,
        dt=dt,
        ema_seconds=_cfg_float(cfg, "beta_damp_core_center_ema_seconds", 1.20),
    )
    centered_env = _smooth_rms(centered, dt=dt, window_seconds=window)
    velocity = _time_derivative(centered, dt=dt)
    velocity_env = _smooth_rms(velocity, dt=dt, window_seconds=window)

    response_ref = _cfg_float(cfg, "beta_damp_core_response_ref_x", 8.0)
    response_temp = max(_cfg_float(cfg, "beta_damp_core_response_temperature", 0.15), 1.0e-6)
    response_gate = torch.sigmoid((centered_env / max(response_ref, 1.0e-12) - 1.0) / response_temp)

    velocity_ref = (
        max(response_ref, 1.0e-12)
        * max(_cfg_float(cfg, "beta_damp_core_velocity_fraction", 0.08), 1.0e-12)
        / max(window, float(dt), 1.0e-12)
    )
    velocity_temp = max(_cfg_float(cfg, "beta_damp_core_velocity_temperature", 0.25), 1.0e-6)
    if mode == "turning":
        velocity_gate = torch.sigmoid((1.0 - velocity_env / velocity_ref) / velocity_temp)
        return torch.clamp(response_gate * velocity_gate, 0.0, 1.0)

    velocity_gate = torch.sigmoid((velocity_env / velocity_ref - 1.0) / velocity_temp)
    gate = response_gate * velocity_gate
    if mode == "approach":
        approach_score = (centered * velocity) / (torch.abs(centered) * torch.abs(velocity) + 1.0e-12)
        approach_temp = max(_cfg_float(cfg, "beta_damp_core_approach_temperature", 0.20), 1.0e-6)
        approach_gate = torch.sigmoid(
            (approach_score - _cfg_float(cfg, "beta_damp_core_approach_margin", 0.15)) / approach_temp
        )
        gate = gate * approach_gate
    return torch.clamp(gate, 0.0, 1.0)


def _positive_beta_value(beta: torch.Tensor, cfg: Any) -> torch.Tensor:
    scale = torch.as_tensor(
        max(_cfg_float(cfg, "beta_damp_positive_scale", 1.0e-12), 1.0e-24),
        dtype=beta.dtype,
        device=beta.device,
    )
    return 0.5 * (beta + torch.sqrt(beta * beta + scale * scale))


def _beta_dose_fraction(beta: torch.Tensor, cfg: Any) -> torch.Tensor:
    positive = _positive_beta_value(beta, cfg)
    temp = torch.as_tensor(
        max(_cfg_float(cfg, "beta_damp_dose_temperature", 2.0e-6), 1.0e-24),
        dtype=beta.dtype,
        device=beta.device,
    )
    return positive / (positive + temp)


def _beta_response_budget_proxy(
    response_env: torch.Tensor,
    cfg: Any,
    *,
    axis: str,
) -> torch.Tensor:
    if not _cfg_bool(cfg, "beta_damp_use_normalized_dose", False):
        return torch.ones_like(response_env)
    on = _cfg_float(cfg, f"beta_damp_response_budget_on_{axis}", 3.0 if axis == "x" else 0.5)
    full = _cfg_float(cfg, f"beta_damp_response_budget_full_{axis}", 20.0 if axis == "x" else 5.0)
    power = max(_cfg_float(cfg, "beta_damp_response_budget_power", 1.5), 1.0e-6)
    budget = torch.clamp((response_env - float(on)) / max(float(full) - float(on), 1.0e-12), 0.0, 1.0)
    return budget ** power


def _beta_effective_action_proxy(
    beta: torch.Tensor,
    response_env: torch.Tensor,
    gate: torch.Tensor,
    cfg: Any,
    *,
    axis: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if _cfg_bool(cfg, "beta_damp_use_normalized_dose", False):
        dose = _beta_dose_fraction(beta, cfg)
        budget = _beta_response_budget_proxy(response_env, cfg, axis=axis)
        max_value = _cfg_float(cfg, f"beta_damp_dose_max_{axis}", 8.0e-5 if axis == "x" else 2.0e-5)
        eff = torch.as_tensor(float(max_value), dtype=beta.dtype, device=beta.device) * dose * budget * gate
        return eff, dose, budget
    dose = _positive_beta_value(beta, cfg)
    budget = torch.ones_like(beta)
    eff = dose * gate
    return eff, dose, budget


def _soft_between(x: torch.Tensor, lo: float, hi: float, temp: float) -> torch.Tensor:
    t = max(float(temp), 1.0e-6)
    return torch.sigmoid((x - float(lo)) / t) * torch.sigmoid((float(hi) - x) / t)


def _weighted_mean(value: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    denom = weight.sum().clamp_min(torch.as_tensor(1.0e-12, dtype=value.dtype, device=value.device))
    return (value * weight).sum() / denom


def _smooth_l1_zero(value: torch.Tensor, beta: float) -> torch.Tensor:
    beta_t = torch.as_tensor(max(float(beta), 1.0e-12), dtype=value.dtype, device=value.device)
    abs_value = torch.abs(value)
    return torch.where(
        abs_value < beta_t,
        0.5 * value * value / beta_t,
        abs_value - 0.5 * beta_t,
    )


def _hard_gap_mean(gap: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if torch.any(mask):
        return gap[mask].mean()
    return _zero_like(gap)


def _envelope_terms(
    *,
    pred: torch.Tensor,
    teacher: torch.Tensor,
    indices: torch.Tensor,
    cfg: Any,
    dt: float,
    axis: str,
) -> dict[str, torch.Tensor]:
    pred_s = _series_mean(pred, indices)
    teacher_s = _series_mean(teacher, indices)
    window = _cfg_float(cfg, "stage0_envelope_window_seconds", 0.48)
    pred_env = _smooth_rms(pred_s, dt=dt, window_seconds=window)
    teacher_env = _smooth_rms(teacher_s, dt=dt, window_seconds=window).detach()

    visible_min = _cfg_float_axis(cfg, "stage0_envelope_visible_min", axis, 5.0)
    medium_min = _cfg_float_axis(cfg, "stage0_envelope_medium_min", axis, 10.0)
    medium_max = _cfg_float_axis(cfg, "stage0_envelope_medium_max", axis, 40.0)
    large_min = _cfg_float_axis(cfg, "stage0_envelope_large_min", axis, 40.0)
    temp = _cfg_float(cfg, "stage0_envelope_bucket_temperature", 1.0)
    rel_floor = _cfg_float_axis(cfg, "stage0_envelope_relative_floor", axis, 1.0)
    gap_ref = _cfg_float_axis(cfg, "stage0_envelope_target_gap_ref", axis, 0.45)
    gap_temp = _cfg_float_axis(cfg, "stage0_envelope_target_gap_temperature", axis, 0.25)

    visible = torch.sigmoid((teacher_env - visible_min) / max(temp, 1.0e-6))
    medium = _soft_between(teacher_env, medium_min, medium_max, temp)
    large = torch.sigmoid((teacher_env - large_min) / max(temp, 1.0e-6))
    weight = visible * (1.0 + _cfg_float(cfg, "stage0_medium_envelope_extra_weight", 2.0) * medium)
    weight = weight + _cfg_float(cfg, "stage0_large_envelope_extra_weight", 1.0) * large

    rel_error = (pred_env - teacher_env) / teacher_env.clamp_min(rel_floor)
    abs_gap = torch.abs(pred_env - teacher_env)
    target_gate = torch.sigmoid((abs_gap.detach() - gap_ref) / max(gap_temp, 1.0e-6))
    target_weight = visible.detach() * target_gate
    target_weight = target_weight * (
        1.0
        + _cfg_float(cfg, "stage0_medium_target_envelope_extra_weight", 4.0) * medium.detach()
        + _cfg_float(cfg, "stage0_large_target_envelope_extra_weight", 1.5) * large.detach()
    )
    weight = weight + _cfg_float(cfg, "stage0_target_envelope_extra_weight", 0.0) * target_weight
    case_target_strength = torch.max(target_weight).clamp(max=1.0) if target_weight.numel() > 0 else _zero_like(abs_gap)
    case_gain = 1.0 + _cfg_float(cfg, "stage0_target_case_extra_weight", 0.0) * case_target_strength
    loss = _weighted_mean(F.smooth_l1_loss(rel_error, torch.zeros_like(rel_error), reduction="none"), weight) * case_gain
    error = _weighted_mean(abs_gap, visible.detach())

    mask_5_40 = (teacher_env >= visible_min) & (teacher_env < medium_max)
    mask_10_40 = (teacher_env >= medium_min) & (teacher_env < medium_max)
    mask_gt40 = teacher_env >= large_min
    return {
        f"last5_{axis}_envelope_loss": loss,
        f"last5_{axis}_envelope_error": error.detach(),
        f"gap_5_40_{axis}": _hard_gap_mean(abs_gap.detach(), mask_5_40),
        f"gap_10_40_{axis}": _hard_gap_mean(abs_gap.detach(), mask_10_40),
        f"gap_gt40_{axis}": _hard_gap_mean(abs_gap.detach(), mask_gt40),
        f"target_weight_mean_{axis}": torch.mean(target_weight.detach()) if target_weight.numel() > 0 else _zero_like(abs_gap),
        f"target_case_gain_{axis}": case_gain.detach(),
        f"teacher_env_{axis}": teacher_env,
    }


def _continuous_envelope_field_terms(
    *,
    pred: torch.Tensor,
    teacher: torch.Tensor,
    indices: torch.Tensor,
    cfg: Any,
    dt: float,
    axis: str,
) -> dict[str, torch.Tensor]:
    if axis != "x":
        raise ValueError("continuous envelope field v1 is implemented for last5_x only")

    pred_s = _series_mean(pred, indices)
    teacher_s = _series_mean(teacher, indices)
    pred_c = pred_s - torch.mean(pred_s)
    teacher_c = teacher_s - torch.mean(teacher_s)

    window = _cfg_float(cfg, "continuous_envelope_window_seconds", 0.64)
    pred_env = _smooth_rms(pred_c, dt=dt, window_seconds=window)
    teacher_env = _smooth_rms(teacher_c, dt=dt, window_seconds=window).detach()

    scale_floor = max(_cfg_float(cfg, "continuous_envelope_scale_floor_x", 1.0), 1.0e-12)
    teacher_scale = torch.mean(torch.abs(teacher_c)).detach().clamp_min(
        torch.as_tensor(scale_floor, dtype=teacher_env.dtype, device=teacher_env.device)
    )
    rel_response = teacher_env / teacher_scale

    r0 = _cfg_float(cfg, "continuous_envelope_response_r0", 1.25)
    temp = max(_cfg_float(cfg, "continuous_envelope_response_temperature", 0.30), 1.0e-6)
    soft_high_response = torch.sigmoid((rel_response - float(r0)) / temp).detach()
    max_weight = max(_cfg_float(cfg, "continuous_envelope_weight_max", 3.0), 1.0)
    weight = 1.0 + (float(max_weight) - 1.0) * soft_high_response

    rel_error = (pred_env - teacher_env) / teacher_scale
    loss = _weighted_mean(
        _smooth_l1_zero(rel_error, _cfg_float(cfg, "continuous_envelope_huber_delta", 0.20)),
        weight,
    )
    abs_gap = torch.abs(pred_env - teacher_env)
    error = _weighted_mean(abs_gap, weight.detach())
    rel_error_abs = _weighted_mean(torch.abs(rel_error).detach(), weight.detach())

    return {
        "continuous_last5_x_envelope_loss": loss,
        "continuous_last5_x_envelope_error": error.detach(),
        "continuous_last5_x_envelope_rel_error": rel_error_abs.detach(),
        "continuous_last5_x_envelope_weight_mean": torch.mean(weight.detach()),
        "continuous_last5_x_envelope_weight_max": torch.max(weight.detach()),
        "continuous_last5_x_envelope_rel_response_mean": torch.mean(rel_response.detach()),
    }


def _theta_param(theta: torch.Tensor, registry: Any, name: str) -> torch.Tensor:
    if registry is None:
        return theta.detach().sum(dim=-1) * 0.0
    slices = getattr(registry, "slices", {})
    if callable(slices):
        slices = slices()
    if name not in slices:
        return theta.detach().sum(dim=-1) * 0.0
    values = theta[..., slices[name]]
    if values.shape[-1] == 1:
        values = values[..., 0]
    else:
        values = values.mean(dim=-1)
    if values.ndim == 2:
        values = values[0]
    return values


def _param_group_terms(
    *,
    theta: torch.Tensor,
    registry: Any,
    names: tuple[str, ...],
    scale: float,
    reference: torch.Tensor,
) -> dict[str, torch.Tensor]:
    if registry is None:
        zero = _zero_like(reference)
        return {"amp": zero, "smooth": zero}

    slices = getattr(registry, "slices", {})
    if callable(slices):
        slices = slices()
    active = [name for name in names if name in slices]
    if not active:
        zero = _zero_like(reference)
        return {"amp": zero, "smooth": zero}

    values = []
    for name in active:
        v = _theta_param(theta, registry, name).to(dtype=reference.dtype, device=reference.device)
        if v.ndim != 1:
            v = v.reshape(-1)
        values.append(v)
    stacked = torch.stack(values, dim=-1)
    scale_t = torch.as_tensor(max(float(scale), 1.0e-12), dtype=stacked.dtype, device=stacked.device)
    normalized = stacked / scale_t
    amp = torch.mean(normalized * normalized)
    if normalized.shape[0] > 1:
        diff = normalized[1:] - normalized[:-1]
        smooth = torch.mean(diff * diff)
    else:
        smooth = _zero_like(reference)
    return {"amp": amp, "smooth": smooth}


def _beta_terms(
    *,
    theta: torch.Tensor,
    registry: Any,
    static_env: torch.Tensor,
    cfg: Any,
    name: str,
    response_series: torch.Tensor | None = None,
    response_env: torch.Tensor | None = None,
    dt: float = 0.01,
) -> dict[str, torch.Tensor]:
    beta = _theta_param(theta, registry, name).to(dtype=static_env.dtype, device=static_env.device)
    if beta.ndim != 1:
        beta = beta.reshape(-1)
    if beta.shape[0] != static_env.shape[0]:
        n = min(int(beta.shape[0]), int(static_env.shape[0]))
        beta = beta[:n]
        static_env = static_env[:n]

    scale = _cfg_float(cfg, "stage0_beta_reg_scale", 1.0e-5)
    scale_t = torch.as_tensor(max(scale, 1.0e-12), dtype=beta.dtype, device=beta.device)
    beta_n = beta / scale_t
    amp = torch.mean(beta_n * beta_n) if beta.numel() > 0 else _zero_like(static_env)
    if beta.numel() > 1:
        db = beta_n[1:] - beta_n[:-1]
        smooth = torch.mean(db * db)
    else:
        smooth = _zero_like(static_env)

    ref = _cfg_float(cfg, "stage0_beta_silence_response_ref", 5.0)
    temp = _cfg_float(cfg, "stage0_beta_silence_temperature", 1.0)
    small_w = torch.sigmoid((float(ref) - static_env.detach()) / max(float(temp), 1.0e-6))
    silence = _weighted_mean(beta_n * beta_n, small_w)
    small_action = _weighted_mean(torch.abs(beta).detach(), small_w.detach())
    action = torch.mean(torch.abs(beta)).detach() if beta.numel() > 0 else _zero_like(static_env)

    if name.endswith("_xy"):
        suffix = "xy"
    elif name.endswith("_x"):
        suffix = "x"
    else:
        suffix = "y"

    gate_mean = _zero_like(static_env)
    gate_max = _zero_like(static_env)
    dose_mean = _zero_like(static_env)
    budget_mean = _zero_like(static_env)
    eff_action = _zero_like(static_env)
    eff_small = _zero_like(static_env)
    eff_medium = _zero_like(static_env)
    eff_large = _zero_like(static_env)
    if suffix == "x" and response_series is not None and response_env is not None and beta.numel() > 0:
        response_series = response_series.to(dtype=beta.dtype, device=beta.device).reshape(-1)
        response_env = response_env.to(dtype=beta.dtype, device=beta.device).reshape(-1)
        n = min(int(beta.shape[0]), int(response_series.shape[0]), int(response_env.shape[0]))
        if n > 0:
            beta_d = beta[:n].detach()
            env_d = response_env[:n].detach()
            gate = _beta_gate_proxy(
                response_series=response_series[:n].detach(),
                cfg=cfg,
                dt=float(dt),
                axis=suffix,
            ).detach()[:n]
            eff, dose, budget = _beta_effective_action_proxy(beta_d, env_d, gate, cfg, axis=suffix)
            gate_mean = torch.mean(gate)
            gate_max = torch.max(gate)
            dose_mean = torch.mean(dose)
            budget_mean = torch.mean(budget)
            eff_action = torch.mean(eff)
            small_w_diag = torch.sigmoid((float(ref) - env_d) / max(float(temp), 1.0e-6))
            bucket_temp = max(_cfg_float(cfg, "stage0_envelope_bucket_temperature", 1.0), 1.0e-6)
            medium_w = _soft_between(
                env_d,
                _cfg_float(cfg, "stage0_envelope_medium_min", 10.0),
                _cfg_float(cfg, "stage0_envelope_medium_max", 40.0),
                bucket_temp,
            )
            large_w = torch.sigmoid(
                (env_d - _cfg_float(cfg, "stage0_envelope_large_min", 40.0)) / bucket_temp
            )
            eff_small = _weighted_mean(eff, small_w_diag)
            eff_medium = _weighted_mean(eff, medium_w)
            eff_large = _weighted_mean(eff, large_w)
    return {
        f"beta_damp_last5_{suffix}_amp_loss": amp,
        f"beta_damp_last5_{suffix}_smooth_loss": smooth,
        f"beta_damp_last5_{suffix}_silence_loss": silence,
        f"beta_damp_last5_{suffix}_action_mean": action,
        f"beta_damp_last5_{suffix}_small_response_action": small_action,
        f"beta_damp_last5_{suffix}_gate_mean": gate_mean,
        f"beta_damp_last5_{suffix}_gate_max": gate_max,
        f"beta_damp_last5_{suffix}_dose_mean": dose_mean,
        f"beta_damp_last5_{suffix}_budget_mean": budget_mean,
        f"beta_damp_last5_{suffix}_eff_action_mean": eff_action,
        f"beta_damp_last5_{suffix}_eff_small_response_action": eff_small,
        f"beta_damp_last5_{suffix}_eff_medium_response_action": eff_medium,
        f"beta_damp_last5_{suffix}_eff_large_response_action": eff_large,
    }


def compute_alpha_beta_stage0_loss(
    *,
    pred: torch.Tensor,
    teacher: torch.Tensor,
    static: torch.Tensor,
    theta: torch.Tensor,
    registry: Any,
    cfg: Any,
    last5_x_idx: torch.Tensor,
    last5_y_idx: torch.Tensor,
    dt: float,
) -> dict[str, torch.Tensor]:
    """Stage-0 Alpha+Beta objective terms independent from legacy beta experiments."""
    reference = pred
    zeros = {k: _zero_like(reference) for k in ALPHA_BETA_STAGE0_LOG_METRIC_KEYS}
    if not _cfg_bool(cfg, "use_alpha_beta_stage0_loss", False):
        return zeros

    teacher = teacher.to(device=pred.device, dtype=pred.dtype)
    static = static.to(device=pred.device, dtype=pred.dtype)
    last5_x_idx = last5_x_idx.to(device=pred.device)
    last5_y_idx = last5_y_idx.to(device=pred.device)

    x_env = _envelope_terms(pred=pred, teacher=teacher, indices=last5_x_idx, cfg=cfg, dt=dt, axis="x")
    y_env = _envelope_terms(pred=pred, teacher=teacher, indices=last5_y_idx, cfg=cfg, dt=dt, axis="y")
    continuous_x_env = (
        _continuous_envelope_field_terms(
            pred=pred,
            teacher=teacher,
            indices=last5_x_idx,
            cfg=cfg,
            dt=dt,
            axis="x",
        )
        if _cfg_bool(cfg, "use_continuous_envelope_field_loss", False)
        else {
            "continuous_last5_x_envelope_loss": _zero_like(pred),
            "continuous_last5_x_envelope_error": _zero_like(pred),
            "continuous_last5_x_envelope_rel_error": _zero_like(pred),
            "continuous_last5_x_envelope_weight_mean": _zero_like(pred),
            "continuous_last5_x_envelope_weight_max": _zero_like(pred),
            "continuous_last5_x_envelope_rel_response_mean": _zero_like(pred),
        }
    )
    pred_last5_x = _series_mean(pred, last5_x_idx)
    pred_last5_y = _series_mean(pred, last5_y_idx)
    pred_x_env = _smooth_rms(
        pred_last5_x,
        dt=dt,
        window_seconds=_cfg_float(cfg, "stage0_envelope_window_seconds", 0.48),
    )
    pred_y_env = _smooth_rms(
        pred_last5_y,
        dt=dt,
        window_seconds=_cfg_float(cfg, "stage0_envelope_window_seconds", 0.48),
    )
    static_x_env = _smooth_rms(_series_mean(static, last5_x_idx), dt=dt, window_seconds=_cfg_float(cfg, "stage0_envelope_window_seconds", 0.48))
    static_y_env = _smooth_rms(_series_mean(static, last5_y_idx), dt=dt, window_seconds=_cfg_float(cfg, "stage0_envelope_window_seconds", 0.48))

    beta_x = _beta_terms(
        theta=theta,
        registry=registry,
        static_env=static_x_env,
        cfg=cfg,
        name="beta_damp_last5_x",
        response_series=pred_last5_x,
        response_env=pred_x_env,
        dt=dt,
    )
    beta_y = _beta_terms(
        theta=theta,
        registry=registry,
        static_env=static_y_env,
        cfg=cfg,
        name="beta_damp_last5_y",
        response_series=pred_last5_y,
        response_env=pred_y_env,
        dt=dt,
    )
    static_xy_env = torch.maximum(static_x_env, static_y_env)
    beta_xy = _beta_terms(theta=theta, registry=registry, static_env=static_xy_env, cfg=cfg, name="beta_damp_last5_xy")

    beta_amp = (
        beta_x["beta_damp_last5_x_amp_loss"]
        + beta_y["beta_damp_last5_y_amp_loss"]
        + beta_xy["beta_damp_last5_xy_amp_loss"]
    )
    beta_smooth = (
        beta_x["beta_damp_last5_x_smooth_loss"]
        + beta_y["beta_damp_last5_y_smooth_loss"]
        + beta_xy["beta_damp_last5_xy_smooth_loss"]
    )
    beta_silence = (
        beta_x["beta_damp_last5_x_silence_loss"]
        + beta_y["beta_damp_last5_y_silence_loss"]
        + beta_xy["beta_damp_last5_xy_silence_loss"]
    )
    beta_reg = (
        _cfg_float(cfg, "w_stage0_beta_damp_amp", 0.0) * beta_amp
        + _cfg_float(cfg, "w_stage0_beta_damp_smooth", 0.0) * beta_smooth
        + _cfg_float(cfg, "w_stage0_beta_damp_small_response_silence", 0.0) * beta_silence
    )
    alpha_terms = _param_group_terms(
        theta=theta,
        registry=registry,
        names=("alpha_x", "alpha_y", "alpha_xy"),
        scale=_cfg_float(cfg, "stage0_alpha_reg_scale", 1.0),
        reference=pred,
    )
    alpha_amp = alpha_terms["amp"]
    alpha_smooth = alpha_terms["smooth"]
    alpha_reg = (
        _cfg_float(cfg, "w_stage0_alpha_amp", 0.0) * alpha_amp
        + _cfg_float(cfg, "w_stage0_alpha_smooth", 0.0) * alpha_smooth
    )
    total = (
        _cfg_float(cfg, "w_stage0_last5_x_envelope", 0.0) * x_env["last5_x_envelope_loss"]
        + _cfg_float(cfg, "w_stage0_last5_y_envelope", 0.0) * y_env["last5_y_envelope_loss"]
        + _cfg_float(cfg, "w_continuous_last5_x_envelope", 0.0)
        * continuous_x_env["continuous_last5_x_envelope_loss"]
        + alpha_reg
        + beta_reg
    )

    out = dict(zeros)
    out.update(
        {
            "alpha_beta_stage0_loss": total,
            "last5_x_envelope_loss": x_env["last5_x_envelope_loss"],
            "last5_y_envelope_loss": y_env["last5_y_envelope_loss"],
            **continuous_x_env,
            "last5_x_envelope_error": x_env["last5_x_envelope_error"],
            "last5_y_envelope_error": y_env["last5_y_envelope_error"],
            "gap_5_40_x": x_env["gap_5_40_x"],
            "gap_10_40_x": x_env["gap_10_40_x"],
            "gap_gt40_x": x_env["gap_gt40_x"],
            "gap_5_40_y": y_env["gap_5_40_y"],
            "gap_10_40_y": y_env["gap_10_40_y"],
            "gap_gt40_y": y_env["gap_gt40_y"],
            "target_weight_mean_x": x_env["target_weight_mean_x"],
            "target_weight_mean_y": y_env["target_weight_mean_y"],
            "target_case_gain_x": x_env["target_case_gain_x"],
            "target_case_gain_y": y_env["target_case_gain_y"],
            "alpha_reg_loss": alpha_reg,
            "alpha_amp_loss": alpha_amp.detach(),
            "alpha_smooth_loss": alpha_smooth.detach(),
            "beta_damp_reg_loss": beta_reg,
            "beta_damp_amp_loss": beta_amp.detach(),
            "beta_damp_smooth_loss": beta_smooth.detach(),
            "beta_damp_small_response_silence_loss": beta_silence,
            "beta_damp_last5_x_action_mean": beta_x["beta_damp_last5_x_action_mean"],
            "beta_damp_last5_y_action_mean": beta_y["beta_damp_last5_y_action_mean"],
            "beta_damp_last5_xy_action_mean": beta_xy["beta_damp_last5_xy_action_mean"],
            "beta_damp_last5_x_small_response_action": beta_x["beta_damp_last5_x_small_response_action"],
            "beta_damp_last5_y_small_response_action": beta_y["beta_damp_last5_y_small_response_action"],
            "beta_damp_last5_xy_small_response_action": beta_xy["beta_damp_last5_xy_small_response_action"],
            "beta_damp_last5_x_gate_mean": beta_x["beta_damp_last5_x_gate_mean"],
            "beta_damp_last5_x_gate_max": beta_x["beta_damp_last5_x_gate_max"],
            "beta_damp_last5_x_dose_mean": beta_x["beta_damp_last5_x_dose_mean"],
            "beta_damp_last5_x_budget_mean": beta_x["beta_damp_last5_x_budget_mean"],
            "beta_damp_last5_x_eff_action_mean": beta_x["beta_damp_last5_x_eff_action_mean"],
            "beta_damp_last5_x_eff_small_response_action": beta_x["beta_damp_last5_x_eff_small_response_action"],
            "beta_damp_last5_x_eff_medium_response_action": beta_x["beta_damp_last5_x_eff_medium_response_action"],
            "beta_damp_last5_x_eff_large_response_action": beta_x["beta_damp_last5_x_eff_large_response_action"],
        }
    )
    return out
