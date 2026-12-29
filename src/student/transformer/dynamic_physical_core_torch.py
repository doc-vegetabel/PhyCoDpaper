from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn as nn


@dataclass
class DynamicPhysicalCoreConfig:
    """Dynamic physical core configuration.

        alpha_x  -> K_x_template
        alpha_xy -> K_xy_template

MCK / Newmark"""

    dt: float = 0.01
    gamma: float = 0.5
    beta: float = 0.25
    dtype: torch.dtype = torch.float64
    linear_solve_mode: str = "solve"
    symmetrize_k_eff: bool = True
    precompute_newmark_matrices: bool = False
    beta_force_scale: float = 1.0
    beta_force_gate_ref_x: float = 0.0
    beta_force_gate_ref_y: float = 0.0
    beta_force_gate_power: float = 2.0
    beta_force_gate_max: float = 1.0
    beta_force_gate_profile: str = "last5"
    beta_geo_stiffness_scale: float = 1.0
    beta_geo_ref_x: float = 8.0
    beta_geo_ref_y: float = 1.0
    beta_geo_power: float = 3.0
    beta_geo_max: float = 1.0
    beta_geo_sign_mode: str = "positive"
    beta_damp_positive_scale: float = 1.0e-6
    beta_damp_core_turning_gate: bool = False
    beta_damp_core_response_ref_x: float = 8.0
    beta_damp_core_response_ref_y: float = 1.0
    beta_damp_core_response_temperature: float = 0.15
    beta_damp_core_turning_window_seconds: float = 0.24
    beta_damp_core_velocity_fraction: float = 0.08
    beta_damp_core_velocity_temperature: float = 0.25
    beta_damp_core_gate_mode: str = "turning"
    beta_damp_core_approach_margin: float = 0.15
    beta_damp_core_approach_temperature: float = 0.20
    beta_damp_core_center_ema_seconds: float = 1.20
    beta_damp_core_gate_detach: bool = True
    beta_damp_use_normalized_dose: bool = False
    beta_damp_dose_max_x: float = 8.0e-5
    beta_damp_dose_max_y: float = 2.0e-5
    beta_damp_dose_temperature: float = 2.0e-6
    beta_damp_response_budget_on_x: float = 3.0
    beta_damp_response_budget_full_x: float = 20.0
    beta_damp_response_budget_on_y: float = 0.5
    beta_damp_response_budget_full_y: float = 5.0
    beta_damp_response_budget_power: float = 1.5
    beta_freq_slow_response_gate: bool = False
    beta_freq_slow_response_ref_x: float = 25.0
    beta_freq_slow_response_temperature: float = 0.15
    beta_freq_slow_response_profile: str = "last5"


class DynamicPhysicalCoreTorch(nn.Module):
    """Full-order dynamic physical core.

        alpha_x:
            theta slice shape = (1,)
            template shape    = (D, D)
            K contribution    = alpha_x * K_x_template

        alpha_xy:
            theta slice shape = (1,)
            template shape    = (D, D)
            K contribution    = alpha_xy * K_xy_template"""

    PARAM_TO_STIFFNESS_TEMPLATE = {
        "alpha_x": "K_x_template",
        "alpha_y": "K_y_template",
        "alpha_xy": "K_xy_template",
        "beta_freq_slow_x": "K_x_template",
        "beta_phase_slow_x": "K_x_template",
    }
    PARAM_TO_GEOMETRIC_FORCE_TEMPLATE = {
        "beta_geo_x": ("K_geo_x_template", "x", "last5"),
        "beta_geo_y": ("K_geo_y_template", "y", "last5"),
        "beta_geo_tip_x": ("K_tip_x_template", "x", "tip"),
        "beta_geo_tip_y": ("K_tip_y_template", "y", "tip"),
    }
    PARAM_TO_FORCE_MAP = {
        "beta_force_x": ("x", "x", "uniform"),
        "beta_force_y": ("y", "y", "uniform"),
        "beta_force_xy": ("x", "y", "uniform"),
        "beta_force_yx": ("y", "x", "uniform"),
        "beta_force_tip_x": ("x", "x", "tip"),
        "beta_force_tip_y": ("y", "y", "tip"),
        "beta_force_last5_x": ("x", "x", "last5"),
        "beta_force_last5_y": ("y", "y", "last5"),
        "beta_force_tail10_x": ("x", "x", "tail10"),
        "beta_force_tail10_y": ("y", "y", "tail10"),
        "beta_force_midtail_x": ("x", "x", "midtail"),
        "beta_force_midtail_y": ("y", "y", "midtail"),
        "beta_force_tail_quad_x": ("x", "x", "tail_quad"),
        "beta_force_tail_quad_y": ("y", "y", "tail_quad"),
    }
    PARAM_TO_DAMPING_GATE = {
        "beta_damp_tip_x": ("x", "tip"),
        "beta_damp_last5_x": ("x", "last5"),
        "beta_damp_tip_y": ("y", "tip"),
        "beta_damp_last5_y": ("y", "last5"),
        "beta_damp_last5_xy": ("x", "last5"),
    }
    PARAM_TO_TEMPLATE = PARAM_TO_STIFFNESS_TEMPLATE

    def __init__(
        self,
        *,
        M0: np.ndarray | torch.Tensor,
        K0: np.ndarray | torch.Tensor,
        C0: np.ndarray | torch.Tensor,
        stiffness_templates: dict[str, np.ndarray | torch.Tensor],
        registry: Any,
        config: Optional[DynamicPhysicalCoreConfig] = None,
    ) -> None:
        super().__init__()

        self.config = config if config is not None else DynamicPhysicalCoreConfig()
        self.registry = registry
        self.dtype = self.config.dtype
        self._newmark_constants_cache = self._compute_newmark_constants()
        self._dt = float(self.config.dt)
        self._gamma = float(self.config.gamma)
        self._beta_force_scale = float(getattr(self.config, "beta_force_scale", 1.0))
        if not np.isfinite(self._beta_force_scale) or self._beta_force_scale < 0.0:
            raise ValueError(
                f"beta_force_scale must be finite and non-negative, got {self._beta_force_scale}."
            )
        self._beta_force_gate_ref_x = float(getattr(self.config, "beta_force_gate_ref_x", 0.0))
        self._beta_force_gate_ref_y = float(getattr(self.config, "beta_force_gate_ref_y", 0.0))
        self._beta_force_gate_power = float(getattr(self.config, "beta_force_gate_power", 2.0))
        self._beta_force_gate_max = float(getattr(self.config, "beta_force_gate_max", 1.0))
        self._beta_force_gate_profile = str(getattr(self.config, "beta_force_gate_profile", "last5"))
        for name, value in {
            "beta_force_gate_ref_x": self._beta_force_gate_ref_x,
            "beta_force_gate_ref_y": self._beta_force_gate_ref_y,
        }.items():
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative, got {value}.")
        for name, value in {
            "beta_force_gate_power": self._beta_force_gate_power,
            "beta_force_gate_max": self._beta_force_gate_max,
        }.items():
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive, got {value}.")
        if self._beta_force_gate_profile not in {"last5", "tip", "full"}:
            raise ValueError(
                "beta_force_gate_profile must be one of 'last5', 'tip', or 'full', "
                f"got {self._beta_force_gate_profile!r}."
            )
        self._beta_geo_stiffness_scale = float(getattr(self.config, "beta_geo_stiffness_scale", 1.0))
        # Backward-compatible fallbacks accept old train_config keys, but new
        # runs expose only the simpler ref/power/max/sign_mode controls.
        self._beta_geo_ref_x = float(
            getattr(self.config, "beta_geo_ref_x", getattr(self.config, "beta_geo_gate_ref_x", 8.0))
        )
        self._beta_geo_ref_y = float(
            getattr(self.config, "beta_geo_ref_y", getattr(self.config, "beta_geo_gate_ref_y", 1.0))
        )
        self._beta_geo_power = float(
            getattr(self.config, "beta_geo_power", getattr(self.config, "beta_geo_gate_power", 3.0))
        )
        self._beta_geo_max = float(
            getattr(self.config, "beta_geo_max", getattr(self.config, "beta_geo_gate_max", 1.0))
        )
        self._beta_geo_sign_mode = str(getattr(self.config, "beta_geo_sign_mode", "positive")).strip().lower()
        self._beta_geo_normalize_eps = 1.0e-12
        self._beta_geo_softplus_scale = 1.0e-3
        self._beta_damp_positive_scale = float(getattr(self.config, "beta_damp_positive_scale", 1.0e-6))
        self._beta_damp_core_turning_gate = bool(getattr(self.config, "beta_damp_core_turning_gate", False))
        self._beta_damp_core_response_ref_x = float(getattr(self.config, "beta_damp_core_response_ref_x", 8.0))
        self._beta_damp_core_response_ref_y = float(getattr(self.config, "beta_damp_core_response_ref_y", 1.0))
        self._beta_damp_core_response_temperature = float(
            getattr(self.config, "beta_damp_core_response_temperature", 0.15)
        )
        self._beta_damp_core_turning_window_seconds = float(
            getattr(self.config, "beta_damp_core_turning_window_seconds", 0.24)
        )
        self._beta_damp_core_velocity_fraction = float(
            getattr(self.config, "beta_damp_core_velocity_fraction", 0.08)
        )
        self._beta_damp_core_velocity_temperature = float(
            getattr(self.config, "beta_damp_core_velocity_temperature", 0.25)
        )
        self._beta_damp_core_gate_mode = str(
            getattr(self.config, "beta_damp_core_gate_mode", "turning")
        ).strip().lower()
        self._beta_damp_core_approach_margin = float(
            getattr(self.config, "beta_damp_core_approach_margin", 0.15)
        )
        self._beta_damp_core_approach_temperature = float(
            getattr(self.config, "beta_damp_core_approach_temperature", 0.20)
        )
        self._beta_damp_core_center_ema_seconds = float(
            getattr(self.config, "beta_damp_core_center_ema_seconds", 1.20)
        )
        self._beta_damp_core_gate_detach = bool(getattr(self.config, "beta_damp_core_gate_detach", True))
        self._beta_damp_use_normalized_dose = bool(getattr(self.config, "beta_damp_use_normalized_dose", False))
        self._beta_damp_dose_max_x = float(getattr(self.config, "beta_damp_dose_max_x", 8.0e-5))
        self._beta_damp_dose_max_y = float(getattr(self.config, "beta_damp_dose_max_y", 2.0e-5))
        self._beta_damp_dose_temperature = float(getattr(self.config, "beta_damp_dose_temperature", 2.0e-6))
        self._beta_damp_response_budget_on_x = float(getattr(self.config, "beta_damp_response_budget_on_x", 3.0))
        self._beta_damp_response_budget_full_x = float(
            getattr(self.config, "beta_damp_response_budget_full_x", 20.0)
        )
        self._beta_damp_response_budget_on_y = float(getattr(self.config, "beta_damp_response_budget_on_y", 0.5))
        self._beta_damp_response_budget_full_y = float(
            getattr(self.config, "beta_damp_response_budget_full_y", 5.0)
        )
        self._beta_damp_response_budget_power = float(getattr(self.config, "beta_damp_response_budget_power", 1.5))
        self._beta_freq_slow_response_gate = bool(getattr(self.config, "beta_freq_slow_response_gate", False))
        self._beta_freq_slow_response_ref_x = float(getattr(self.config, "beta_freq_slow_response_ref_x", 25.0))
        self._beta_freq_slow_response_temperature = float(
            getattr(self.config, "beta_freq_slow_response_temperature", 0.15)
        )
        self._beta_freq_slow_response_profile = str(
            getattr(self.config, "beta_freq_slow_response_profile", "last5")
        )
        if not np.isfinite(self._beta_geo_stiffness_scale) or self._beta_geo_stiffness_scale < 0.0:
            raise ValueError(
                "beta_geo_stiffness_scale must be finite and non-negative, "
                f"got {self._beta_geo_stiffness_scale}."
            )
        for name, value in {
            "beta_geo_ref_x": self._beta_geo_ref_x,
            "beta_geo_ref_y": self._beta_geo_ref_y,
            "beta_geo_power": self._beta_geo_power,
            "beta_geo_max": self._beta_geo_max,
        }.items():
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive, got {value}.")
        if self._beta_geo_sign_mode not in {"positive", "negative", "signed"}:
            raise ValueError(
                "beta_geo_sign_mode must be one of 'positive', 'negative', or 'signed', "
                f"got {self._beta_geo_sign_mode!r}."
            )
        if not np.isfinite(self._beta_damp_positive_scale) or self._beta_damp_positive_scale <= 0.0:
            raise ValueError(
                "beta_damp_positive_scale must be finite and positive, "
                f"got {self._beta_damp_positive_scale}."
            )
        for name, value in {
            "beta_damp_core_response_ref_x": self._beta_damp_core_response_ref_x,
            "beta_damp_core_response_ref_y": self._beta_damp_core_response_ref_y,
            "beta_damp_core_response_temperature": self._beta_damp_core_response_temperature,
            "beta_damp_core_turning_window_seconds": self._beta_damp_core_turning_window_seconds,
            "beta_damp_core_velocity_fraction": self._beta_damp_core_velocity_fraction,
            "beta_damp_core_velocity_temperature": self._beta_damp_core_velocity_temperature,
            "beta_damp_core_approach_temperature": self._beta_damp_core_approach_temperature,
            "beta_damp_core_center_ema_seconds": self._beta_damp_core_center_ema_seconds,
            "beta_damp_dose_temperature": self._beta_damp_dose_temperature,
            "beta_damp_response_budget_power": self._beta_damp_response_budget_power,
            "beta_freq_slow_response_ref_x": self._beta_freq_slow_response_ref_x,
            "beta_freq_slow_response_temperature": self._beta_freq_slow_response_temperature,
        }.items():
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive, got {value}.")
        for name, value in {
            "beta_damp_dose_max_x": self._beta_damp_dose_max_x,
            "beta_damp_dose_max_y": self._beta_damp_dose_max_y,
            "beta_damp_response_budget_on_x": self._beta_damp_response_budget_on_x,
            "beta_damp_response_budget_on_y": self._beta_damp_response_budget_on_y,
        }.items():
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative, got {value}.")
        for low_name, high_name, low_value, high_value in (
            (
                "beta_damp_response_budget_on_x",
                "beta_damp_response_budget_full_x",
                self._beta_damp_response_budget_on_x,
                self._beta_damp_response_budget_full_x,
            ),
            (
                "beta_damp_response_budget_on_y",
                "beta_damp_response_budget_full_y",
                self._beta_damp_response_budget_on_y,
                self._beta_damp_response_budget_full_y,
            ),
        ):
            if not np.isfinite(high_value) or high_value <= low_value:
                raise ValueError(
                    f"{high_name} must be finite and greater than {low_name}; "
                    f"got {high_value} <= {low_value}."
                )
        if not np.isfinite(self._beta_damp_core_approach_margin):
            raise ValueError(
                "beta_damp_core_approach_margin must be finite, "
                f"got {self._beta_damp_core_approach_margin}."
            )
        if self._beta_damp_core_gate_mode not in {"turning", "approach", "high_velocity"}:
            raise ValueError(
                "beta_damp_core_gate_mode must be one of 'turning', 'approach', or 'high_velocity', "
                f"got {self._beta_damp_core_gate_mode!r}."
            )
        if self._beta_freq_slow_response_profile not in {"last5", "tip", "full"}:
            raise ValueError(
                "beta_freq_slow_response_profile must be one of 'last5', 'tip', or 'full', "
                f"got {self._beta_freq_slow_response_profile!r}."
            )

        M0_t = self._as_matrix_tensor(M0, "M0")
        K0_t = self._as_matrix_tensor(K0, "K0")
        C0_t = self._as_matrix_tensor(C0, "C0")

        if M0_t.shape != K0_t.shape or K0_t.shape != C0_t.shape:
            raise ValueError(
                f"M0/K0/C0 shape mismatch: "
                f"M0={tuple(M0_t.shape)}, K0={tuple(K0_t.shape)}, C0={tuple(C0_t.shape)}"
            )

        self.n_dofs = int(M0_t.shape[0])
        self.register_buffer("M0", M0_t)
        self.register_buffer("K0", K0_t)
        self.register_buffer("C0", C0_t)

        unsupported: list[str] = []
        for name in self.registry.names:
            spec = self.registry.get_spec(name)
            if spec.target == "K":
                if (spec.template_name or self.PARAM_TO_STIFFNESS_TEMPLATE.get(name)) is None:
                    unsupported.append(name)
            elif spec.target == "C":
                if spec.template_name is None:
                    unsupported.append(name)
            elif spec.target == "Q":
                if name not in self.PARAM_TO_GEOMETRIC_FORCE_TEMPLATE:
                    unsupported.append(name)
            elif spec.target == "F":
                try:
                    self._resolve_force_map(name, spec.template_name)
                except ValueError:
                    unsupported.append(name)
            else:
                unsupported.append(name)
        if unsupported:
            raise ValueError(
                f"DynamicPhysicalCoreTorch does not support parameters: {unsupported}. "
                f"Supported stiffness params: {list(self.PARAM_TO_STIFFNESS_TEMPLATE.keys())}; "
                f"supported beta_geo params: {list(self.PARAM_TO_GEOMETRIC_FORCE_TEMPLATE.keys())}; "
                f"supported force params: {list(self.PARAM_TO_FORCE_MAP.keys())}; "
                "damping params require an explicit C_* template_name."
            )

        self.enabled_stiffness_template_names: dict[str, str] = {}
        self.enabled_geometric_force_template_names: dict[str, str] = {}
        self.enabled_geometric_force_gates: dict[str, tuple[str, str]] = {}
        self.enabled_damping_template_names: dict[str, str] = {}
        self.enabled_force_maps: dict[str, tuple[str, str, str]] = {}
        for param_name in self.registry.names:
            spec = self.registry.get_spec(param_name)
            if spec.target == "K":
                template_name = spec.template_name or self.PARAM_TO_STIFFNESS_TEMPLATE[param_name]
                template_source = stiffness_templates
                template_kind = "stiffness"
            elif spec.target == "C":
                template_name = spec.template_name
                template_source = stiffness_templates
                template_kind = "damping"
            elif spec.target == "Q":
                if param_name not in self.PARAM_TO_GEOMETRIC_FORCE_TEMPLATE:
                    raise ValueError(f"Unsupported geometric internal-force parameter {param_name!r}.")
                default_template, component, profile = self.PARAM_TO_GEOMETRIC_FORCE_TEMPLATE[param_name]
                template_name = spec.template_name or default_template
                self.enabled_geometric_force_gates[param_name] = (component, profile)
                template_source = stiffness_templates
                template_kind = "stiffness"
            elif spec.target == "F":
                self.enabled_force_maps[param_name] = self._resolve_force_map(
                    param_name,
                    spec.template_name,
                )
                continue
            else:
                raise ValueError(f"Unsupported physical target {spec.target!r} for {param_name!r}.")

            if template_name not in template_source:
                raise KeyError(
                    f"Missing required {template_kind} template {template_name!r} "
                    f"for parameter {param_name!r}. Available templates: {list(template_source.keys())}"
                )
            tpl = self._as_matrix_tensor(template_source[template_name], template_name)
            if tpl.shape != K0_t.shape:
                raise ValueError(
                    f"{template_name} shape mismatch: expected {tuple(K0_t.shape)}, got {tuple(tpl.shape)}."
                )
            if template_name not in self._buffers:
                self.register_buffer(template_name, tpl)
            if spec.target == "Q":
                self.enabled_geometric_force_template_names[param_name] = template_name
            elif spec.target == "K":
                self.enabled_stiffness_template_names[param_name] = template_name
            elif spec.target == "C":
                self.enabled_damping_template_names[param_name] = template_name

        self.enabled_param_names = tuple(self.registry.names)
        self.enabled_template_names = {
            **self.enabled_stiffness_template_names,
            **self.enabled_geometric_force_template_names,
            **self.enabled_damping_template_names,
        }
        self.enabled_stiffness_template_buffer_names = tuple(
            self.enabled_stiffness_template_names[name]
            for name in self.enabled_param_names
            if name in self.enabled_stiffness_template_names
        )
        self.enabled_damping_template_buffer_names = tuple()
        self.enabled_damping_template_buffer_names = tuple(
            self.enabled_damping_template_names[name]
            for name in self.enabled_param_names
            if name in self.enabled_damping_template_names
        )
        self.enabled_template_buffer_names = tuple(
            self.enabled_template_names[name]
            for name in self.enabled_param_names
            if name in self.enabled_template_names
        )
        slices = self.registry.slices
        self._scalar_param_indices: dict[str, int] = {}
        self._fast_scalar_theta = True
        for name in self.enabled_param_names:
            sl = slices[name]
            if int(sl.stop - sl.start) != 1:
                self._fast_scalar_theta = False
                break
            self._scalar_param_indices[name] = int(sl.start)

        self._force_profile_buffers: dict[str, str] = {}
        for profile in sorted({item[2] for item in self.enabled_force_maps.values()}):
            buffer_name = f"force_profile_{profile}"
            self.register_buffer(
                buffer_name,
                self._build_force_profile(profile),
                persistent=False,
            )
            self._force_profile_buffers[profile] = buffer_name

        if bool(self.config.precompute_newmark_matrices):
            self.register_buffer(
                "newmark_A_base",
                self._build_newmark_A_base(),
                persistent=False,
            )
        else:
            self.newmark_A_base = None

        batch_alpha_theta_indices = torch.empty(0, dtype=torch.long)
        batch_alpha_template_stack = torch.empty(
            (0, int(K0_t.shape[0]), int(K0_t.shape[1])),
            dtype=self.dtype,
        )
        alpha_only_names = {"alpha_x", "alpha_y", "alpha_xy"}
        batch_alpha_names = tuple(
            name
            for name in self.enabled_param_names
            if name in self.enabled_stiffness_template_names
        )
        can_use_batch_alpha = (
            bool(self._fast_scalar_theta)
            and bool(batch_alpha_names)
            and len(batch_alpha_names) == len(self.enabled_param_names)
            and all(name in alpha_only_names for name in batch_alpha_names)
            and not self.enabled_damping_template_names
            and not self.enabled_force_maps
            and not self.enabled_geometric_force_template_names
        )
        if can_use_batch_alpha:
            batch_alpha_theta_indices = torch.as_tensor(
                [self._scalar_param_indices[name] for name in batch_alpha_names],
                dtype=torch.long,
            )
            batch_alpha_template_stack = torch.stack(
                [
                    getattr(self, self.enabled_stiffness_template_names[name])
                    for name in batch_alpha_names
                ],
                dim=0,
            )
            if bool(self.config.symmetrize_k_eff):
                batch_alpha_template_stack = 0.5 * (
                    batch_alpha_template_stack + batch_alpha_template_stack.transpose(-1, -2)
                )
        disable_batch_alpha = os.environ.get("PHYCOD_DISABLE_ALPHA_BATCH_FAST", "").strip() in {"1", "true", "True"}
        self._batch_alpha_fast_path = bool(can_use_batch_alpha) and not disable_batch_alpha
        self._batch_alpha_param_names = batch_alpha_names if can_use_batch_alpha else tuple()
        self.register_buffer(
            "batch_alpha_theta_indices",
            batch_alpha_theta_indices,
            persistent=False,
        )
        self.register_buffer(
            "batch_alpha_stiffness_template_stack",
            batch_alpha_template_stack,
            persistent=False,
        )

    def _as_matrix_tensor(self, x: np.ndarray | torch.Tensor, name: str) -> torch.Tensor:
        out = torch.as_tensor(x, dtype=self.dtype)
        if out.ndim != 2:
            raise ValueError(f"{name} must be a 2D matrix, got shape={tuple(out.shape)}.")
        if out.shape[0] != out.shape[1]:
            raise ValueError(f"{name} must be square, got shape={tuple(out.shape)}.")
        return out

    def _resolve_force_map(
        self,
        param_name: str,
        template_name: str | None,
    ) -> tuple[str, str, str]:
        token = str(template_name or param_name)
        aliases = {
            "force_x": "beta_force_x",
            "force_y": "beta_force_y",
            "force_xy": "beta_force_xy",
            "force_yx": "beta_force_yx",
            "force_tip_x": "beta_force_tip_x",
            "force_tip_y": "beta_force_tip_y",
            "force_last5_x": "beta_force_last5_x",
            "force_last5_y": "beta_force_last5_y",
            "force_tail10_x": "beta_force_tail10_x",
            "force_tail10_y": "beta_force_tail10_y",
            "force_midtail_x": "beta_force_midtail_x",
            "force_midtail_y": "beta_force_midtail_y",
            "force_tail_quad_x": "beta_force_tail_quad_x",
            "force_tail_quad_y": "beta_force_tail_quad_y",
        }
        key = aliases.get(token, token)
        if key not in self.PARAM_TO_FORCE_MAP:
            raise ValueError(
                f"Unsupported force beta template {template_name!r} for {param_name!r}. "
                f"Supported force templates: {sorted(aliases)}."
            )
        return self.PARAM_TO_FORCE_MAP[key]

    def _build_force_profile(self, profile: str) -> torch.Tensor:
        if self.n_dofs % 6 != 0:
            raise ValueError(f"n_dofs must be divisible by 6 for force beta profiles, got {self.n_dofs}.")
        n_nodes = int(self.n_dofs // 6)
        if profile == "uniform":
            return torch.ones(n_nodes, dtype=self.dtype)
        if profile == "tip":
            eta = torch.linspace(1.0 / max(n_nodes, 1), 1.0, n_nodes, dtype=self.dtype)
            return eta * eta
        if profile == "last5":
            weights = torch.zeros(n_nodes, dtype=self.dtype)
            k = min(5, n_nodes)
            weights[-k:] = torch.linspace(1.0 / float(k), 1.0, k, dtype=self.dtype)
            return weights
        if profile == "tail10":
            weights = torch.zeros(n_nodes, dtype=self.dtype)
            k = min(10, n_nodes)
            weights[-k:] = torch.linspace(1.0 / float(k), 1.0, k, dtype=self.dtype)
            return weights
        if profile == "midtail":
            eta = torch.linspace(1.0 / max(n_nodes, 1), 1.0, n_nodes, dtype=self.dtype)
            t = ((eta - 0.45) / 0.55).clamp(0.0, 1.0)
            return t * t * (3.0 - 2.0 * t)
        if profile == "tail_quad":
            weights = torch.zeros(n_nodes, dtype=self.dtype)
            k = min(10, n_nodes)
            eta = torch.linspace(1.0 / float(k), 1.0, k, dtype=self.dtype)
            weights[-k:] = eta * eta
            return weights
        raise ValueError(f"Unsupported force beta profile {profile!r}.")

    @staticmethod
    def _response_component_offset(component: str) -> int:
        return {"x": 0, "y": 1}[component]

    def _response_profile_indices(
        self,
        *,
        component: str,
        profile: str,
        device: torch.device,
    ) -> torch.Tensor:
        if self.n_dofs % 6 != 0:
            raise ValueError(f"n_dofs must be divisible by 6 for beta_geo gates, got {self.n_dofs}.")
        n_nodes = int(self.n_dofs // 6)
        offset = self._response_component_offset(component)
        idx = torch.arange(n_nodes, dtype=torch.long, device=device) * 6 + int(offset)
        if profile == "last5":
            return idx[-min(5, n_nodes):]
        if profile == "tip":
            return idx[-1:]
        if profile == "full":
            return idx
        raise ValueError(f"Unsupported beta_geo gate profile {profile!r}.")

    def _geo_envelope_value(
        self,
        u_ref: Optional[torch.Tensor],
        *,
        component: str,
        profile: str,
    ) -> torch.Tensor:
        if u_ref is None:
            return torch.zeros((), dtype=self.dtype, device=self.K0.device)
        u = torch.as_tensor(u_ref, dtype=self.dtype, device=self.K0.device)
        if u.ndim != 1:
            raise ValueError(f"beta_geo envelope expects a 1D state vector, got shape={tuple(u.shape)}.")
        idx = self._response_profile_indices(component=component, profile=profile, device=u.device)
        rms = torch.sqrt(torch.mean(u.index_select(0, idx) ** 2) + torch.as_tensor(1.0e-24, dtype=self.dtype, device=u.device))
        ref = self._beta_geo_ref_x if component == "x" else self._beta_geo_ref_y
        envelope = torch.clamp(rms / float(ref), min=0.0) ** float(self._beta_geo_power)
        return torch.clamp(envelope, max=float(self._beta_geo_max))

    def _geo_gate_value(
        self,
        u_ref: Optional[torch.Tensor],
        *,
        component: str,
        profile: str,
    ) -> torch.Tensor:
        """Backward-compatible alias for older diagnostics."""
        return self._geo_envelope_value(u_ref, component=component, profile=profile)

    def _force_gate_value(
        self,
        u_ref: Optional[torch.Tensor],
        *,
        component: str,
    ) -> torch.Tensor:
        ref = self._beta_force_gate_ref_x if component == "x" else self._beta_force_gate_ref_y
        if ref <= 0.0:
            return torch.ones((), dtype=self.dtype, device=self.K0.device)
        if u_ref is None:
            return torch.zeros((), dtype=self.dtype, device=self.K0.device)
        u = torch.as_tensor(u_ref, dtype=self.dtype, device=self.K0.device)
        if u.ndim != 1:
            raise ValueError(f"beta_force gate expects a 1D state vector, got shape={tuple(u.shape)}.")
        idx = self._response_profile_indices(
            component=component,
            profile=self._beta_force_gate_profile,
            device=u.device,
        )
        signal = u.index_select(0, idx)
        rms = torch.sqrt(torch.mean(signal * signal) + torch.as_tensor(1.0e-24, dtype=self.dtype, device=u.device))
        gate = torch.clamp(rms / float(ref), min=0.0) ** float(self._beta_force_gate_power)
        return torch.clamp(gate, max=float(self._beta_force_gate_max))

    def _damping_core_gate_value(
        self,
        param_name: str,
        *,
        u_ref: Optional[torch.Tensor],
        v_ref: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if not self._beta_damp_core_turning_gate:
            return torch.ones((), dtype=self.dtype, device=self.K0.device)
        component_profile = self.PARAM_TO_DAMPING_GATE.get(param_name)
        if component_profile is None:
            return torch.ones((), dtype=self.dtype, device=self.K0.device)
        if u_ref is None or v_ref is None:
            return torch.zeros((), dtype=self.dtype, device=self.K0.device)

        component, profile = component_profile
        u = torch.as_tensor(u_ref, dtype=self.dtype, device=self.K0.device)
        v = torch.as_tensor(v_ref, dtype=self.dtype, device=self.K0.device)
        if u.ndim != 1 or v.ndim != 1:
            raise ValueError(
                "beta_damp core turning gate expects 1D state vectors, "
                f"got u={tuple(u.shape)}, v={tuple(v.shape)}."
            )
        idx = self._response_profile_indices(component=component, profile=profile, device=u.device)
        u_signal = u.index_select(0, idx)
        v_signal = v.index_select(0, idx)
        eps = torch.as_tensor(1.0e-24, dtype=self.dtype, device=u.device)
        u_rms = torch.sqrt(torch.mean(u_signal * u_signal) + eps)
        v_rms = torch.sqrt(torch.mean(v_signal * v_signal) + eps)

        response_ref = (
            self._beta_damp_core_response_ref_x
            if component == "x"
            else self._beta_damp_core_response_ref_y
        )
        response_temp = max(float(self._beta_damp_core_response_temperature), 1.0e-6)
        response_gate = torch.sigmoid((u_rms / float(response_ref) - 1.0) / response_temp)

        velocity_ref = (
            float(response_ref)
            * max(float(self._beta_damp_core_velocity_fraction), 1.0e-12)
            / max(float(self._beta_damp_core_turning_window_seconds), float(self._dt), 1.0e-12)
        )
        velocity_temp = max(float(self._beta_damp_core_velocity_temperature), 1.0e-6)
        if self._beta_damp_core_gate_mode == "turning":
            velocity_gate = torch.sigmoid((1.0 - v_rms / float(velocity_ref)) / velocity_temp)
            gate = response_gate * velocity_gate
        else:
            velocity_gate = torch.sigmoid((v_rms / float(velocity_ref) - 1.0) / velocity_temp)
            gate = response_gate * velocity_gate
            if self._beta_damp_core_gate_mode == "approach":
                # Positive u*v means the response is moving away from zero toward
                # the upcoming peak/valley. This applies damping before the turn,
                # where velocity is still high enough to dissipate energy.
                approach_eps = torch.as_tensor(1.0e-12, dtype=self.dtype, device=u.device)
                approach_score = torch.mean(u_signal * v_signal) / (u_rms * v_rms + approach_eps)
                approach_temp = max(float(self._beta_damp_core_approach_temperature), 1.0e-6)
                approach_gate = torch.sigmoid(
                    (approach_score - float(self._beta_damp_core_approach_margin)) / approach_temp
                )
                gate = gate * approach_gate
        return gate.detach() if self._beta_damp_core_gate_detach else gate

    def _stiffness_core_gate_value(
        self,
        param_name: str,
        *,
        u_ref: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if param_name not in {"beta_freq_slow_x", "beta_phase_slow_x"} or not self._beta_freq_slow_response_gate:
            return torch.ones((), dtype=self.dtype, device=self.K0.device)
        if u_ref is None:
            return torch.zeros((), dtype=self.dtype, device=self.K0.device)
        u = torch.as_tensor(u_ref, dtype=self.dtype, device=self.K0.device)
        if u.ndim != 1:
            raise ValueError(
                "beta_freq_slow response gate expects a 1D state vector, "
                f"got shape={tuple(u.shape)}."
            )
        idx = self._response_profile_indices(
            component="x",
            profile=self._beta_freq_slow_response_profile,
            device=u.device,
        )
        signal = u.index_select(0, idx)
        eps = torch.as_tensor(1.0e-24, dtype=self.dtype, device=u.device)
        rms = torch.sqrt(torch.mean(signal * signal) + eps)
        temp = max(float(self._beta_freq_slow_response_temperature), 1.0e-6)
        gate = torch.sigmoid((rms / float(self._beta_freq_slow_response_ref_x) - 1.0) / temp)
        return gate.detach()

    @staticmethod
    def _force_component_offset(component: str) -> int:
        return {"x": 0, "y": 1}[component]

    def _force_projection_term(
        self,
        F_t1: torch.Tensor,
        *,
        target_component: str,
        source_component: str,
        profile: str,
    ) -> torch.Tensor:
        source_offset = self._force_component_offset(source_component)
        target_offset = self._force_component_offset(target_component)
        profile_buffer = getattr(self, self._force_profile_buffers[profile])
        term = torch.zeros_like(F_t1)
        term[target_offset::6] = profile_buffer * F_t1[source_offset::6]
        return term

    def _normalize_theta(self, theta_t: torch.Tensor) -> torch.Tensor:
        theta = torch.as_tensor(theta_t, dtype=self.dtype, device=self.K0.device)
        if theta.ndim != 1:
            raise ValueError(
                f"theta_t must be 1D for one-step assembly, got shape={tuple(theta.shape)}."
            )
        expected = int(self.registry.total_dim)
        if int(theta.numel()) != expected:
            raise ValueError(
                f"theta_t dimension mismatch: expected {expected}, got {theta.numel()}."
            )
        return theta

    def _damping_theta_value(self, theta_value: torch.Tensor) -> torch.Tensor:
        """Smooth non-negative extra damping with gradient on both sides of zero."""
        scale = torch.as_tensor(
            self._beta_damp_positive_scale,
            dtype=theta_value.dtype,
            device=theta_value.device,
        )
        return 0.5 * (theta_value + torch.sqrt(theta_value * theta_value + scale * scale))

    def _damping_response_budget_value(
        self,
        param_name: str,
        *,
        u_ref: Optional[torch.Tensor],
    ) -> torch.Tensor:
        component_profile = self.PARAM_TO_DAMPING_GATE.get(param_name)
        if component_profile is None:
            return torch.ones((), dtype=self.dtype, device=self.K0.device)
        if u_ref is None:
            return torch.zeros((), dtype=self.dtype, device=self.K0.device)

        component, profile = component_profile
        u = torch.as_tensor(u_ref, dtype=self.dtype, device=self.K0.device)
        if u.ndim != 1:
            raise ValueError(
                "beta_damp normalized dose budget expects a 1D state vector, "
                f"got shape={tuple(u.shape)}."
            )
        idx = self._response_profile_indices(component=component, profile=profile, device=u.device)
        signal = u.index_select(0, idx)
        eps = torch.as_tensor(1.0e-24, dtype=self.dtype, device=u.device)
        rms = torch.sqrt(torch.mean(signal * signal) + eps)

        if component == "x":
            on = float(self._beta_damp_response_budget_on_x)
            full = float(self._beta_damp_response_budget_full_x)
        else:
            on = float(self._beta_damp_response_budget_on_y)
            full = float(self._beta_damp_response_budget_full_y)
        budget = torch.clamp((rms - on) / max(full - on, 1.0e-12), min=0.0, max=1.0)
        budget = budget ** float(self._beta_damp_response_budget_power)
        return budget.detach() if self._beta_damp_core_gate_detach else budget

    def _damping_effective_theta_value(
        self,
        param_name: str,
        theta_value: torch.Tensor,
        *,
        u_ref: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if not self._beta_damp_use_normalized_dose:
            return self._damping_theta_value(theta_value)

        component_profile = self.PARAM_TO_DAMPING_GATE.get(param_name)
        component = component_profile[0] if component_profile is not None else "x"
        max_value = self._beta_damp_dose_max_x if component == "x" else self._beta_damp_dose_max_y
        max_t = torch.as_tensor(max_value, dtype=theta_value.dtype, device=theta_value.device)
        temp_t = torch.as_tensor(
            self._beta_damp_dose_temperature,
            dtype=theta_value.dtype,
            device=theta_value.device,
        )
        positive = self._damping_theta_value(theta_value)
        dose = positive / (positive + temp_t)
        budget = self._damping_response_budget_value(param_name, u_ref=u_ref).to(
            dtype=theta_value.dtype,
            device=theta_value.device,
        )
        return max_t * dose * budget

    def assemble_stiffness(
        self,
        theta_t: Optional[torch.Tensor],
        u_ref: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        Assemble K_eff(theta_t).

        theta_t=None:
            K_eff = K0

        enabled stiffness params:
            K_eff = K0 + sum_p theta[p] * K_p_template
        """
        if theta_t is None:
            return self.K0, {}

        theta = self._normalize_theta(theta_t)
        theta_dict = self.registry.split_theta(theta)

        K_eff = self.K0
        dK_dict: dict[str, torch.Tensor] = {}
        for param_name, template_name in self.enabled_stiffness_template_names.items():
            value = theta_dict[param_name].reshape(-1)
            if value.numel() != 1:
                raise ValueError(f"{param_name} must have one value, got {value.numel()}.")
            template = getattr(self, template_name)
            gate = self._stiffness_core_gate_value(param_name, u_ref=u_ref)
            dK = gate * value[0] * template
            K_eff = K_eff + dK
            dK_dict[param_name] = dK

        if bool(self.config.symmetrize_k_eff):
            K_eff = 0.5 * (K_eff + K_eff.T)

        return K_eff, dK_dict

    def assemble_damping(
        self,
        theta_t: Optional[torch.Tensor],
        u_ref: Optional[torch.Tensor] = None,
        v_ref: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        Assemble C_eff(theta_t).

        theta_t=None:
            C_eff = C0

        enabled damping params:
            C_eff = C0 + sum_p theta[p] * C_p_template
        """
        if theta_t is None:
            return self.C0, {}

        theta = self._normalize_theta(theta_t)
        theta_dict = self.registry.split_theta(theta)

        C_eff = self.C0
        dC_dict: dict[str, torch.Tensor] = {}
        for param_name, template_name in self.enabled_damping_template_names.items():
            value = theta_dict[param_name].reshape(-1)
            if value.numel() != 1:
                raise ValueError(f"{param_name} must have one value, got {value.numel()}.")
            template = getattr(self, template_name)
            gate = self._damping_core_gate_value(param_name, u_ref=u_ref, v_ref=v_ref)
            dC = gate * self._damping_effective_theta_value(param_name, value[0], u_ref=u_ref) * template
            C_eff = C_eff + dC
            dC_dict[param_name] = dC

        if bool(self.config.symmetrize_k_eff):
            C_eff = 0.5 * (C_eff + C_eff.T)

        return C_eff, dC_dict

    def apply_force_correction(
        self,
        F_t1: torch.Tensor,
        theta_t: Optional[torch.Tensor],
        u_ref: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Apply beta_force corrections to the external load vector.

        beta_force_x/y are dimensionless gains on the physical nodal Fx/Fy load
        components. They deliberately leave M, C, and K unchanged so alpha keeps
        owning the frequency/phase correction path. beta_force_scale is a
        run-level calibration gain for probing whether force beta has enough
        amplitude leverage without changing theta bounds or checkpoint layout.
        """
        F_eff = torch.as_tensor(F_t1, dtype=self.dtype, device=self.K0.device)
        if theta_t is None or not self.enabled_force_maps:
            return F_eff

        theta = self._normalize_theta(theta_t)
        theta_dict = self.registry.split_theta(theta)
        correction = torch.zeros_like(F_eff)
        for param_name, (target_component, source_component, profile) in self.enabled_force_maps.items():
            value = theta_dict[param_name].reshape(-1)
            if value.numel() != 1:
                raise ValueError(f"{param_name} must have one value, got {value.numel()}.")
            gate = self._force_gate_value(u_ref, component=target_component)
            correction = correction + (
                self._beta_force_scale
                * gate
                * value[0]
                * self._force_projection_term(
                    F_eff,
                    target_component=target_component,
                    source_component=source_component,
                    profile=profile,
                )
            )
        return F_eff + correction

    def _apply_force_correction_fast(
        self,
        F_t1: torch.Tensor,
        theta: Optional[torch.Tensor],
        u_ref: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if theta is None or not self.enabled_force_maps:
            return F_t1
        if not self._fast_scalar_theta:
            return self.apply_force_correction(F_t1, theta, u_ref=u_ref)

        correction = None
        for param_name, (target_component, source_component, profile) in self.enabled_force_maps.items():
            idx = self._scalar_param_indices[param_name]
            gate = self._force_gate_value(u_ref, component=target_component)
            term = (
                self._beta_force_scale
                * gate
                * theta[idx]
                * self._force_projection_term(
                    F_t1,
                    target_component=target_component,
                    source_component=source_component,
                    profile=profile,
                )
            )
            correction = term if correction is None else correction + term
        if correction is None:
            return F_t1
        return F_t1 + correction

    def apply_geometric_internal_force(
        self,
        u_t: torch.Tensor,
        theta_t: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """
        Explicit nonlinear internal-force residual for beta_geo parameters.

        beta_geo terms are deliberately kept out of K_eff so the MAIN-ALPHA
        linear stiffness path remains responsible for frequency and phase.  A
        positive beta_geo_x adds a hardening-like restoring force
        ``scale * beta_eff * envelope_x(u_t) * K_geo_x_template @ u_t``.  The
        Newmark RHS subtracts this known force at the current state.
        """
        u = torch.as_tensor(u_t, dtype=self.dtype, device=self.K0.device)
        if theta_t is None or not self.enabled_geometric_force_template_names:
            return torch.zeros_like(u)

        theta = self._normalize_theta(theta_t)
        theta_dict = self.registry.split_theta(theta)
        force = torch.zeros_like(u)
        for param_name, template_name in self.enabled_geometric_force_template_names.items():
            value = theta_dict[param_name].reshape(-1)
            if value.numel() != 1:
                raise ValueError(f"{param_name} must have one value, got {value.numel()}.")
            component, profile = self.enabled_geometric_force_gates[param_name]
            envelope = self._geo_envelope_value(u, component=component, profile=profile)
            template = getattr(self, template_name)
            beta_value = self._beta_geo_effective_value(value[0])
            raw_term = self._normalize_geometric_force(
                template @ u,
                u,
                component=component,
                profile=profile,
                local=template_name.startswith("K_tip_"),
            )
            force = force + self._beta_geo_stiffness_scale * beta_value * envelope * raw_term
        return force

    def _apply_geometric_internal_force_fast(
        self,
        u_t: torch.Tensor,
        theta: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if theta is None or not self.enabled_geometric_force_template_names:
            return torch.zeros_like(u_t)
        if not self._fast_scalar_theta:
            return self.apply_geometric_internal_force(u_t, theta)

        force = None
        for param_name, template_name in self.enabled_geometric_force_template_names.items():
            idx = self._scalar_param_indices[param_name]
            component, profile = self.enabled_geometric_force_gates[param_name]
            envelope = self._geo_envelope_value(u_t, component=component, profile=profile)
            template = getattr(self, template_name)
            beta_value = self._beta_geo_effective_value(theta[idx])
            raw_term = self._normalize_geometric_force(
                template @ u_t,
                u_t,
                component=component,
                profile=profile,
                local=template_name.startswith("K_tip_"),
            )
            term = self._beta_geo_stiffness_scale * beta_value * envelope * raw_term
            force = term if force is None else force + term
        if force is None:
            return torch.zeros_like(u_t)
        return force

    def _beta_geo_effective_value(self, value: torch.Tensor) -> torch.Tensor:
        if self._beta_geo_sign_mode == "signed":
            return value
        tau = torch.as_tensor(self._beta_geo_softplus_scale, dtype=value.dtype, device=value.device)
        magnitude = tau * torch.nn.functional.softplus(value / tau)
        if self._beta_geo_sign_mode == "negative":
            return -magnitude
        return magnitude

    def _normalize_geometric_force(
        self,
        raw_force: torch.Tensor,
        u: torch.Tensor,
        *,
        component: str | None = None,
        profile: str | None = None,
        local: bool = False,
    ) -> torch.Tensor:
        eps = torch.as_tensor(self._beta_geo_normalize_eps, dtype=raw_force.dtype, device=raw_force.device)
        base_force = self.K0 @ u
        if bool(local):
            if component is None or profile is None:
                raise ValueError("local beta_geo force normalization requires component and profile.")
            idx = self._response_profile_indices(
                component=component,
                profile=profile,
                device=raw_force.device,
            )
            raw_view = raw_force.index_select(0, idx)
            base_view = base_force.index_select(0, idx)
        else:
            raw_view = raw_force
            base_view = base_force
        raw_rms = torch.sqrt(torch.mean(raw_view * raw_view).clamp_min(eps))
        base_rms = torch.sqrt(torch.mean(base_view * base_view).clamp_min(eps))
        scale = (base_rms / raw_rms).detach()
        return raw_force * scale

    def _compute_newmark_constants(self) -> tuple[float, float, float, float, float, float]:
        """Compute Newmark constants for the current fixed dt/gamma/beta."""
        dt = float(self.config.dt)
        gamma = float(self.config.gamma)
        beta = float(self.config.beta)

        if dt <= 0.0:
            raise ValueError(f"dt must be positive, got {dt}.")
        if beta <= 0.0:
            raise ValueError(f"Newmark beta must be positive, got {beta}.")

        a0 = 1.0 / (beta * dt * dt)
        a1 = gamma / (beta * dt)
        a2 = 1.0 / (beta * dt)
        a3 = 1.0 / (2.0 * beta) - 1.0
        a4 = gamma / beta - 1.0
        a5 = dt * (gamma / (2.0 * beta) - 1.0)
        return a0, a1, a2, a3, a4, a5

    def _newmark_constants(self) -> tuple[float, float, float, float, float, float]:
        """Return cached Newmark constants for the fixed dt/gamma/beta."""
        return self._newmark_constants_cache

    def _base_stiffness_for_newmark(self) -> torch.Tensor:
        """Return the K0 part used in K_eff before adding dynamic templates."""
        if bool(self.config.symmetrize_k_eff):
            return 0.5 * (self.K0 + self.K0.T)
        return self.K0

    def _build_newmark_A_base(self) -> torch.Tensor:
        a0, a1, _, _, _, _ = self._newmark_constants()
        return self._base_stiffness_for_newmark() + a0 * self.M0 + a1 * self.C0

    def _assemble_dynamic_stiffness_delta(
        self,
        theta_t: Optional[torch.Tensor],
        u_ref: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Assemble only the theta-dependent part of K_eff.

        This is algebraically equivalent to ``assemble_stiffness(theta_t) - K0``
        under the same symmetrization rule, but avoids repeatedly adding K0
        when Newmark's constant effective matrix part is precomputed.
        """
        if theta_t is None:
            return torch.zeros_like(self.K0)

        theta = self._normalize_theta(theta_t)
        theta_dict = self.registry.split_theta(theta)

        dK_total = torch.zeros_like(self.K0)
        for param_name, template_name in self.enabled_stiffness_template_names.items():
            value = theta_dict[param_name].reshape(-1)
            if value.numel() != 1:
                raise ValueError(f"{param_name} must have one value, got {value.numel()}.")
            template = getattr(self, template_name)
            gate = self._stiffness_core_gate_value(param_name, u_ref=u_ref)
            dK_total = dK_total + gate * value[0] * template

        if bool(self.config.symmetrize_k_eff):
            dK_total = 0.5 * (dK_total + dK_total.T)
        return dK_total

    def _assemble_dynamic_stiffness_delta_fast(
        self,
        theta: torch.Tensor,
        u_ref: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Fast theta-dependent stiffness assembly for already-normalized scalar theta."""
        if not self._fast_scalar_theta:
            return self._assemble_dynamic_stiffness_delta(theta, u_ref=u_ref)

        dK_total = None
        for param_name, template_name in self.enabled_stiffness_template_names.items():
            idx = self._scalar_param_indices[param_name]
            template = getattr(self, template_name)
            gate = self._stiffness_core_gate_value(param_name, u_ref=u_ref)
            dK = gate * theta[idx] * template
            dK_total = dK if dK_total is None else dK_total + dK

        if dK_total is None:
            dK_total = torch.zeros_like(self.K0)

        if bool(self.config.symmetrize_k_eff):
            dK_total = 0.5 * (dK_total + dK_total.T)
        return dK_total

    def _assemble_dynamic_damping_delta(
        self,
        theta_t: Optional[torch.Tensor],
        u_ref: Optional[torch.Tensor] = None,
        v_ref: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Assemble only the theta-dependent part of C_eff."""
        if theta_t is None:
            return torch.zeros_like(self.C0)

        theta = self._normalize_theta(theta_t)
        theta_dict = self.registry.split_theta(theta)

        dC_total = torch.zeros_like(self.C0)
        for param_name, template_name in self.enabled_damping_template_names.items():
            value = theta_dict[param_name].reshape(-1)
            if value.numel() != 1:
                raise ValueError(f"{param_name} must have one value, got {value.numel()}.")
            template = getattr(self, template_name)
            gate = self._damping_core_gate_value(param_name, u_ref=u_ref, v_ref=v_ref)
            dC_total = dC_total + gate * self._damping_effective_theta_value(param_name, value[0], u_ref=u_ref) * template

        if bool(self.config.symmetrize_k_eff):
            dC_total = 0.5 * (dC_total + dC_total.T)
        return dC_total

    def _assemble_dynamic_damping_delta_fast(
        self,
        theta: torch.Tensor,
        u_ref: Optional[torch.Tensor] = None,
        v_ref: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Fast theta-dependent damping assembly for already-normalized scalar theta."""
        if not self._fast_scalar_theta:
            return self._assemble_dynamic_damping_delta(theta, u_ref=u_ref, v_ref=v_ref)

        dC_total = None
        for param_name, template_name in self.enabled_damping_template_names.items():
            idx = self._scalar_param_indices[param_name]
            template = getattr(self, template_name)
            gate = self._damping_core_gate_value(param_name, u_ref=u_ref, v_ref=v_ref)
            dC = gate * self._damping_effective_theta_value(param_name, theta[idx], u_ref=u_ref) * template
            dC_total = dC if dC_total is None else dC_total + dC

        if dC_total is None:
            dC_total = torch.zeros_like(self.C0)

        if bool(self.config.symmetrize_k_eff):
            dC_total = 0.5 * (dC_total + dC_total.T)
        return dC_total

    def _assemble_stiffness_fast(
        self,
        theta: torch.Tensor,
        u_ref: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Fast K_eff assembly for already-normalized scalar theta."""
        if not self._fast_scalar_theta:
            K_eff, _ = self.assemble_stiffness(theta, u_ref=u_ref)
            return K_eff

        K_eff = self.K0
        for param_name, template_name in self.enabled_stiffness_template_names.items():
            idx = self._scalar_param_indices[param_name]
            template = getattr(self, template_name)
            gate = self._stiffness_core_gate_value(param_name, u_ref=u_ref)
            K_eff = K_eff + gate * theta[idx] * template

        if bool(self.config.symmetrize_k_eff):
            K_eff = 0.5 * (K_eff + K_eff.T)
        return K_eff

    def _assemble_damping_fast(
        self,
        theta: Optional[torch.Tensor],
        u_ref: Optional[torch.Tensor] = None,
        v_ref: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Fast C_eff assembly for theta tensors already on core device/dtype."""
        if theta is None:
            return self.C0
        if not self._fast_scalar_theta:
            C_eff, _ = self.assemble_damping(theta, u_ref=u_ref, v_ref=v_ref)
            return C_eff

        C_eff = self.C0
        for param_name, template_name in self.enabled_damping_template_names.items():
            idx = self._scalar_param_indices[param_name]
            template = getattr(self, template_name)
            gate = self._damping_core_gate_value(param_name, u_ref=u_ref, v_ref=v_ref)
            C_eff = C_eff + gate * self._damping_effective_theta_value(param_name, theta[idx], u_ref=u_ref) * template

        if bool(self.config.symmetrize_k_eff):
            C_eff = 0.5 * (C_eff + C_eff.T)
        return C_eff

    def _newmark_effective_matrix(
        self,
        theta_t: Optional[torch.Tensor],
        u_ref: Optional[torch.Tensor] = None,
        v_ref: Optional[torch.Tensor] = None,
        u_damp_ref: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Build A = K_eff + a0 M + a1 C for one Newmark step.

        With ``precompute_newmark_matrices=True``, the constant part
        ``sym(K0) + a0 M + a1 C`` is reused and only the theta-dependent
        stiffness delta is assembled at every time step. This keeps the same
        equation and loss while reducing repeated matrix additions.
        """
        a0, a1, _, _, _, _ = self._newmark_constants()
        if bool(self.config.precompute_newmark_matrices):
            A_base = self.newmark_A_base
            if A_base is None:
                A_base = self._build_newmark_A_base()
            return (
                A_base
                + self._assemble_dynamic_stiffness_delta(theta_t, u_ref=u_ref)
                + a1 * self._assemble_dynamic_damping_delta(
                    theta_t,
                    u_ref=u_damp_ref if u_damp_ref is not None else u_ref,
                    v_ref=v_ref,
                )
            )

        K_eff, _ = self.assemble_stiffness(theta_t, u_ref=u_ref)
        C_eff, _ = self.assemble_damping(
            theta_t,
            u_ref=u_damp_ref if u_damp_ref is not None else u_ref,
            v_ref=v_ref,
        )
        return K_eff + a0 * self.M0 + a1 * C_eff

    def _newmark_effective_matrix_fast(
        self,
        theta_t: Optional[torch.Tensor],
        u_ref: Optional[torch.Tensor] = None,
        v_ref: Optional[torch.Tensor] = None,
        u_damp_ref: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Fast A assembly for theta tensors already on core device/dtype."""
        a0, a1, _, _, _, _ = self._newmark_constants()
        if theta_t is None:
            if bool(self.config.precompute_newmark_matrices):
                A_base = self.newmark_A_base
                if A_base is None:
                    A_base = self._build_newmark_A_base()
                return A_base
            return self._base_stiffness_for_newmark() + a0 * self.M0 + a1 * self.C0

        if bool(self.config.precompute_newmark_matrices):
            A_base = self.newmark_A_base
            if A_base is None:
                A_base = self._build_newmark_A_base()
            return (
                A_base
                + self._assemble_dynamic_stiffness_delta_fast(theta_t, u_ref=u_ref)
                + a1 * self._assemble_dynamic_damping_delta_fast(
                    theta_t,
                    u_ref=u_damp_ref if u_damp_ref is not None else u_ref,
                    v_ref=v_ref,
                )
            )

        K_eff = self._assemble_stiffness_fast(theta_t, u_ref=u_ref)
        C_eff = self._assemble_damping_fast(
            theta_t,
            u_ref=u_damp_ref if u_damp_ref is not None else u_ref,
            v_ref=v_ref,
        )
        return K_eff + a0 * self.M0 + a1 * C_eff

    def _linear_solve(self, A: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        mode = str(self.config.linear_solve_mode)
        if mode == "solve":
            return torch.linalg.solve(A, b)
        if mode == "cholesky":
            L = torch.linalg.cholesky(A)
            return torch.cholesky_solve(b.unsqueeze(-1), L).squeeze(-1)
        raise ValueError(f"Unsupported linear_solve_mode={mode!r}. Expected 'solve' or 'cholesky'.")

    def _can_use_alpha_batch_fast_path(
        self,
        *,
        u_t: torch.Tensor,
        theta_t: Optional[torch.Tensor],
        u_damp_ref: Optional[torch.Tensor],
    ) -> bool:
        return (
            bool(self._batch_alpha_fast_path)
            and u_t.ndim == 2
            and theta_t is not None
            and theta_t.ndim == 2
            and u_damp_ref is None
        )

    def _alpha_batch_effective_matrix(self, theta_t: torch.Tensor) -> torch.Tensor:
        A_base = self.newmark_A_base
        if A_base is None:
            A_base = self._build_newmark_A_base()
        theta_alpha = theta_t.index_select(
            1,
            self.batch_alpha_theta_indices.to(device=theta_t.device),
        )
        dK = torch.einsum(
            "bp,pij->bij",
            theta_alpha,
            self.batch_alpha_stiffness_template_stack,
        )
        return A_base.unsqueeze(0) + dK

    def _newmark_step_alpha_batch_fast(
        self,
        *,
        u_t: torch.Tensor,
        v_t: torch.Tensor,
        a_t: torch.Tensor,
        F_t1: torch.Tensor,
        theta_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dt = self._dt
        gamma = self._gamma
        a0, a1, a2, a3, a4, a5 = self._newmark_constants()

        A = self._alpha_batch_effective_matrix(theta_t)
        rhs_m = a0 * u_t + a2 * v_t + a3 * a_t
        rhs_c = a1 * u_t + a4 * v_t + a5 * a_t
        rhs = F_t1 + rhs_m @ self.M0.T + rhs_c @ self.C0.T

        u_t1 = self._linear_solve(A, rhs)
        a_t1 = a0 * (u_t1 - u_t) - a2 * v_t - a3 * a_t
        v_t1 = v_t + dt * ((1.0 - gamma) * a_t + gamma * a_t1)
        return u_t1, v_t1, a_t1

    def _newmark_step_alpha_batch_fast_timed(
        self,
        *,
        u_t: torch.Tensor,
        v_t: torch.Tensor,
        a_t: torch.Tensor,
        F_t1: torch.Tensor,
        theta_t: torch.Tensor,
        time_fn: Callable[[], float],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
        dt = self._dt
        gamma = self._gamma
        a0, a1, a2, a3, a4, a5 = self._newmark_constants()
        timing: dict[str, float] = {}

        t0 = time_fn()
        A = self._alpha_batch_effective_matrix(theta_t)
        timing["newmark_assemble_seconds"] = time_fn() - t0

        t0 = time_fn()
        rhs_m = a0 * u_t + a2 * v_t + a3 * a_t
        rhs_c = a1 * u_t + a4 * v_t + a5 * a_t
        rhs = F_t1 + rhs_m @ self.M0.T + rhs_c @ self.C0.T
        timing["newmark_rhs_seconds"] = time_fn() - t0

        t0 = time_fn()
        u_t1 = self._linear_solve(A, rhs)
        timing["newmark_solve_seconds"] = time_fn() - t0

        t0 = time_fn()
        a_t1 = a0 * (u_t1 - u_t) - a2 * v_t - a3 * a_t
        v_t1 = v_t + dt * ((1.0 - gamma) * a_t + gamma * a_t1)
        timing["newmark_update_seconds"] = time_fn() - t0

        return u_t1, v_t1, a_t1, timing

    def _newmark_step_single(
        self,
        *,
        u_t: torch.Tensor,
        v_t: torch.Tensor,
        a_t: torch.Tensor,
        F_t1: torch.Tensor,
        theta_t: Optional[torch.Tensor] = None,
        u_damp_ref: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u_t = torch.as_tensor(u_t, dtype=self.dtype, device=self.K0.device)
        v_t = torch.as_tensor(v_t, dtype=self.dtype, device=self.K0.device)
        a_t = torch.as_tensor(a_t, dtype=self.dtype, device=self.K0.device)
        F_t1 = torch.as_tensor(F_t1, dtype=self.dtype, device=self.K0.device)

        if u_t.ndim != 1 or v_t.ndim != 1 or a_t.ndim != 1 or F_t1.ndim != 1:
            raise ValueError(
                "_newmark_step_single expects 1D tensors. "
                f"Got u={tuple(u_t.shape)}, v={tuple(v_t.shape)}, "
                f"a={tuple(a_t.shape)}, F={tuple(F_t1.shape)}."
            )

        D = int(self.n_dofs)
        if u_t.numel() != D or v_t.numel() != D or a_t.numel() != D or F_t1.numel() != D:
            raise ValueError(
                f"State/load dimension mismatch with n_dofs={D}: "
                f"u={u_t.numel()}, v={v_t.numel()}, a={a_t.numel()}, F={F_t1.numel()}."
            )

        dt = float(self.config.dt)
        gamma = float(self.config.gamma)
        a0, a1, a2, a3, a4, a5 = self._newmark_constants()

        M = self.M0
        C, _ = self.assemble_damping(
            theta_t,
            u_ref=u_damp_ref if u_damp_ref is not None else u_t,
            v_ref=v_t,
        )

        A = self._newmark_effective_matrix(theta_t, u_ref=u_t, v_ref=v_t, u_damp_ref=u_damp_ref)
        F_eff = self.apply_force_correction(F_t1, theta_t, u_ref=u_t)
        F_geo = self.apply_geometric_internal_force(u_t, theta_t)
        rhs = (
            F_eff
            - F_geo
            + M @ (a0 * u_t + a2 * v_t + a3 * a_t)
            + C @ (a1 * u_t + a4 * v_t + a5 * a_t)
        )

        u_t1 = self._linear_solve(A, rhs)
        a_t1 = a0 * (u_t1 - u_t) - a2 * v_t - a3 * a_t
        v_t1 = v_t + dt * ((1.0 - gamma) * a_t + gamma * a_t1)

        return u_t1, v_t1, a_t1

    def _newmark_step_single_fast(
        self,
        *,
        u_t: torch.Tensor,
        v_t: torch.Tensor,
        a_t: torch.Tensor,
        F_t1: torch.Tensor,
        theta_t: Optional[torch.Tensor] = None,
        u_damp_ref: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Unchecked one-step Newmark update for tensors already on core device/dtype."""
        dt = self._dt
        gamma = self._gamma
        a0, a1, a2, a3, a4, a5 = self._newmark_constants()

        A = self._newmark_effective_matrix_fast(theta_t, u_ref=u_t, v_ref=v_t, u_damp_ref=u_damp_ref)
        C = self._assemble_damping_fast(
            theta_t,
            u_ref=u_damp_ref if u_damp_ref is not None else u_t,
            v_ref=v_t,
        )
        F_eff = self._apply_force_correction_fast(F_t1, theta_t, u_ref=u_t)
        F_geo = self._apply_geometric_internal_force_fast(u_t, theta_t)
        rhs = (
            F_eff
            - F_geo
            + self.M0 @ (a0 * u_t + a2 * v_t + a3 * a_t)
            + C @ (a1 * u_t + a4 * v_t + a5 * a_t)
        )

        u_t1 = self._linear_solve(A, rhs)
        a_t1 = a0 * (u_t1 - u_t) - a2 * v_t - a3 * a_t
        v_t1 = v_t + dt * ((1.0 - gamma) * a_t + gamma * a_t1)

        return u_t1, v_t1, a_t1

    def _newmark_step_single_fast_timed(
        self,
        *,
        u_t: torch.Tensor,
        v_t: torch.Tensor,
        a_t: torch.Tensor,
        F_t1: torch.Tensor,
        theta_t: Optional[torch.Tensor] = None,
        u_damp_ref: Optional[torch.Tensor] = None,
        time_fn: Callable[[], float],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
        """Timed variant of the unchecked fast Newmark update."""
        dt = self._dt
        gamma = self._gamma
        a0, a1, a2, a3, a4, a5 = self._newmark_constants()
        timing: dict[str, float] = {}

        t0 = time_fn()
        A = self._newmark_effective_matrix_fast(theta_t, u_ref=u_t, v_ref=v_t, u_damp_ref=u_damp_ref)
        timing["newmark_assemble_seconds"] = time_fn() - t0

        t0 = time_fn()
        F_eff = self._apply_force_correction_fast(F_t1, theta_t, u_ref=u_t)
        F_geo = self._apply_geometric_internal_force_fast(u_t, theta_t)
        rhs = (
            F_eff
            - F_geo
            + self.M0 @ (a0 * u_t + a2 * v_t + a3 * a_t)
            + self._assemble_damping_fast(
                theta_t,
                u_ref=u_damp_ref if u_damp_ref is not None else u_t,
                v_ref=v_t,
            )
            @ (a1 * u_t + a4 * v_t + a5 * a_t)
        )
        timing["newmark_rhs_seconds"] = time_fn() - t0

        t0 = time_fn()
        u_t1 = self._linear_solve(A, rhs)
        timing["newmark_solve_seconds"] = time_fn() - t0

        t0 = time_fn()
        a_t1 = a0 * (u_t1 - u_t) - a2 * v_t - a3 * a_t
        v_t1 = v_t + dt * ((1.0 - gamma) * a_t + gamma * a_t1)
        timing["newmark_update_seconds"] = time_fn() - t0

        return u_t1, v_t1, a_t1, timing

    def newmark_step_fast(
        self,
        *,
        u_t: torch.Tensor,
        v_t: torch.Tensor,
        a_t: torch.Tensor,
        F_t1: torch.Tensor,
        theta_t: Optional[torch.Tensor] = None,
        u_damp_ref: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Fast Newmark step for the rollout hot path.

        The caller must pass tensors already converted to the physical-core
        device and dtype. This keeps the same Newmark equation and linear solve
        mode as ``newmark_step`` while avoiding repeated dtype/device wrapping,
        shape checks, and registry splitting inside the time loop.
        """
        if u_t.ndim == 1:
            return self._newmark_step_single_fast(
                u_t=u_t,
                v_t=v_t,
                a_t=a_t,
                F_t1=F_t1,
                theta_t=theta_t,
                u_damp_ref=u_damp_ref,
            )

        if self._can_use_alpha_batch_fast_path(
            u_t=u_t,
            theta_t=theta_t,
            u_damp_ref=u_damp_ref,
        ):
            return self._newmark_step_alpha_batch_fast(
                u_t=u_t,
                v_t=v_t,
                a_t=a_t,
                F_t1=F_t1,
                theta_t=theta_t,
            )

        B = int(u_t.shape[0])
        if theta_t is None:
            theta_batch = [None for _ in range(B)]
        elif theta_t.ndim == 1:
            theta_batch = [theta_t for _ in range(B)]
        else:
            theta_batch = [theta_t[i] for i in range(B)]
        if u_damp_ref is None:
            u_damp_batch = [None for _ in range(B)]
        elif u_damp_ref.ndim == 1:
            u_damp_batch = [u_damp_ref for _ in range(B)]
        else:
            u_damp_batch = [u_damp_ref[i] for i in range(B)]

        if B == 1:
            u1, v1, a1 = self._newmark_step_single_fast(
                u_t=u_t[0],
                v_t=v_t[0],
                a_t=a_t[0],
                F_t1=F_t1[0],
                theta_t=theta_batch[0],
                u_damp_ref=u_damp_batch[0],
            )
            return u1.unsqueeze(0), v1.unsqueeze(0), a1.unsqueeze(0)

        u_out = []
        v_out = []
        a_out = []
        for b in range(B):
            u1, v1, a1 = self._newmark_step_single_fast(
                u_t=u_t[b],
                v_t=v_t[b],
                a_t=a_t[b],
                F_t1=F_t1[b],
                theta_t=theta_batch[b],
                u_damp_ref=u_damp_batch[b],
            )
            u_out.append(u1)
            v_out.append(v1)
            a_out.append(a1)

        return torch.stack(u_out, dim=0), torch.stack(v_out, dim=0), torch.stack(a_out, dim=0)

    def newmark_step_fast_timed(
        self,
        *,
        u_t: torch.Tensor,
        v_t: torch.Tensor,
        a_t: torch.Tensor,
        F_t1: torch.Tensor,
        theta_t: Optional[torch.Tensor] = None,
        u_damp_ref: Optional[torch.Tensor] = None,
        time_fn: Callable[[], float],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
        """
        Timed Newmark step for profiling only.

        This follows the same operations as ``newmark_step_fast`` but splits
        timing into effective-matrix assembly, RHS build, linear solve, and
        state update. It is intentionally used only when rollout profiling is
        enabled because synchronized timing can slow training.
        """
        if u_t.ndim == 1:
            return self._newmark_step_single_fast_timed(
                u_t=u_t,
                v_t=v_t,
                a_t=a_t,
                F_t1=F_t1,
                theta_t=theta_t,
                u_damp_ref=u_damp_ref,
                time_fn=time_fn,
            )

        if self._can_use_alpha_batch_fast_path(
            u_t=u_t,
            theta_t=theta_t,
            u_damp_ref=u_damp_ref,
        ):
            return self._newmark_step_alpha_batch_fast_timed(
                u_t=u_t,
                v_t=v_t,
                a_t=a_t,
                F_t1=F_t1,
                theta_t=theta_t,
                time_fn=time_fn,
            )

        B = int(u_t.shape[0])
        if theta_t is None:
            theta_batch = [None for _ in range(B)]
        elif theta_t.ndim == 1:
            theta_batch = [theta_t for _ in range(B)]
        else:
            theta_batch = [theta_t[i] for i in range(B)]
        if u_damp_ref is None:
            u_damp_batch = [None for _ in range(B)]
        elif u_damp_ref.ndim == 1:
            u_damp_batch = [u_damp_ref for _ in range(B)]
        else:
            u_damp_batch = [u_damp_ref[i] for i in range(B)]

        timing = {
            "newmark_assemble_seconds": 0.0,
            "newmark_rhs_seconds": 0.0,
            "newmark_solve_seconds": 0.0,
            "newmark_update_seconds": 0.0,
        }

        if B == 1:
            u1, v1, a1, step_timing = self._newmark_step_single_fast_timed(
                u_t=u_t[0],
                v_t=v_t[0],
                a_t=a_t[0],
                F_t1=F_t1[0],
                theta_t=theta_batch[0],
                u_damp_ref=u_damp_batch[0],
                time_fn=time_fn,
            )
            for key, value in step_timing.items():
                timing[key] += float(value)
            return u1.unsqueeze(0), v1.unsqueeze(0), a1.unsqueeze(0), timing

        u_out = []
        v_out = []
        a_out = []
        for b in range(B):
            u1, v1, a1, step_timing = self._newmark_step_single_fast_timed(
                u_t=u_t[b],
                v_t=v_t[b],
                a_t=a_t[b],
                F_t1=F_t1[b],
                theta_t=theta_batch[b],
                u_damp_ref=u_damp_batch[b],
                time_fn=time_fn,
            )
            for key, value in step_timing.items():
                timing[key] += float(value)
            u_out.append(u1)
            v_out.append(v1)
            a_out.append(a1)

        return torch.stack(u_out, dim=0), torch.stack(v_out, dim=0), torch.stack(a_out, dim=0), timing

    def newmark_step(
        self,
        *,
        u_t: torch.Tensor,
        v_t: torch.Tensor,
        a_t: torch.Tensor,
        F_t1: torch.Tensor,
        theta_t: Optional[torch.Tensor] = None,
        u_damp_ref: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u_t = torch.as_tensor(u_t, dtype=self.dtype, device=self.K0.device)
        v_t = torch.as_tensor(v_t, dtype=self.dtype, device=self.K0.device)
        a_t = torch.as_tensor(a_t, dtype=self.dtype, device=self.K0.device)
        F_t1 = torch.as_tensor(F_t1, dtype=self.dtype, device=self.K0.device)

        if u_t.ndim == 1 and v_t.ndim == 1 and a_t.ndim == 1 and F_t1.ndim == 1:
            return self._newmark_step_single(
                u_t=u_t,
                v_t=v_t,
                a_t=a_t,
                F_t1=F_t1,
                theta_t=theta_t,
                u_damp_ref=u_damp_ref,
            )

        if u_t.ndim != 2 or v_t.ndim != 2 or a_t.ndim != 2 or F_t1.ndim != 2:
            raise ValueError(
                "u_t, v_t, a_t, F_t1 must be either all 1D or all 2D tensors. "
                f"Got u={tuple(u_t.shape)}, v={tuple(v_t.shape)}, "
                f"a={tuple(a_t.shape)}, F={tuple(F_t1.shape)}."
            )

        B, D = int(u_t.shape[0]), int(u_t.shape[1])
        if int(v_t.shape[0]) != B or int(a_t.shape[0]) != B or int(F_t1.shape[0]) != B:
            raise ValueError("Batch size mismatch.")
        if int(v_t.shape[1]) != D or int(a_t.shape[1]) != D or int(F_t1.shape[1]) != D or D != int(self.n_dofs):
            raise ValueError(
                f"DOF dimension mismatch with n_dofs={self.n_dofs}: "
                f"u={tuple(u_t.shape)}, v={tuple(v_t.shape)}, a={tuple(a_t.shape)}, F={tuple(F_t1.shape)}."
            )

        if theta_t is None:
            theta_batch = [None for _ in range(B)]
        else:
            theta = torch.as_tensor(theta_t, dtype=self.dtype, device=self.K0.device)
            if theta.ndim == 1:
                theta_batch = [theta for _ in range(B)]
            elif theta.ndim == 2:
                if int(theta.shape[0]) != B:
                    raise ValueError(
                        f"Batch theta size mismatch: theta batch={theta.shape[0]}, state batch={B}."
                    )
                theta_batch = [theta[i] for i in range(B)]
            else:
                raise ValueError(f"theta_t must be None, 1D, or 2D, got shape={tuple(theta.shape)}.")
        if u_damp_ref is None:
            u_damp_batch = [None for _ in range(B)]
        else:
            u_damp = torch.as_tensor(u_damp_ref, dtype=self.dtype, device=self.K0.device)
            if u_damp.ndim == 1:
                u_damp_batch = [u_damp for _ in range(B)]
            elif u_damp.ndim == 2:
                if int(u_damp.shape[0]) != B:
                    raise ValueError(
                        f"Batch u_damp_ref size mismatch: u_damp_ref batch={u_damp.shape[0]}, state batch={B}."
                    )
                u_damp_batch = [u_damp[i] for i in range(B)]
            else:
                raise ValueError(f"u_damp_ref must be None, 1D, or 2D, got shape={tuple(u_damp.shape)}.")

        u_out = []
        v_out = []
        a_out = []
        for b in range(B):
            u1, v1, a1 = self._newmark_step_single(
                u_t=u_t[b],
                v_t=v_t[b],
                a_t=a_t[b],
                F_t1=F_t1[b],
                theta_t=theta_batch[b],
                u_damp_ref=u_damp_batch[b],
            )
            u_out.append(u1)
            v_out.append(v1)
            a_out.append(a1)

        return torch.stack(u_out, dim=0), torch.stack(v_out, dim=0), torch.stack(a_out, dim=0)
