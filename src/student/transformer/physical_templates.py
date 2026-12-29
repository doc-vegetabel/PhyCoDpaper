from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from src.student.base_full_order_builder import (
    apply_global_kappa_y_scale_to_k,
    build_base_student_full_order_mk,
)
from src.student.coupled_fem_builder import build_coupled_fem_matrices_6dof_degrees

XYTemplateMode = Literal["uniform", "root_to_tip", "tip_to_root"]


@dataclass
class PhysicalTemplateConfig:
    """K_x_template:
alpha_x x-bending

        K_xy_template:
alpha_xy x/y coupling residual
alpha_x-only

base K0 static corrected student
        Phi_base(s) = -initial_twist_deg(s)
        kappa_y_global_scale = 0.952"""

    blade_csv: str
    alpha_flap: float = 1.0
    alpha_edge: float = 1.0
    alpha_torsion: float = 1.0

    twist_column: str = "initial_twist_deg"
    phi_sign: float = -1.0
    rotate_mass: bool = False

    kappa_y_static_scale: float = 0.952
    kappa_y_scale_mode: str = "y_bending"

    # alpha_x template finite difference:
    # K_x_template = (S_x(1+delta) K0 S_x(1+delta) - K0) / delta
    x_delta_scale: float = 0.01
    x_scale_mode: str = "x_bending"

    # K_y_template is kept as a diagnostic directional shape. Force beta does
    # not use it directly; beta_force_y acts on physical Fy load components.
    y_delta_scale: float = 0.01
    y_scale_mode: str = "y_bending"

    # alpha_xy residual phi finite difference
    xy_template_mode: XYTemplateMode = "root_to_tip"
    xy_delta_phi_deg: float = 1.0

    enabled_params: str = "alpha_x"

    verbose: bool = True


@dataclass
class PhysicalTemplateBundle:
    """M0, K0:
static corrected student base matrices
K0 Phi_base static kappa_y_global_scale=0.952

    K_x_template:
alpha_x x-bending

    K_xy_template:
alpha_xy x/y coupling residual"""

    M0: np.ndarray
    K0: np.ndarray
    K_phi_unscaled: np.ndarray
    K_x_template: np.ndarray
    K_y_template: np.ndarray
    K_geo_x_template: np.ndarray
    K_geo_y_template: np.ndarray
    K_tip_x_template: np.ndarray
    K_tip_y_template: np.ndarray
    C_tip_x_template: np.ndarray
    C_tip_y_template: np.ndarray
    C_last5_x_template: np.ndarray
    C_last5_y_template: np.ndarray
    C_last5_xy_template: np.ndarray
    K_xy_template: np.ndarray
    phi_element_deg: np.ndarray
    metadata: dict[str, Any]

    def stiffness_template_dict(self) -> dict[str, np.ndarray]:
        return {
            "K_x_template": self.K_x_template,
            "K_y_template": self.K_y_template,
            "K_geo_x_template": self.K_geo_x_template,
            "K_geo_y_template": self.K_geo_y_template,
            "K_tip_x_template": self.K_tip_x_template,
            "K_tip_y_template": self.K_tip_y_template,
            "C_tip_x_template": self.C_tip_x_template,
            "C_tip_y_template": self.C_tip_y_template,
            "C_last5_x_template": self.C_last5_x_template,
            "C_last5_y_template": self.C_last5_y_template,
            "C_last5_xy_template": self.C_last5_xy_template,
            "K_xy_template": self.K_xy_template,
        }

    def summary(self) -> dict[str, Any]:
        shapes = {
            "M0": list(self.M0.shape),
            "K0": list(self.K0.shape),
            "K_phi_unscaled": list(self.K_phi_unscaled.shape),
            "K_x_template": list(self.K_x_template.shape),
            "K_y_template": list(self.K_y_template.shape),
            "K_geo_x_template": list(self.K_geo_x_template.shape),
            "K_geo_y_template": list(self.K_geo_y_template.shape),
            "K_tip_x_template": list(self.K_tip_x_template.shape),
            "K_tip_y_template": list(self.K_tip_y_template.shape),
            "C_tip_x_template": list(self.C_tip_x_template.shape),
            "C_tip_y_template": list(self.C_tip_y_template.shape),
            "C_last5_x_template": list(self.C_last5_x_template.shape),
            "C_last5_y_template": list(self.C_last5_y_template.shape),
            "C_last5_xy_template": list(self.C_last5_xy_template.shape),
            "K_xy_template": list(self.K_xy_template.shape),
            "phi_element_deg": list(self.phi_element_deg.shape),
        }

        norms = {
            "M0_fro": float(np.linalg.norm(self.M0)),
            "K0_fro": float(np.linalg.norm(self.K0)),
            "K_phi_unscaled_fro": float(np.linalg.norm(self.K_phi_unscaled)),
            "K_x_template_fro": float(np.linalg.norm(self.K_x_template)),
            "K_y_template_fro": float(np.linalg.norm(self.K_y_template)),
            "K_geo_x_template_fro": float(np.linalg.norm(self.K_geo_x_template)),
            "K_geo_y_template_fro": float(np.linalg.norm(self.K_geo_y_template)),
            "K_tip_x_template_fro": float(np.linalg.norm(self.K_tip_x_template)),
            "K_tip_y_template_fro": float(np.linalg.norm(self.K_tip_y_template)),
            "C_tip_x_template_fro": float(np.linalg.norm(self.C_tip_x_template)),
            "C_tip_y_template_fro": float(np.linalg.norm(self.C_tip_y_template)),
            "C_last5_x_template_fro": float(np.linalg.norm(self.C_last5_x_template)),
            "C_last5_y_template_fro": float(np.linalg.norm(self.C_last5_y_template)),
            "C_last5_xy_template_fro": float(np.linalg.norm(self.C_last5_xy_template)),
            "K_xy_template_fro": float(np.linalg.norm(self.K_xy_template)),
        }

        symmetry = {
            "K0_sym_max_abs": float(np.max(np.abs(self.K0 - self.K0.T))),
            "K_x_template_sym_max_abs": float(
                np.max(np.abs(self.K_x_template - self.K_x_template.T))
            ),
            "K_y_template_sym_max_abs": float(
                np.max(np.abs(self.K_y_template - self.K_y_template.T))
            ),
            "K_geo_x_template_sym_max_abs": float(
                np.max(np.abs(self.K_geo_x_template - self.K_geo_x_template.T))
            ),
            "K_geo_y_template_sym_max_abs": float(
                np.max(np.abs(self.K_geo_y_template - self.K_geo_y_template.T))
            ),
            "K_tip_x_template_sym_max_abs": float(
                np.max(np.abs(self.K_tip_x_template - self.K_tip_x_template.T))
            ),
            "K_tip_y_template_sym_max_abs": float(
                np.max(np.abs(self.K_tip_y_template - self.K_tip_y_template.T))
            ),
            "C_tip_x_template_sym_max_abs": float(
                np.max(np.abs(self.C_tip_x_template - self.C_tip_x_template.T))
            ),
            "C_tip_y_template_sym_max_abs": float(
                np.max(np.abs(self.C_tip_y_template - self.C_tip_y_template.T))
            ),
            "C_last5_x_template_sym_max_abs": float(
                np.max(np.abs(self.C_last5_x_template - self.C_last5_x_template.T))
            ),
            "C_last5_y_template_sym_max_abs": float(
                np.max(np.abs(self.C_last5_y_template - self.C_last5_y_template.T))
            ),
            "C_last5_xy_template_sym_max_abs": float(
                np.max(np.abs(self.C_last5_xy_template - self.C_last5_xy_template.T))
            ),
            "K_xy_template_sym_max_abs": float(
                np.max(np.abs(self.K_xy_template - self.K_xy_template.T))
            ),
        }

        return {
            "shapes": shapes,
            "norms": norms,
            "symmetry": symmetry,
            "metadata": self.metadata,
        }


def _as_float_matrix(x: Any, name: str) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"{name} must be a square matrix, got shape={arr.shape}.")
    return arr


def _symmetrize(K: np.ndarray) -> np.ndarray:
    return 0.5 * (K + K.T)


def _split_enabled_params(value: str) -> list[str]:
    return [p.strip() for p in str(value).replace(",", " ").split() if p.strip()]


def _validate_enabled_params(enabled_params: str) -> list[str]:
    names = _split_enabled_params(enabled_params)
    if not names:
        names = ["alpha_x"]
    allowed = {
        "alpha_x",
        "alpha_y",
        "alpha_xy",
        "beta_freq_slow_x",
        "beta_phase_slow_x",
        "beta_force_x",
        "beta_force_y",
        "beta_force_xy",
        "beta_force_yx",
        "beta_force_tip_x",
        "beta_force_tip_y",
        "beta_force_last5_x",
        "beta_force_last5_y",
        "beta_force_tail10_x",
        "beta_force_tail10_y",
        "beta_force_midtail_x",
        "beta_force_midtail_y",
        "beta_force_tail_quad_x",
        "beta_force_tail_quad_y",
        "beta_damp_tip_x",
        "beta_damp_tip_y",
        "beta_damp_last5_x",
        "beta_damp_last5_y",
        "beta_damp_last5_xy",
        "beta_geo_x",
        "beta_geo_y",
        "beta_geo_tip_x",
        "beta_geo_tip_y",
    }
    unknown = [n for n in names if n not in allowed]
    if unknown:
        raise ValueError(
            f"Unsupported enabled_params={names}. Supported templates are {sorted(allowed)}."
        )
    return names


def _build_direction_scale_vector(
    *,
    n_dofs: int,
    scale: float,
    mode: str,
) -> tuple[np.ndarray, list[int]]:
    """
    Build S diagonal for directional bending stiffness scaling.

    DOF convention per free node:
        [ux, uy, uz, rx, ry, rz]

    x_bending uses ux and ry.
    y_bending uses uy and rx.
    """
    if n_dofs % 6 != 0:
        raise ValueError(f"n_dofs must be divisible by 6, got {n_dofs}.")
    if scale <= 0.0 or not np.isfinite(scale):
        raise ValueError(f"scale must be positive finite, got {scale}.")

    n_nodes = n_dofs // 6
    mode = str(mode).lower()
    if mode == "x_bending":
        offsets = [0, 4]  # ux, ry
    elif mode == "ux_only":
        offsets = [0]
    elif mode == "y_bending":
        offsets = [1, 3]  # uy, rx
    elif mode == "uy_only":
        offsets = [1]
    else:
        raise ValueError(
            f"Unsupported scale mode={mode!r}. Expected x_bending, ux_only, y_bending, or uy_only."
        )

    indices: list[int] = []
    for i in range(n_nodes):
        for off in offsets:
            indices.append(6 * i + off)

    s = np.ones(n_dofs, dtype=np.float64)
    s[np.asarray(indices, dtype=np.int64)] = np.sqrt(float(scale))
    return s, indices


def _apply_directional_scale_to_k(
    K: np.ndarray,
    *,
    scale: float,
    mode: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    K = _as_float_matrix(K, "K")
    s, indices = _build_direction_scale_vector(n_dofs=K.shape[0], scale=float(scale), mode=str(mode))
    K_scaled = (s[:, None] * K) * s[None, :]
    info = {
        "enabled": True,
        "scale": float(scale),
        "scale_mode": str(mode),
        "num_scaled_dofs": int(len(indices)),
        "scaled_dof_indices": [int(i) for i in indices],
    }
    return _symmetrize(K_scaled), info


def _build_spanwise_weighted_template(
    K: np.ndarray,
    *,
    power: float = 2.0,
    normalize_to_source: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Build a tip-weighted geometric residual template from a directional K shape.

    The beta_geo path should not be collinear with the alpha stiffness template.
    We therefore apply a root-to-tip diagonal envelope to both sides of the
    operator.  The result stays symmetric and keeps the original directional
    physics, but it emphasizes large-deformation residuals in the outer span.
    """
    K = _as_float_matrix(K, "K")
    if K.shape[0] % 6 != 0:
        raise ValueError(f"K dof count must be divisible by 6, got {K.shape[0]}.")
    p = float(power)
    if not np.isfinite(p) or p <= 0.0:
        raise ValueError(f"power must be finite and positive, got {power}.")

    n_nodes = K.shape[0] // 6
    node_pos = (np.arange(n_nodes, dtype=np.float64) + 1.0) / float(n_nodes)
    node_weights = node_pos**p
    dof_weights = np.repeat(node_weights, 6)
    K_weighted = (dof_weights[:, None] * K) * dof_weights[None, :]
    K_weighted = _symmetrize(K_weighted)

    source_norm = float(np.linalg.norm(K))
    weighted_norm = float(np.linalg.norm(K_weighted))
    norm_scale = 1.0
    if bool(normalize_to_source) and source_norm > 0.0 and weighted_norm > 0.0:
        norm_scale = source_norm / weighted_norm
        K_weighted = K_weighted * norm_scale

    info = {
        "weight_profile": "root_to_tip_power",
        "power": p,
        "normalize_to_source": bool(normalize_to_source),
        "norm_scale": float(norm_scale),
        "node_weight_min": float(np.min(node_weights)),
        "node_weight_max": float(np.max(node_weights)),
        "source_fro": source_norm,
        "weighted_fro_before_norm": weighted_norm,
        "weighted_fro_after_norm": float(np.linalg.norm(K_weighted)),
    }
    return K_weighted, info


def _build_tip_local_template(
    K: np.ndarray,
    *,
    last_k: int = 5,
    power: float = 1.0,
    normalize_to_source: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Build a strongly tip-local force-shape template.

    Unlike the broader K_geo template, this masks most of the span and keeps a
    smooth ramp only on the last few nodes. It is intended for beta_geo_tip_*
    parameters whose residual has already been diagnosed as tip concentrated.
    """
    K = _as_float_matrix(K, "K")
    if K.shape[0] % 6 != 0:
        raise ValueError(f"K dof count must be divisible by 6, got {K.shape[0]}.")
    k = int(last_k)
    if k <= 0:
        raise ValueError(f"last_k must be positive, got {last_k}.")
    p = float(power)
    if not np.isfinite(p) or p <= 0.0:
        raise ValueError(f"power must be finite and positive, got {power}.")

    n_nodes = K.shape[0] // 6
    k = min(k, n_nodes)
    node_weights = np.zeros(n_nodes, dtype=np.float64)
    node_weights[-k:] = np.linspace(1.0 / float(k), 1.0, k, dtype=np.float64) ** p
    dof_weights = np.repeat(node_weights, 6)
    K_tip = (dof_weights[:, None] * K) * dof_weights[None, :]
    K_tip = _symmetrize(K_tip)

    source_norm = float(np.linalg.norm(K))
    tip_norm = float(np.linalg.norm(K_tip))
    norm_scale = 1.0
    if bool(normalize_to_source) and source_norm > 0.0 and tip_norm > 0.0:
        norm_scale = source_norm / tip_norm
        K_tip = K_tip * norm_scale

    info = {
        "weight_profile": "tip_last_k_ramp",
        "last_k": int(k),
        "power": p,
        "normalize_to_source": bool(normalize_to_source),
        "norm_scale": float(norm_scale),
        "node_weight_min": float(np.min(node_weights)),
        "node_weight_max": float(np.max(node_weights)),
        "node_weight_nonzero": int(np.count_nonzero(node_weights)),
        "source_fro": source_norm,
        "tip_fro_before_norm": tip_norm,
        "tip_fro_after_norm": float(np.linalg.norm(K_tip)),
    }
    return K_tip, info


def _build_component_dashpot_template(
    K_reference: np.ndarray,
    *,
    component: str,
    profile: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Build a positive-semidefinite local viscous dashpot template.

    The beta_damp parameters must be safe to scan with positive constants.  Do
    not reuse stiffness residual matrices directly here because they can be
    indefinite and behave like negative damping in some modes.  Instead we use a
    diagonal translational dashpot on ux/uy only, with local diagonal magnitudes
    taken from the positive base stiffness diagonal before the training builder
    applies the structural damping scale.
    """
    K = _as_float_matrix(K_reference, "K_reference")
    if K.shape[0] % 6 != 0:
        raise ValueError(f"K_reference dof count must be divisible by 6, got {K.shape[0]}.")
    comp = str(component).lower()
    if comp not in {"x", "y"}:
        raise ValueError(f"component must be 'x' or 'y', got {component!r}.")
    prof = str(profile).lower()
    if prof not in {"tip", "last5"}:
        raise ValueError(f"profile must be 'tip' or 'last5', got {profile!r}.")

    n_nodes = K.shape[0] // 6
    offset = 0 if comp == "x" else 1
    node_weights = np.zeros(n_nodes, dtype=np.float64)
    if prof == "tip":
        node_weights[-1] = 1.0
    else:
        k = min(5, n_nodes)
        node_weights[-k:] = np.linspace(1.0 / float(k), 1.0, k, dtype=np.float64)

    diag_ref = np.abs(np.diag(K)).astype(np.float64)
    template_diag = np.zeros(K.shape[0], dtype=np.float64)
    active_indices: list[int] = []
    for node, weight in enumerate(node_weights):
        if weight <= 0.0:
            continue
        idx = 6 * node + offset
        active_indices.append(int(idx))
        template_diag[idx] = float(weight) * max(float(diag_ref[idx]), 1.0e-12)

    C = np.diag(template_diag)
    C = _symmetrize(C)
    eig_min = float(np.min(np.linalg.eigvalsh(C))) if C.size else 0.0
    info = {
        "template_type": "component_diagonal_dashpot",
        "component": comp,
        "profile": prof,
        "active_dof_indices": active_indices,
        "node_weight_min": float(np.min(node_weights)),
        "node_weight_max": float(np.max(node_weights)),
        "node_weight_nonzero": int(np.count_nonzero(node_weights)),
        "diag_sum": float(np.sum(template_diag)),
        "fro": float(np.linalg.norm(C)),
        "eig_min": eig_min,
        "psd_by_construction": True,
    }
    return C, info


def _build_coupled_xy_dashpot_template(
    K_reference: np.ndarray,
    *,
    profile: str,
    sign: float = 1.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Build a positive-semidefinite x-y coupled local viscous dashpot template.

    This is the damping analogue of an xy coupling parameter, but it remains
    dissipative: each active node contributes an outer product of a local
    velocity direction sqrt(kx) ux + sign * sqrt(ky) uy.  A positive beta
    therefore adds damping in a coupled velocity direction instead of adding an
    indefinite off-diagonal matrix.
    """
    K = _as_float_matrix(K_reference, "K_reference")
    if K.shape[0] % 6 != 0:
        raise ValueError(f"K_reference dof count must be divisible by 6, got {K.shape[0]}.")
    prof = str(profile).lower()
    if prof not in {"tip", "last5"}:
        raise ValueError(f"profile must be 'tip' or 'last5', got {profile!r}.")
    sgn = 1.0 if float(sign) >= 0.0 else -1.0

    n_nodes = K.shape[0] // 6
    node_weights = np.zeros(n_nodes, dtype=np.float64)
    if prof == "tip":
        node_weights[-1] = 1.0
    else:
        k = min(5, n_nodes)
        node_weights[-k:] = np.linspace(1.0 / float(k), 1.0, k, dtype=np.float64)

    diag_ref = np.abs(np.diag(K)).astype(np.float64)
    C = np.zeros_like(K, dtype=np.float64)
    active_pairs: list[tuple[int, int]] = []
    eps = 1.0e-12
    for node, weight in enumerate(node_weights):
        if weight <= 0.0:
            continue
        ix = 6 * node + 0
        iy = 6 * node + 1
        active_pairs.append((int(ix), int(iy)))
        direction = np.zeros(K.shape[0], dtype=np.float64)
        direction[ix] = np.sqrt(max(float(diag_ref[ix]), eps))
        direction[iy] = sgn * np.sqrt(max(float(diag_ref[iy]), eps))
        C += float(weight) * np.outer(direction, direction)

    C = _symmetrize(C)
    eig_min = float(np.min(np.linalg.eigvalsh(C))) if C.size else 0.0
    info = {
        "template_type": "coupled_xy_psd_dashpot",
        "profile": prof,
        "sign": float(sgn),
        "active_dof_pairs": active_pairs,
        "node_weight_min": float(np.min(node_weights)),
        "node_weight_max": float(np.max(node_weights)),
        "node_weight_nonzero": int(np.count_nonzero(node_weights)),
        "diag_sum": float(np.sum(np.diag(C))),
        "fro": float(np.linalg.norm(C)),
        "eig_min": eig_min,
        "psd_by_construction": True,
    }
    return C, info


def _build_xy_delta_phi_profile_deg(
    *,
    n_elements: int,
    mode: XYTemplateMode,
    delta_phi_deg: float,
) -> np.ndarray:
    if n_elements <= 0:
        raise ValueError(f"n_elements must be positive, got {n_elements}.")

    delta = float(delta_phi_deg)
    if not np.isfinite(delta) or abs(delta) <= 0.0:
        raise ValueError(f"delta_phi_deg must be non-zero finite, got {delta_phi_deg}.")

    if mode == "uniform":
        return np.full(n_elements, delta, dtype=np.float64)
    if mode == "root_to_tip":
        return np.linspace(delta, 0.0, n_elements, dtype=np.float64)
    if mode == "tip_to_root":
        return np.linspace(0.0, delta, n_elements, dtype=np.float64)

    raise ValueError(
        f"Unsupported xy_template_mode={mode!r}. "
        "Expected one of: 'uniform', 'root_to_tip', 'tip_to_root'."
    )


def build_dynamic_stiffness_templates(cfg: PhysicalTemplateConfig) -> PhysicalTemplateBundle:
    """Transformer

        K0:
static corrected student
                Phi_base(s)=-initial_twist_deg(s)
                kappa_y_global_scale=0.952

        K_x_template:
                K_eff(t) = K0 + alpha_x(t) * K_x_template

        K_xy_template:
alpha_xy
                K_eff(t) = K0 + alpha_xy(t) * K_xy_template"""
    enabled_names = _validate_enabled_params(cfg.enabled_params)

    blade_csv = Path(cfg.blade_csv).resolve()
    if not blade_csv.exists():
        raise FileNotFoundError(f"blade_csv not found: {blade_csv}")

    if cfg.kappa_y_static_scale <= 0.0:
        raise ValueError(
            f"kappa_y_static_scale must be positive, got {cfg.kappa_y_static_scale}."
        )

    if abs(cfg.x_delta_scale) <= 0.0:
        raise ValueError(f"x_delta_scale must be non-zero, got {cfg.x_delta_scale}.")
    if 1.0 + float(cfg.x_delta_scale) <= 0.0:
        raise ValueError(f"1+x_delta_scale must be positive, got {1.0 + float(cfg.x_delta_scale)}.")
    if abs(cfg.y_delta_scale) <= 0.0:
        raise ValueError(f"y_delta_scale must be non-zero, got {cfg.y_delta_scale}.")
    if 1.0 + float(cfg.y_delta_scale) <= 0.0:
        raise ValueError(f"1+y_delta_scale must be positive, got {1.0 + float(cfg.y_delta_scale)}.")
    if abs(cfg.xy_delta_phi_deg) <= 0.0:
        raise ValueError(f"xy_delta_phi_deg must be non-zero, got {cfg.xy_delta_phi_deg}.")

    if bool(cfg.verbose):
        templates = []
        if "alpha_x" in enabled_names:
            templates.append("K_x_template")
        if "alpha_y" in enabled_names:
            templates.append("K_y_template")
        if "alpha_xy" in enabled_names:
            templates.append("K_xy_template")
        if "beta_freq_slow_x" in enabled_names:
            templates.append("K_x_template as beta_freq_slow_x")
        if "beta_phase_slow_x" in enabled_names:
            templates.append("K_x_template as beta_phase_slow_x")
        if "beta_force_x" in enabled_names:
            templates.append("force_x")
        if "beta_force_y" in enabled_names:
            templates.append("force_y")
        if "beta_force_xy" in enabled_names:
            templates.append("force_xy")
        if "beta_force_yx" in enabled_names:
            templates.append("force_yx")
        if "beta_force_tip_x" in enabled_names:
            templates.append("force_tip_x")
        if "beta_force_tip_y" in enabled_names:
            templates.append("force_tip_y")
        if "beta_force_last5_x" in enabled_names:
            templates.append("force_last5_x")
        if "beta_force_last5_y" in enabled_names:
            templates.append("force_last5_y")
        if "beta_force_tail10_x" in enabled_names:
            templates.append("force_tail10_x")
        if "beta_force_tail10_y" in enabled_names:
            templates.append("force_tail10_y")
        if "beta_force_midtail_x" in enabled_names:
            templates.append("force_midtail_x")
        if "beta_force_midtail_y" in enabled_names:
            templates.append("force_midtail_y")
        if "beta_force_tail_quad_x" in enabled_names:
            templates.append("force_tail_quad_x")
        if "beta_force_tail_quad_y" in enabled_names:
            templates.append("force_tail_quad_y")
        if "beta_damp_tip_x" in enabled_names:
            templates.append("C_tip_x_template")
        if "beta_damp_tip_y" in enabled_names:
            templates.append("C_tip_y_template")
        if "beta_damp_last5_x" in enabled_names:
            templates.append("C_last5_x_template")
        if "beta_damp_last5_y" in enabled_names:
            templates.append("C_last5_y_template")
        if "beta_damp_last5_xy" in enabled_names:
            templates.append("C_last5_xy_template")
        if "beta_geo_x" in enabled_names:
            templates.append("K_geo_x_template gated by last5 x deformation")
        if "beta_geo_y" in enabled_names:
            templates.append("K_geo_y_template gated by last5 y deformation")
        if "beta_geo_tip_x" in enabled_names:
            templates.append("K_tip_x_template gated by tip x deformation")
        if "beta_geo_tip_y" in enabled_names:
            templates.append("K_tip_y_template gated by tip y deformation")
        print()
        print("[Physical Templates Enabled Params]")
        print(f"  enabled_param_names = {enabled_names}")
        print(f"  dynamic templates   = {templates}")

    # ------------------------------------------------------------------
    # 1. Static corrected student:
    #       K0 = S_y(0.952) K_phi S_y(0.952)
    # ------------------------------------------------------------------
    base = build_base_student_full_order_mk(
        blade_csv=blade_csv,
        model_name="physical_template_static_corrected_student_alpha_x_alpha_xy",
        alpha_flap=float(cfg.alpha_flap),
        alpha_edge=float(cfg.alpha_edge),
        alpha_torsion=float(cfg.alpha_torsion),
        twist_column=str(cfg.twist_column),
        phi_sign=float(cfg.phi_sign),
        rotate_mass=bool(cfg.rotate_mass),
        use_kappa_y_global_scale=True,
        kappa_y_global_scale=float(cfg.kappa_y_static_scale),
        kappa_y_scale_mode=str(cfg.kappa_y_scale_mode),
        verbose=bool(cfg.verbose),
    )

    model = base["model"]
    M0 = _as_float_matrix(base["M"], "M0")
    K0 = _as_float_matrix(base["K"], "K0")
    phi_element_deg = np.asarray(base["phi_element_deg"], dtype=np.float64)

    if "K_phi_unscaled" not in base:
        raise KeyError(
            "build_base_student_full_order_mk(...) must return 'K_phi_unscaled'. "
            "base_full_order_builder.py static kappa_y_global_scale"
        )

    K_phi_unscaled = _as_float_matrix(base["K_phi_unscaled"], "K_phi_unscaled")

    # ------------------------------------------------------------------
    # 2. K_x_template: x-bending directional scale finite difference around K0.
    # ------------------------------------------------------------------
    x_delta = float(cfg.x_delta_scale)
    K_x_perturbed, x_scale_info = _apply_directional_scale_to_k(
        K0,
        scale=1.0 + x_delta,
        mode=str(cfg.x_scale_mode),
    )
    K_x_template = (K_x_perturbed - K0) / x_delta
    K_x_template = _symmetrize(K_x_template)

    # ------------------------------------------------------------------
    # 2b. K_y_template: y-bending stiffness-shape finite difference.
    #     It is not used as an alpha stiffness correction in the first beta
    #     experiment; it only supplies the physical shape for C_y_template.
    # ------------------------------------------------------------------
    y_delta = float(cfg.y_delta_scale)
    K_y_perturbed, y_scale_info = _apply_directional_scale_to_k(
        K0,
        scale=1.0 + y_delta,
        mode=str(cfg.y_scale_mode),
    )
    K_y_template = (K_y_perturbed - K0) / y_delta
    K_y_template = _symmetrize(K_y_template)

    # ------------------------------------------------------------------
    # 2c. K_geo_*_template: independent tip-weighted templates for large
    #     deformation internal-force residuals.  These keep beta_geo from
    #     being exactly collinear with alpha_x/K_y diagnostic directions.
    # ------------------------------------------------------------------
    K_geo_x_template, geo_x_info = _build_spanwise_weighted_template(
        K_x_template,
        power=2.0,
        normalize_to_source=True,
    )
    K_geo_y_template, geo_y_info = _build_spanwise_weighted_template(
        K_y_template,
        power=2.0,
        normalize_to_source=True,
    )
    K_tip_x_template, tip_x_info = _build_tip_local_template(
        K_x_template,
        last_k=5,
        power=1.0,
        normalize_to_source=True,
    )
    K_tip_y_template, tip_y_info = _build_tip_local_template(
        K_y_template,
        last_k=5,
        power=1.0,
        normalize_to_source=True,
    )
    C_tip_x_template, damp_tip_x_info = _build_component_dashpot_template(
        K0,
        component="x",
        profile="tip",
    )
    C_tip_y_template, damp_tip_y_info = _build_component_dashpot_template(
        K0,
        component="y",
        profile="tip",
    )
    C_last5_x_template, damp_last5_x_info = _build_component_dashpot_template(
        K0,
        component="x",
        profile="last5",
    )
    C_last5_y_template, damp_last5_y_info = _build_component_dashpot_template(
        K0,
        component="y",
        profile="last5",
    )
    C_last5_xy_template, damp_last5_xy_info = _build_coupled_xy_dashpot_template(
        K0,
        profile="last5",
        sign=1.0,
    )

    # ------------------------------------------------------------------
    # 3. K_xy_template: residual phi profile finite difference around K0.
    # ------------------------------------------------------------------
    n_elements = int(phi_element_deg.shape[0])
    delta_phi_profile_deg = _build_xy_delta_phi_profile_deg(
        n_elements=n_elements,
        mode=cfg.xy_template_mode,
        delta_phi_deg=float(cfg.xy_delta_phi_deg),
    )

    phi_perturbed_deg = phi_element_deg + delta_phi_profile_deg

    _M_xy, K_phi_xy_perturbed, fem_info_xy = build_coupled_fem_matrices_6dof_degrees(
        model,
        section_params=None,
        phi_deg=phi_perturbed_deg,
        alpha_flap=float(cfg.alpha_flap),
        alpha_edge=float(cfg.alpha_edge),
        alpha_torsion=float(cfg.alpha_torsion),
        rotate_mass=bool(cfg.rotate_mass),
        return_full=True,
    )

    K_phi_xy_perturbed = _as_float_matrix(K_phi_xy_perturbed, "K_phi_xy_perturbed")

    # K static kappa_y scale K0
    K_xy_perturbed, kappa_y_xy_info = apply_global_kappa_y_scale_to_k(
        K_phi_xy_perturbed,
        kappa_y_scale=float(cfg.kappa_y_static_scale),
        scale_mode=str(cfg.kappa_y_scale_mode),
    )
    K_xy_perturbed = _as_float_matrix(K_xy_perturbed, "K_xy_perturbed")

    delta_phi_rad = np.deg2rad(float(cfg.xy_delta_phi_deg))
    K_xy_template = (K_xy_perturbed - K0) / float(delta_phi_rad)
    K_xy_template = _symmetrize(K_xy_template)

    metadata: dict[str, Any] = {
        "template_type": "dynamic_stiffness_templates_alpha_x_alpha_xy",
        "config": asdict(cfg),
        "enabled_param_names_resolved": enabled_names,
        "blade_csv": str(blade_csv),
        "n_dofs": int(K0.shape[0]),
        "n_elements": n_elements,
        "base_definition": {
            "Phi_base": "-initial_twist_deg",
            "phi_sign": float(cfg.phi_sign),
            "rotate_mass": bool(cfg.rotate_mass),
            "kappa_y_global_scale": float(cfg.kappa_y_static_scale),
            "kappa_y_scale_mode": str(cfg.kappa_y_scale_mode),
            "note": "kappa_y_global_scale is static base correction, not Transformer dynamic alpha_y.",
        },
        "K_x_template": {
            "meaning": (
                "dK / d alpha_x, where alpha_x is an x-bending directional stiffness residual; "
                "K_eff(t)=K0+alpha_x(t)*K_x_template. Positive alpha_x increases ux/ry effective stiffness."
            ),
            "x_delta_scale": float(cfg.x_delta_scale),
            "x_scale_mode": str(cfg.x_scale_mode),
            "x_scale_info": x_scale_info,
        },
        "K_y_template": {
            "meaning": (
                "y-bending stiffness-shape diagnostic template. Force beta does not use it directly; "
                "beta_force_y scales physical Fy load components in the Newmark right-hand side."
            ),
            "y_delta_scale": float(cfg.y_delta_scale),
            "y_scale_mode": str(cfg.y_scale_mode),
            "y_scale_info": y_scale_info,
        },
        "K_geo_x_template": {
            "meaning": (
                "tip-weighted x-bending geometric residual template for beta_geo_x. It is derived "
                "from K_x_template as W*K_x_template*W with a root-to-tip quadratic envelope and "
                "Frobenius normalization, so beta_geo_x remains physically x-bending-related but "
                "is not collinear with alpha_x's linear stiffness template."
            ),
            "geo_x_info": geo_x_info,
        },
        "K_geo_y_template": {
            "meaning": (
                "tip-weighted y-bending geometric residual template for beta_geo_y. It is derived "
                "from K_y_template with the same root-to-tip quadratic envelope and normalization."
            ),
            "geo_y_info": geo_y_info,
        },
        "K_tip_x_template": {
            "meaning": (
                "strongly tip-local x-bending nonlinear force template for beta_geo_tip_x. It masks "
                "K_x_template to the last five blade nodes with a smooth root-to-tip ramp, then "
                "Frobenius-normalizes to the source template scale. The dynamic core applies local "
                "tip-component force normalization for this template."
            ),
            "tip_x_info": tip_x_info,
        },
        "K_tip_y_template": {
            "meaning": (
                "strongly tip-local y-bending nonlinear force template for beta_geo_tip_y. It masks "
                "K_y_template to the last five blade nodes with a smooth ramp and uses local tip "
                "force normalization in the dynamic core."
            ),
            "tip_y_info": tip_y_info,
        },
        "force_beta": {
            "meaning": (
                "beta_force_x/y are dimensionless equivalent-load amplitude corrections. "
                "They scale only physical Fx/Fy nodal load components in the Newmark right-hand side "
                "and do not create dynamic damping templates. beta_force_xy/yx add small cross-load "
                "projection terms, beta_force_tip_x/y use a quadratic root-to-tip profile, "
                "beta_force_last5_x/y use a tail-local last-five-node profile, beta_force_tail10_x/y "
                "use a broader ten-node tail profile, beta_force_midtail_x/y use a smooth "
                "mid-to-tail profile, and beta_force_tail_quad_x/y use a quadratic tail-local "
                "profile for peak envelope errors."
            ),
        },
        "beta_geo": {
            "meaning": (
                "beta_geo_x/y and beta_geo_tip_x/y are state-gated nonlinear internal-force "
                "residuals for large-deformation amplitude errors. beta_geo_x/y use broader "
                "tip-weighted K_geo_x/K_geo_y templates and last5-span gates; beta_geo_tip_x/y use "
                "strongly tip-local K_tip_x/K_tip_y templates and tip-only gates. They are applied "
                "explicitly on the restoring-force side and are not added to K_eff. Frequency and "
                "phase no-regression guards still remain active because the nonlinear force can "
                "affect the rollout."
            ),
        },
        "beta_damp": {
            "meaning": (
                "beta_damp_tip_x/y and beta_damp_last5_x/y are dynamic viscous-damping "
                "templates. beta_damp_last5_xy is a positive-semidefinite coupled x-y "
                "dashpot, constructed as local outer products of coupled ux/uy velocity "
                "directions. Magnitudes are derived from the positive base stiffness "
                "diagonal and then scaled by the same structural damping coefficient used "
                "for C0 before entering the Newmark core. Positive theta increases local "
                "velocity-proportional dissipation and should primarily reduce amplitude "
                "envelopes while preserving alpha's stiffness-based phase correction."
            ),
            "tip_x_info": damp_tip_x_info,
            "tip_y_info": damp_tip_y_info,
            "last5_x_info": damp_last5_x_info,
            "last5_y_info": damp_last5_y_info,
            "last5_xy_info": damp_last5_xy_info,
        },
        "K_xy_template": {
            "meaning": (
                "dK / d alpha_xy, where alpha_xy is global residual phi amplitude "
                "in radians; K_eff(t)=K0+alpha_xy(t)*K_xy_template"
            ),
            "xy_template_mode": str(cfg.xy_template_mode),
            "xy_delta_phi_deg": float(cfg.xy_delta_phi_deg),
            "xy_delta_phi_rad": float(delta_phi_rad),
            "delta_phi_profile_deg_min": float(np.min(delta_phi_profile_deg)),
            "delta_phi_profile_deg_max": float(np.max(delta_phi_profile_deg)),
            "fem_info_xy": fem_info_xy,
            "kappa_y_xy_info": kappa_y_xy_info,
        },
    }

    return PhysicalTemplateBundle(
        M0=M0,
        K0=K0,
        K_phi_unscaled=K_phi_unscaled,
        K_x_template=K_x_template,
        K_y_template=K_y_template,
        K_geo_x_template=K_geo_x_template,
        K_geo_y_template=K_geo_y_template,
        K_tip_x_template=K_tip_x_template,
        K_tip_y_template=K_tip_y_template,
        C_tip_x_template=C_tip_x_template,
        C_tip_y_template=C_tip_y_template,
        C_last5_x_template=C_last5_x_template,
        C_last5_y_template=C_last5_y_template,
        C_last5_xy_template=C_last5_xy_template,
        K_xy_template=K_xy_template,
        phi_element_deg=phi_element_deg,
        metadata=metadata,
    )
