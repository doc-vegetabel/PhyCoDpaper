from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Sequence

PhysicalTarget = Literal["K", "C", "F", "M", "G", "Q"]


@dataclass(frozen=True)
class PhysicalParameterSpec:
    """alpha_x x-bending

Transformer
Transformer
full-order MCK / Newmark
theta=0 static corrected student"""

    name: str
    dim: int
    target: PhysicalTarget
    max_abs: float
    template_name: str | None
    description: str
    enabled_by_default: bool = False
    smooth_weight: float = 1.0
    amplitude_weight: float = 1.0

    def __post_init__(self) -> None:
        if self.dim <= 0:
            raise ValueError(f"Parameter {self.name!r} dim must be positive, got {self.dim}.")
        if self.max_abs <= 0.0:
            raise ValueError(f"Parameter {self.name!r} max_abs must be positive, got {self.max_abs}.")


def build_default_physical_parameter_specs() -> dict[str, PhysicalParameterSpec]:
    """alpha_x:
x-bending

    alpha_xy:

        Phi_base(s) = -initial_twist_deg(s)
        kappa_y_global_scale = 0.952"""
    return {
        "alpha_x": PhysicalParameterSpec(
            name="alpha_x",
            dim=1,
            target="K",
            max_abs=0.15,
            template_name="K_x_template",
            description=(
                "x-bending static corrected student K0"
                "ux/ry x /"
            ),
            enabled_by_default=True,
            smooth_weight=1.0,
            amplitude_weight=1.0,
        ),
        "alpha_y": PhysicalParameterSpec(
            name="alpha_y",
            dim=1,
            target="K",
            max_abs=0.10,
            template_name="K_y_template",
            description=(
                "Global y-bending dynamic stiffness residual. Unlike beta_damp_last5_y, "
                "this acts on K_eff rather than C_eff, so it can correct y frequency, "
                "phase, and envelope errors without relying on dissipative damping."
            ),
            enabled_by_default=False,
            smooth_weight=1.0,
            amplitude_weight=1.0,
        ),
        "alpha_xy": PhysicalParameterSpec(
            name="alpha_xy",
            dim=1,
            target="K",
            max_abs=0.06,
            template_name="K_xy_template",
            description=(
                "x/y Phi_base(s)=-initial_twist_deg(s)"
                "static kappa_y_global_scale=0.952 coupling residual"
                "alpha_x alpha_x"
            ),
            enabled_by_default=False,
            smooth_weight=1.0,
            amplitude_weight=1.0,
        ),
        "beta_freq_slow_x": PhysicalParameterSpec(
            name="beta_freq_slow_x",
            dim=1,
            target="K",
            max_abs=0.60,
            template_name="K_x_template",
            description=(
                "Slow large-response x effective-frequency drift correction. It uses the same "
                "x-bending stiffness shape as alpha_x, but is a separate beta row intended to "
                "be trained after a frozen mainfull alpha checkpoint. The alpha rows preserve "
                "the full-data baseline; beta_freq_slow_x only learns the late large-deformation "
                "frequency/phase residual."
            ),
            enabled_by_default=False,
            smooth_weight=2.0,
            amplitude_weight=2.0,
        ),
        "beta_phase_slow_x": PhysicalParameterSpec(
            name="beta_phase_slow_x",
            dim=1,
            target="K",
            max_abs=0.60,
            template_name="K_x_template",
            description=(
                "Large-deformation x phase-drift correction trained after the frozen mainfull "
                "alpha checkpoint. It uses the K_x_template shape but is gated by an alpha/mainfull "
                "response window so it does not overwrite the ordinary alpha phase baseline."
            ),
            enabled_by_default=False,
            smooth_weight=2.0,
            amplitude_weight=2.0,
        ),
        "beta_force_x": PhysicalParameterSpec(
            name="beta_force_x",
            dim=1,
            target="F",
            max_abs=0.50,
            template_name="force_x",
            description=(
                "Dimensionless x-load amplitude correction. It does not change M, C, or K; "
                "the Newmark core uses F_eff(t)=F(t)+g_x(u_t)*beta_force_x(t)*P_x*F(t), where P_x "
                "selects nodal Fx degrees of freedom. This targets equivalent load-projection "
                "and geometric-nonlinear amplitude residuals while preserving the alpha stiffness "
                "frequency/phase mechanism. The response gate g_x is disabled unless configured."
            ),
            enabled_by_default=False,
            smooth_weight=1.0,
            amplitude_weight=1.0,
        ),
        "beta_force_y": PhysicalParameterSpec(
            name="beta_force_y",
            dim=1,
            target="F",
            max_abs=0.50,
            template_name="force_y",
            description=(
                "Dimensionless y-load amplitude correction. It does not change M, C, or K; "
                "the Newmark core uses F_eff(t)=F(t)+g_y(u_t)*beta_force_y(t)*P_y*F(t), where P_y "
                "selects nodal Fy degrees of freedom. This gives beta a direct amplitude lever "
                "for Euler-Bernoulli versus geometrically exact load/response mismatch. The "
                "response gate g_y is disabled unless configured."
            ),
            enabled_by_default=False,
            smooth_weight=1.0,
            amplitude_weight=1.0,
        ),
        "beta_force_xy": PhysicalParameterSpec(
            name="beta_force_xy",
            dim=1,
            target="F",
            max_abs=0.25,
            template_name="force_xy",
            description=(
                "Dimensionless cross-load projection from physical Fy into effective Fx. "
                "It represents a small geometry/twist/follower-load projection residual: "
                "F_eff_x(t) += beta_force_xy(t)*F_y(t). It leaves M, C, and K unchanged."
            ),
            enabled_by_default=False,
            smooth_weight=1.0,
            amplitude_weight=1.0,
        ),
        "beta_force_yx": PhysicalParameterSpec(
            name="beta_force_yx",
            dim=1,
            target="F",
            max_abs=0.25,
            template_name="force_yx",
            description=(
                "Dimensionless cross-load projection from physical Fx into effective Fy. "
                "It lets beta model load-direction mismatch between the Euler-Bernoulli student "
                "and the geometrically exact teacher without changing alpha stiffness parameters."
            ),
            enabled_by_default=False,
            smooth_weight=1.0,
            amplitude_weight=1.0,
        ),
        "beta_force_tip_x": PhysicalParameterSpec(
            name="beta_force_tip_x",
            dim=1,
            target="F",
            max_abs=0.50,
            template_name="force_tip_x",
            description=(
                "Tip-weighted x-load amplitude correction. It scales Fx with a root-to-tip "
                "quadratic profile so beta can target late/tip amplitude errors without applying "
                "the same correction to the whole span."
            ),
            enabled_by_default=False,
            smooth_weight=1.0,
            amplitude_weight=1.0,
        ),
        "beta_force_tip_y": PhysicalParameterSpec(
            name="beta_force_tip_y",
            dim=1,
            target="F",
            max_abs=0.50,
            template_name="force_tip_y",
            description=(
                "Tip-weighted y-load amplitude correction. It scales Fy with a root-to-tip "
                "quadratic profile, giving y-amplitude training a more local lever than the "
                "global beta_force_y coefficient."
            ),
            enabled_by_default=False,
            smooth_weight=1.0,
            amplitude_weight=1.0,
        ),
        "beta_force_last5_x": PhysicalParameterSpec(
            name="beta_force_last5_x",
            dim=1,
            target="F",
            max_abs=0.50,
            template_name="force_last5_x",
            description=(
                "Last-five-node x-load amplitude correction. It applies a tail-local linear "
                "profile over the last five blade nodes, giving beta a broader distributed "
                "lever than beta_force_tip_x without using a full-span load correction."
            ),
            enabled_by_default=False,
            smooth_weight=1.0,
            amplitude_weight=1.0,
        ),
        "beta_force_last5_y": PhysicalParameterSpec(
            name="beta_force_last5_y",
            dim=1,
            target="F",
            max_abs=0.50,
            template_name="force_last5_y",
            description=(
                "Last-five-node y-load amplitude correction. It applies a tail-local linear "
                "profile over the last five blade nodes, complementing beta_force_tip_y for "
                "distributed tip-region envelope errors."
            ),
            enabled_by_default=False,
            smooth_weight=1.0,
            amplitude_weight=1.0,
        ),
        "beta_force_tail10_x": PhysicalParameterSpec(
            name="beta_force_tail10_x",
            dim=1,
            target="F",
            max_abs=0.50,
            template_name="force_tail10_x",
            description=(
                "Tail-ten-node x-load amplitude correction. It spreads the correction over a "
                "wider tail region than beta_force_last5_x so beta can reduce large envelope "
                "errors without relying only on a very tip-local force."
            ),
            enabled_by_default=False,
            smooth_weight=1.0,
            amplitude_weight=1.0,
        ),
        "beta_force_tail10_y": PhysicalParameterSpec(
            name="beta_force_tail10_y",
            dim=1,
            target="F",
            max_abs=0.50,
            template_name="force_tail10_y",
            description=(
                "Tail-ten-node y-load amplitude correction. It complements beta_force_last5_y "
                "with a broader distributed tail lever for large-response envelope errors."
            ),
            enabled_by_default=False,
            smooth_weight=1.0,
            amplitude_weight=1.0,
        ),
        "beta_force_midtail_x": PhysicalParameterSpec(
            name="beta_force_midtail_x",
            dim=1,
            target="F",
            max_abs=0.50,
            template_name="force_midtail_x",
            description=(
                "Mid-to-tail x-load amplitude correction. It uses a smooth half-span-to-tip "
                "profile to capture envelope errors whose spatial signature is broader than "
                "the last few nodes."
            ),
            enabled_by_default=False,
            smooth_weight=1.0,
            amplitude_weight=1.0,
        ),
        "beta_force_midtail_y": PhysicalParameterSpec(
            name="beta_force_midtail_y",
            dim=1,
            target="F",
            max_abs=0.50,
            template_name="force_midtail_y",
            description=(
                "Mid-to-tail y-load amplitude correction. It gives y-amplitude training a "
                "broad smooth lever between global beta_force_y and local tail profiles."
            ),
            enabled_by_default=False,
            smooth_weight=1.0,
            amplitude_weight=1.0,
        ),
        "beta_force_tail_quad_x": PhysicalParameterSpec(
            name="beta_force_tail_quad_x",
            dim=1,
            target="F",
            max_abs=0.50,
            template_name="force_tail_quad_x",
            description=(
                "Quadratic tail x-load amplitude correction. It is tail-local like tail10, "
                "but more tip-weighted, helping reduce peak envelope errors while remaining "
                "less singular than beta_force_tip_x."
            ),
            enabled_by_default=False,
            smooth_weight=1.0,
            amplitude_weight=1.0,
        ),
        "beta_force_tail_quad_y": PhysicalParameterSpec(
            name="beta_force_tail_quad_y",
            dim=1,
            target="F",
            max_abs=0.50,
            template_name="force_tail_quad_y",
            description=(
                "Quadratic tail y-load amplitude correction. It targets tip-region peak "
                "envelope errors with a smooth tail-local quadratic load profile."
            ),
            enabled_by_default=False,
            smooth_weight=1.0,
            amplitude_weight=1.0,
        ),
        "beta_damp_tip_x": PhysicalParameterSpec(
            name="beta_damp_tip_x",
            dim=1,
            target="C",
            max_abs=1.20e-4,
            template_name="C_tip_x_template",
            description=(
                "Tip-local x viscous damping correction. It adds a velocity-proportional "
                "damping template to C_eff, giving beta a direct physical envelope-control "
                "lever without moving the alpha stiffness phase mechanism."
            ),
            enabled_by_default=False,
            smooth_weight=1.0,
            amplitude_weight=1.0,
        ),
        "beta_damp_last5_x": PhysicalParameterSpec(
            name="beta_damp_last5_x",
            dim=1,
            target="C",
            max_abs=2.50e-4,
            template_name="C_last5_x_template",
            description=(
                "Last-five-node x viscous damping correction. It distributes extra x "
                "dissipation over the blade tail so envelope errors can be reduced with "
                "less tip-singular actuation than beta_damp_tip_x. The wider bound covers "
                "the alpha-only wide-mask calibration regime where large-response cases needed "
                "roughly 1e-4 to 2e-4 damping to remove most envelope over-amplitude."
            ),
            enabled_by_default=False,
            smooth_weight=1.0,
            amplitude_weight=1.0,
        ),
        "beta_damp_tip_y": PhysicalParameterSpec(
            name="beta_damp_tip_y",
            dim=1,
            target="C",
            max_abs=1.00e-4,
            template_name="C_tip_y_template",
            description=(
                "Tip-local y viscous damping correction. The range is deliberately "
                "smaller than x because calibration runs showed y envelope correction has "
                "stronger waveform/MSE side effects."
            ),
            enabled_by_default=False,
            smooth_weight=1.0,
            amplitude_weight=1.0,
        ),
        "beta_damp_last5_y": PhysicalParameterSpec(
            name="beta_damp_last5_y",
            dim=1,
            target="C",
            max_abs=5.00e-5,
            template_name="C_last5_y_template",
            description=(
                "Last-five-node y viscous damping correction, complementing beta_damp_tip_y "
                "with a broader tail-region dissipation profile."
            ),
            enabled_by_default=False,
            smooth_weight=1.0,
            amplitude_weight=1.0,
        ),
        "beta_damp_last5_xy": PhysicalParameterSpec(
            name="beta_damp_last5_xy",
            dim=1,
            target="C",
            max_abs=1.20e-4,
            template_name="C_last5_xy_template",
            description=(
                "Last-five-node coupled x-y viscous damping correction. The template is "
                "positive-semidefinite by construction and dissipates the coupled local "
                "velocity direction rather than adding an indefinite off-diagonal damping "
                "matrix. It is intended as the beta damping analogue of alpha_xy."
            ),
            enabled_by_default=False,
            smooth_weight=1.0,
            amplitude_weight=1.0,
        ),
        "beta_geo_x": PhysicalParameterSpec(
            name="beta_geo_x",
            dim=1,
            target="Q",
            max_abs=3.00,
            template_name="K_geo_x_template",
            description=(
                "Large-deformation x nonlinear internal-force residual. The dynamic core applies it "
                "explicitly as f_geo_x=beta_geo_x(t)*g_x(u_t)*K_geo_x_template*u_t on the "
                "restoring-force side, rather than adding it to K_eff. K_geo_x_template is a "
                "tip-weighted x-bending residual shape, so beta_geo_x is not collinear with "
                "alpha_x's linear K_x_template. Positive beta_geo_x adds hardening-like restoring "
                "force only in large-deformation windows. The wider bound is based on constant "
                "beta_geo_x scans where values around 2-3 were needed to noticeably reduce "
                "large-response tip/last5 amplitude error after MAIN-ALPHA."
            ),
            enabled_by_default=False,
            smooth_weight=1.0,
            amplitude_weight=1.0,
        ),
        "beta_geo_y": PhysicalParameterSpec(
            name="beta_geo_y",
            dim=1,
            target="Q",
            max_abs=2.00,
            template_name="K_geo_y_template",
            description=(
                "Large-deformation y nonlinear internal-force residual. It uses a bounded "
                "y-displacement gate and a tip-weighted K_geo_y_template. The bound is wider than "
                "early beta trials so simultaneous x/y beta_geo training can express meaningful "
                "tip/last5 amplitude corrections instead of staying near the alpha-only response."
            ),
            enabled_by_default=False,
            smooth_weight=1.0,
            amplitude_weight=1.0,
        ),
        "beta_geo_tip_x": PhysicalParameterSpec(
            name="beta_geo_tip_x",
            dim=1,
            target="Q",
            max_abs=3.00,
            template_name="K_tip_x_template",
            description=(
                "Tip-local x large-deformation nonlinear internal-force residual. It uses the "
                "K_tip_x_template force shape and gates only with the blade-tip x response instead "
                "of the last5-span response. The dynamic core normalizes this term with local tip "
                "force RMS, giving beta a sharper lever for alpha-only amplitude envelope errors "
                "that concentrate near the tip while keeping alpha_x/alpha_xy responsible for "
                "frequency and phase."
            ),
            enabled_by_default=False,
            smooth_weight=1.0,
            amplitude_weight=1.0,
        ),
        "beta_geo_tip_y": PhysicalParameterSpec(
            name="beta_geo_tip_y",
            dim=1,
            target="Q",
            max_abs=2.00,
            template_name="K_tip_y_template",
            description=(
                "Tip-local y large-deformation nonlinear internal-force residual. It uses "
                "K_tip_y_template and opens from the blade-tip y response, allowing y amplitude "
                "correction to focus on the diagnosed tip envelope residual instead of applying "
                "one broad last5-span beta_geo_y coefficient."
            ),
            enabled_by_default=False,
            smooth_weight=1.0,
            amplitude_weight=1.0,
        ),
    }


def _split_enabled_params(value: str) -> list[str]:
    """Physics-embedded structural dynamics module component."""
    items: list[str] = []
    for chunk in value.replace(",", " ").split():
        name = chunk.strip()
        if name:
            items.append(name)
    return items


def _normalize_enabled_params(
    enabled_params: str | Sequence[str] | None,
    *,
    all_specs: dict[str, PhysicalParameterSpec],
) -> list[str]:
    if enabled_params is None:
        names = [name for name, spec in all_specs.items() if spec.enabled_by_default]
    elif isinstance(enabled_params, str):
        names = _split_enabled_params(enabled_params)
    else:
        names = []
        for item in enabled_params:
            names.extend(_split_enabled_params(str(item)))

    if not names:
        raise ValueError(
            f"enabled_params is empty. Supported parameters: {list(all_specs.keys())}."
        )

    unknown = [name for name in names if name not in all_specs]
    if unknown:
        raise KeyError(
            f"Unknown physical parameter(s): {unknown}. "
            f"Supported parameters: {list(all_specs.keys())}. "
            "Use --enabled-params alpha_x,alpha_xy,beta_force_x,beta_force_y "
            "for the force-amplitude beta experiment, or alpha_x,alpha_xy,beta_geo_x "
            "for the large-deformation nonlinear internal-force beta experiment. "
            "Use alpha_x,alpha_xy,beta_geo_tip_x,beta_geo_tip_y for tip-local beta tests."
        )

    out: list[str] = []
    seen: set[str] = set()
    for name in names:
        if name not in seen:
            out.append(name)
            seen.add(name)

    return out


class PhysicalParameterRegistry:
    """enabled_params = ["alpha_x"]
        total_dim = 1

        enabled_params = ["alpha_x", "alpha_xy"]"""

    def __init__(
        self,
        enabled_params: str | Sequence[str] | None = None,
        specs: dict[str, PhysicalParameterSpec] | None = None,
    ) -> None:
        self.specs_all = specs or build_default_physical_parameter_specs()
        self.enabled_names = _normalize_enabled_params(enabled_params, all_specs=self.specs_all)

        self.specs_enabled: dict[str, PhysicalParameterSpec] = {
            name: self.specs_all[name]
            for name in self.enabled_names
        }

        self._slices: dict[str, slice] = {}
        start = 0
        for name in self.enabled_names:
            dim = int(self.specs_all[name].dim)
            self._slices[name] = slice(start, start + dim)
            start += dim

        self.total_dim = int(start)

    @property
    def names(self) -> list[str]:
        return list(self.enabled_names)

    @property
    def slices(self) -> dict[str, slice]:
        return dict(self._slices)

    def get_spec(self, name: str) -> PhysicalParameterSpec:
        if name not in self.specs_enabled:
            raise KeyError(
                f"Parameter {name!r} is not enabled. Enabled parameters: {self.enabled_names}"
            )
        return self.specs_enabled[name]

    def max_abs_list(self) -> list[float]:
        values: list[float] = []
        for name in self.enabled_names:
            spec = self.specs_enabled[name]
            values.extend([float(spec.max_abs)] * int(spec.dim))
        return values

    def template_names(self) -> list[str]:
        out: list[str] = []
        for name in self.enabled_names:
            template_name = self.specs_enabled[name].template_name
            if template_name is not None:
                out.append(template_name)
        return out

    def split_theta(self, theta: Any) -> dict[str, Any]:
        if theta.shape[-1] != self.total_dim:
            raise ValueError(
                f"theta last dim mismatch: expected {self.total_dim}, got {theta.shape[-1]}."
            )
        return {name: theta[..., sl] for name, sl in self._slices.items()}

    def summary(self) -> dict[str, Any]:
        return {
            "enabled_params": self.enabled_names,
            "total_dim": self.total_dim,
            "params": {
                name: {
                    "dim": spec.dim,
                    "target": spec.target,
                    "max_abs": spec.max_abs,
                    "template_name": spec.template_name,
                    "description": spec.description,
                    "smooth_weight": spec.smooth_weight,
                    "amplitude_weight": spec.amplitude_weight,
                    "slice": [self._slices[name].start, self._slices[name].stop],
                }
                for name, spec in self.specs_enabled.items()
            },
        }


def build_physical_parameter_registry(
    enabled_params: str | Sequence[str] | None = None,
) -> PhysicalParameterRegistry:
    return PhysicalParameterRegistry(enabled_params=enabled_params)
