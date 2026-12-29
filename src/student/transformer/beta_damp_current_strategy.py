from __future__ import annotations

from typing import Any


CURRENT_BETA_DAMP_LEGACY_FLAGS: tuple[str, ...] = (
    "use_beta_damp_demand_gate",
    "use_beta_damp_window_target",
    "use_beta_damp_probe_window_target",
    "use_beta_damp_event_target",
    "beta_damp_core_turning_gate",
)


def enabled_param_names_from_cfg(cfg: Any) -> list[str]:
    raw = str(getattr(cfg, "enabled_params", "") or "")
    return [part.strip() for part in raw.split(",") if part.strip()]


def has_beta_damp_param(cfg: Any) -> bool:
    return any(name.startswith("beta_damp") for name in enabled_param_names_from_cfg(cfg))


def uses_current_beta_damp_masked_rollout(cfg: Any) -> bool:
    return bool(getattr(cfg, "use_beta_damp_event_dose_rollout", False)) or bool(
        getattr(cfg, "use_beta_damp_wide_mask_rollout", False)
    )


def validate_current_beta_damp_training_cfg(cfg: Any) -> None:
    """Fail fast on settings inconsistent with the current deployable beta_damp path."""
    has_beta_damp = has_beta_damp_param(cfg)
    uses_event_rollout = bool(getattr(cfg, "use_beta_damp_event_dose_rollout", False))
    uses_wide_rollout = bool(getattr(cfg, "use_beta_damp_wide_mask_rollout", False))
    uses_masked_rollout = uses_event_rollout or uses_wide_rollout

    if uses_masked_rollout and not has_beta_damp:
        raise ValueError(
            "beta_damp masked rollout was requested, but enabled_params contains no beta_damp_* parameter."
        )
    if uses_event_rollout and uses_wide_rollout:
        raise ValueError(
            "--use-beta-damp-event-dose-rollout and --use-beta-damp-wide-mask-rollout are mutually exclusive. "
            "Use event-dose rollout for the current localized damping strategy."
        )
    if uses_masked_rollout and not bool(getattr(cfg, "use_beta_masked_rollout_as_pred", False)):
        raise ValueError(
            "Masked beta_damp rollout must also use --use-beta-masked-rollout-as-pred. "
            "Otherwise training/best metrics are computed on the raw unmasked rollout while deployment uses the masked one."
        )
    if uses_masked_rollout and bool(getattr(cfg, "beta_damp_rollout_use_teacher_gate", False)):
        raise ValueError(
            "Do not use --use-beta-damp-rollout-teacher-gate for deployable beta_damp training. "
            "Teacher data may supervise losses, but rollout masks must be teacher-free."
        )

    if has_beta_damp and bool(getattr(cfg, "freeze_alpha_backbone_for_beta", False)):
        if bool(getattr(cfg, "beta_unfreeze_head_hidden", False)):
            raise ValueError(
                "--beta-unfreeze-head-hidden is disabled for current beta_damp training. "
                "Those hidden layers are shared by alpha and beta rows; unfreezing them can change the mainfull alpha output. "
                "Train the beta final rows only unless you add an explicit alpha-output restore/consistency mechanism."
            )
        if int(getattr(cfg, "beta_unfreeze_temporal_last_n", 0)) > 0:
            raise ValueError(
                "--beta-unfreeze-temporal-last-n is disabled for current beta_damp training because it can alter the "
                "mainfull alpha feature path. Keep the alpha backbone frozen for no-pollution experiments."
            )

    enabled_legacy = [
        name for name in CURRENT_BETA_DAMP_LEGACY_FLAGS if bool(getattr(cfg, name, False))
    ]
    if enabled_legacy:
        raise ValueError(
            "These legacy beta_damp options were kept only for old-result reproduction and should not be mixed "
            f"with the current strategy: {', '.join(enabled_legacy)}. "
            "Use event-dose rollout plus event peak/waveform losses, silence/non-event guards, and masked_event_guarded best selection."
        )
