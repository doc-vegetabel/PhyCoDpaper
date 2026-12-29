"""Order-independent, SHA-256-verified causal load spectral feature caching.

Binds every cached spectral tensor to ``blade_id``, ``split``, ``case_id``,
the exact little-endian float64 SHA-256 digest of ``F_raw``, the exact
``feature_config`` dictionary, and the exact float32 tensor digest
``feature_sha256``. Rejects untagged positional caches, duplicate case IDs,
non-finite entries, shape mismatches, blade/split mismatches, config mismatches,
and swapped feature tensors.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Callable

import numpy as np


CACHE_FORMAT = "case_id_spectral_v2"


def f_raw_sha256(f_raw) -> str:
    """Compute canonical SHA-256 of F_raw as contiguous little-endian float64."""
    if hasattr(f_raw, "detach"):
        arr = f_raw.detach().cpu().numpy()
    else:
        arr = np.asarray(f_raw)
    arr64 = np.ascontiguousarray(arr, dtype="<f8")
    return hashlib.sha256(arr64.tobytes()).hexdigest()


def feature_tensor_sha256(feat) -> str:
    """Compute canonical SHA-256 of a cached spectral feature tensor as little-endian float32."""
    if hasattr(feat, "detach"):
        arr = feat.detach().cpu().numpy()
    else:
        arr = np.asarray(feat)
    arr32 = np.ascontiguousarray(arr, dtype="<f4")
    return hashlib.sha256(arr32.tobytes()).hexdigest()


def build_feature_config(base_args, n_features: int = 126) -> dict:
    """Canonical spectral feature configuration matching compute_causal_load_spectral_features_from_force."""
    return {
        "n_nodes": int(base_args.n_nodes),
        "dof_per_node": int(base_args.dof_per_node),
        "window_size": int(base_args.load_spectral_window_size),
        "dt": float(base_args.dt),
        "freq_min": float(base_args.load_spectral_freq_min),
        "freq_max": float(base_args.load_spectral_freq_max),
        "bands": str(base_args.load_spectral_bands),
        "observations": str(base_args.load_spectral_observations),
        "last_k": int(base_args.load_spectral_last_k),
        "active_rel_threshold": float(base_args.load_spectral_active_rel_threshold),
        "active_abs_threshold": float(base_args.load_spectral_active_abs_threshold),
        "n_features": int(n_features),
    }


def load_or_build_spectral_by_case(
    cases: list,
    cache_path: Path,
    compute_fn: Callable,
    base_args,
    device,
    torch_mod,
    *,
    blade_id: str = "",
    split: str = "",
    batch_size: int = 12,
    force_rebuild: bool = False,
) -> dict:
    """Attach case-keyed, SHA-256-verified spectral features to each case in ``cases``."""
    cache_path = Path(cache_path)
    case_names = [c.name for c in cases]
    if len(case_names) != len(set(case_names)):
        raise RuntimeError(f"Duplicate case_id(s) supplied for spectral cache {cache_path}")

    expected_sha = {c.name: f_raw_sha256(c.F_raw) for c in cases}
    expected_cfg = build_feature_config(base_args)

    payload = None
    if cache_path.exists() and not force_rebuild:
        raw = torch_mod.load(cache_path, map_location="cpu", weights_only=False)
        if not (isinstance(raw, dict) and raw.get("format") == CACHE_FORMAT):
            raise RuntimeError(
                f"Refusing to load untagged positional spectral cache {cache_path}. "
                f"Use a '*_by_case.pt' cache file in {CACHE_FORMAT} format."
            )

        # 1. Verify blade_id, split, and COMPLETE feature_config strictly
        if blade_id and str(raw.get("blade_id", "")) != str(blade_id):
            raise RuntimeError(f"Spectral cache blade_id mismatch: expected {blade_id!r}, got {raw.get('blade_id')!r}")
        if split and str(raw.get("split", "")) != str(split):
            raise RuntimeError(f"Spectral cache split mismatch: expected {split!r}, got {raw.get('split')!r}")
        raw_cfg = raw.get("feature_config")
        if not isinstance(raw_cfg, dict):
            raise RuntimeError(f"Spectral cache {cache_path} missing required 'feature_config' metadata dict!")
        missing_cfg = [k for k in expected_cfg if k not in raw_cfg]
        if missing_cfg:
            raise RuntimeError(f"Spectral cache {cache_path} missing feature_config keys: {missing_cfg}")
        for k, v in expected_cfg.items():
            rv = raw_cfg[k]
            if isinstance(v, float):
                if abs(float(rv) - v) > 1e-12:
                    raise RuntimeError(f"Spectral cache config mismatch on {k}: expected {v}, got {rv}")
            elif str(rv) != str(v):
                raise RuntimeError(f"Spectral cache config mismatch on {k}: expected {v!r}, got {rv!r}")

        # 2. Verify case_order uniqueness
        order = raw.get("case_order", [])
        if len(order) != len(set(order)):
            raise RuntimeError(f"Duplicate entries in case_order of spectral cache {cache_path}")

        # 3. Verify all requested cases present, F_raw SHA-256 matches, shape & finiteness valid, feature_sha256 mandatory
        feats = raw.get("features", {})
        shas = raw.get("case_sha256", {})
        feat_shas = raw.get("feature_sha256")
        if not isinstance(feat_shas, dict) or not feat_shas:
            raise RuntimeError(f"Spectral cache {cache_path} missing mandatory 'feature_sha256' integrity map!")
        missing = [c.name for c in cases if c.name not in feats]
        if missing:
            raise RuntimeError(f"Spectral cache {cache_path} missing {len(missing)} case(s): {missing[:5]}")
        bad_sha = [c.name for c in cases if shas.get(c.name) != expected_sha[c.name]]
        if bad_sha:
            raise RuntimeError(f"Spectral cache {cache_path} SHA-256 mismatch on {len(bad_sha)} case(s): {bad_sha[:5]}")

        for c in cases:
            ft = feats[c.name]
            expected_t = int(c.F_raw.shape[0])
            if ft.ndim != 2 or int(ft.shape[0]) != expected_t or int(ft.shape[1]) != int(expected_cfg["n_features"]):
                raise RuntimeError(
                    f"Spectral cache shape mismatch for {c.name}: expected ({expected_t}, {expected_cfg['n_features']}), got {tuple(ft.shape)}"
                )
            if not bool(torch_mod.isfinite(ft).all()):
                raise RuntimeError(f"Non-finite values detected in cached spectral feature for {c.name}")
            if c.name not in feat_shas:
                raise RuntimeError(f"Spectral cache {cache_path} missing mandatory feature_sha256 entry for {c.name}")
            actual_fsha = feature_tensor_sha256(ft)
            if feat_shas[c.name] != actual_fsha:
                raise RuntimeError(f"Cached feature_sha256 mismatch (swapped/corrupted tensor) for {c.name}")
        payload = raw

    if payload is None:
        feats_cpu = {}
        feat_shas = {}
        with torch_mod.inference_mode():
            for st in range(0, len(cases), batch_size):
                chunk = cases[st : st + batch_size]
                Fb = torch_mod.stack([c.F_raw.float().to(device) for c in chunk], dim=0)
                sb = compute_fn(
                    F=Fb,
                    n_nodes=int(base_args.n_nodes),
                    dof_per_node=int(base_args.dof_per_node),
                    window_size=int(base_args.load_spectral_window_size),
                    dt=float(base_args.dt),
                    freq_min=float(base_args.load_spectral_freq_min),
                    freq_max=float(base_args.load_spectral_freq_max),
                    bands=str(base_args.load_spectral_bands),
                    observations=str(base_args.load_spectral_observations),
                    last_k=int(base_args.load_spectral_last_k),
                    active_rel_threshold=float(base_args.load_spectral_active_rel_threshold),
                    active_abs_threshold=float(base_args.load_spectral_active_abs_threshold),
                )
                for idx_c, c in enumerate(chunk):
                    ft_cpu = sb[idx_c].detach().cpu().to(dtype=torch_mod.float32)
                    if not bool(torch_mod.isfinite(ft_cpu).all()):
                        raise RuntimeError(f"Computed non-finite spectral features for {c.name}")
                    feats_cpu[c.name] = ft_cpu
                    feat_shas[c.name] = feature_tensor_sha256(ft_cpu)

        n_feat = int(next(iter(feats_cpu.values())).shape[-1]) if feats_cpu else 126
        payload = {
            "format": CACHE_FORMAT,
            "blade_id": blade_id,
            "split": split,
            "case_order": case_names,
            "case_sha256": expected_sha,
            "feature_sha256": feat_shas,
            "feature_config": build_feature_config(base_args, n_features=n_feat),
            "features": feats_cpu,
        }
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
        torch_mod.save(payload, tmp_path)
        tmp_path.replace(cache_path)

    feats = payload["features"]
    for c in cases:
        c.F_spectral = feats[c.name].to(device=device, dtype=torch_mod.float32)
    return payload
