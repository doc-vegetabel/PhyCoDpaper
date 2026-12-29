"""IEA 15-MW From-Scratch Control: IEA 15-MW 24-Case From-Scratch Control vs 5-MW Pretrained Few-Shot Adaptation.

Trains randomly initialized (no NREL 5-MW pretraining) PhyCoD, 1D-FNO*, PhyCNN, and RT
under the EXACT same IEA 15-MW 24-train / 6-valid / 20-test split, 3 seeds (20240515,
20240516, 20240517), 20-epoch (120-step, bs=4, AdamW lr=3e-4->3e-5) budget as the
pretrained few-shot runs in `metrics/cross_blade_iea10_15_22mw/iea15mw/fewshot_adaptation/`.
Also evaluates native BeamDyn accelerations from High-Precision Kinematics.

All outputs are stored exclusively under `metrics/mechanism_attribution/iea15mw_from_scratch/`.
Reference benchmark archives are treated as read-only.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, fields
import gc
import json
import os
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["TORCHDYNAMO_DISABLE"] = "1"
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

import finalize_and_verify_nrel5mw as final
from neural_comparators import build_comparator_model
from fast_alignment_loss import install_exact_fast_alignment_loss
from run_iea15mw_fewshot import (
    IEA15_DIR, FS_DIR, calc_uva_scores, set_spectral_norm_safe, forward_model,
)

OUT_DIR = ROOT / "metrics" / "mechanism_attribution" / "iea15mw_from_scratch"
OUT_DIR.mkdir(parents=True, exist_ok=True)
HP_CROSS_15 = ROOT / "metrics" / "native_acceleration_audit" / "cross_blade" / "iea15mw"
SEEDS = (20240515, 20240516, 20240517)
DT = 0.01


def calc_native_a_sxy(pred: np.ndarray, a_nat: np.ndarray, base: np.ndarray, pred_a_dir: np.ndarray | None = None, base_a_dir: np.ndarray | None = None) -> float:
    ap = pred_a_dir if pred_a_dir is not None else np.gradient(np.gradient(pred, DT, axis=0, edge_order=2), DT, axis=0, edge_order=2)
    ab = base_a_dir if base_a_dir is not None else np.gradient(np.gradient(base, DT, axis=0, edge_order=2), DT, axis=0, edge_order=2)
    sx = sy = 0.0
    for axis, off in (("X", 0), ("Y", 1)):
        cols = np.arange(off, 288, 6)
        mf = float(np.mean((ap[:, cols] - a_nat[:, cols]) ** 2) / max(np.mean((ab[:, cols] - a_nat[:, cols]) ** 2), 1e-30))
        ml = float(np.mean((ap[:, cols[-5:]] - a_nat[:, cols[-5:]]) ** 2) / max(np.mean((ab[:, cols[-5:]] - a_nat[:, cols[-5:]]) ** 2), 1e-30))
        mt = float(np.mean((ap[:, cols[-1]] - a_nat[:, cols[-1]]) ** 2) / max(np.mean((ab[:, cols[-1]] - a_nat[:, cols[-1]]) ** 2), 1e-30))
        val = 0.4 * mf + 0.4 * ml + 0.2 * mt
        if axis == "X":
            sx = val
        else:
            sy = val
    return 0.6 * sx + 0.4 * sy


def build_scratch_model(
    train_mod, model_key: str, ref_config: dict, blade_csv: Path,
    geo_dim: int, base_args, residual_scale_15mw, device, torch,
):
    """Build a strictly randomly initialized (from-scratch) model on IEA 15-MW blade."""
    if model_key == "PhyCoD":
        values = {
            **asdict(train_mod.full.TransformerPhysicalTrainConfig()),
            **ref_config,
            "device": "cuda",
            "blade_csv": str(blade_csv),
            "use_load_spectral_disk_cache": False,
        }
        cfg = train_mod.full.TransformerPhysicalTrainConfig(
            **{f.name: values[f.name] for f in fields(train_mod.full.TransformerPhysicalTrainConfig)}
        )
        model, _ = train_mod.full.build_training_model(
            cfg=cfg,
            registry=train_mod.full.build_physical_parameter_registry(enabled_params=cfg.enabled_params),
            geometry_dim=geo_dim,
            dtype_core=torch.float64,
            device=device,
        )
        return model
    elif model_key == "RT":
        model = train_mod.residual.FullOrderResidualBaseline(
            temporal_model="transformer",
            geometry_dim=geo_dim,
            residual_scale=residual_scale_15mw,
            args=base_args,
        ).to(device)
        return model
    elif model_key in ("1D-FNO", "PhyCNN", "DeepONet"):
        mname = {"1D-FNO": "fno1d", "PhyCNN": "phycnn", "DeepONet": "deeponet"}[model_key]
        model = build_comparator_model(
            mname, residual_mod=train_mod.residual, geometry_dim=geo_dim,
            residual_scale=residual_scale_15mw, args=base_args,
        ).to(device)
        return model
    else:
        raise ValueError(f"Unsupported model_key={model_key}")


def eval_split_with_native(train_mod, model, model_key: str, cases: list, geo_t, cfg_ep, index, torch):
    model.eval()
    losses = []
    rows = []
    with torch.inference_mode():
        for c in cases:
            u_pred_b, out_obj = forward_model(train_mod, model, model_key, [c], geo_t, torch)
            u_pred = u_pred_b[0]
            if cfg_ep is not None:
                m = train_mod.case_loss(u_pred, c, cfg_ep, index)
                losses.append(float(m["total_loss"].detach().cpu()))
            pred_np = u_pred.detach().cpu().numpy().astype(np.float64)
            ref_np = c.u_teacher.detach().cpu().numpy().astype(np.float64)
            base_np = c.u_static.detach().cpu().numpy().astype(np.float64)
            scores = calc_uva_scores(pred_np, ref_np, base_np)

            nat_p = HP_CROSS_15 / f"{c.name}_native.npz"
            if nat_p.exists():
                with np.load(nat_p) as dh:
                    a_nat = dh["a_native"].astype(np.float64)
                pred_a_dir = out_obj.a_pred[0].detach().cpu().numpy().astype(np.float64) if (out_obj is not None and hasattr(out_obj, "a_pred")) else None
                base_a_dir = c.a_static.detach().cpu().numpy().astype(np.float64)
                scores["a_nat_S_XY"] = calc_native_a_sxy(pred_np, a_nat, base_np, pred_a_dir, base_a_dir)
            rows.append({"case_name": c.name, "family": c.family, **scores})
    df = pd.DataFrame(rows)
    mean_loss = float(np.mean(losses)) if losses else float("nan")
    return mean_loss, df


def run_one_scratch(
    train_mod, model_key: str, budget_epochs: int, seed: int,
    ref_config: dict, blade_csv: Path, geo_t, geo_dim: int, base_args,
    tr_cases: list, va_cases: list, te_cases: list,
    sp_stats: tuple, residual_scale_15mw, cfg_ep, index, device, torch,
    out_dir: Path | None = None,
    resume: bool = False,
):
    tag = f"{model_key}_scratch_ep{budget_epochs}"
    slug = tag.lower().replace("-", "").replace(" ", "_")
    rdir = (out_dir or OUT_DIR) / slug / f"seed_{seed}"
    rdir.mkdir(parents=True, exist_ok=True)
    summary_p = rdir / "eval_summary.json"
    cases_p = rdir / "test_cases.csv"
    if resume and summary_p.exists() and cases_p.exists():
        print(f"[RESUME-SKIP] {tag} seed={seed} already done.", flush=True)
        return json.loads(summary_p.read_text(encoding="utf-8")), pd.read_csv(cases_p)

    print(f"\n=== [FROM-SCRATCH] {tag} | seed={seed} | 24 train / 6 valid / 20 test ===", flush=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = build_scratch_model(
        train_mod, model_key, ref_config, blade_csv, geo_dim, base_args, residual_scale_15mw, device, torch
    )
    set_spectral_norm_safe(model, *sp_stats)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=budget_epochs, eta_min=3e-5)

    best_val_loss = float("inf")
    best_ep = 0
    best_state = None
    history = []
    bs = 4
    t0 = time.perf_counter()

    for ep in range(1, budget_epochs + 1):
        model.train()
        te0 = time.perf_counter()
        rng = np.random.default_rng(seed * 1000 + ep)
        perm = rng.permutation(len(tr_cases))
        ep_losses = []
        for st in range(0, len(tr_cases), bs):
            chunk = [tr_cases[i] for i in perm[st:st + bs]]
            optimizer.zero_grad(set_to_none=True)
            u_pred_b, _ = forward_model(train_mod, model, model_key, chunk, geo_t, torch)
            b_losses = []
            for pred, c in zip(u_pred_b, chunk):
                m = train_mod.case_loss(pred, c, cfg_ep, index)
                b_losses.append(m["total_loss"])
                ep_losses.append(float(m["total_loss"].detach().cpu()))
            loss_b = torch.stack(b_losses).mean()
            loss_b.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        va_loss, va_df = eval_split_with_native(train_mod, model, model_key, va_cases, geo_t, cfg_ep, index, torch)
        dt_ep = time.perf_counter() - te0
        improved = va_loss < best_val_loss
        if improved:
            best_val_loss = va_loss
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append({
            "epoch": ep, "train_loss": float(np.mean(ep_losses)),
            "valid_loss": va_loss, "valid_u_S_XY": float(va_df["u_S_XY"].mean()),
            "valid_a_S_XY": float(va_df["a_S_XY"].mean()), "epoch_s": dt_ep,
        })
        if ep in (1, 5, 10, 15, budget_epochs):
            print(
                f"  ep={ep:02d}/{budget_epochs:02d}{'*' if improved else ' '} ({dt_ep:4.1f}s) | "
                f"tr={np.mean(ep_losses):.4f} | va={va_loss:.4f} (u={va_df['u_S_XY'].mean():.4f}, a={va_df['a_S_XY'].mean():.2f})",
                flush=True,
            )

    train_s = time.perf_counter() - t0
    torch.save({
        "model_key": model_key, "seed": seed, "best_epoch": best_ep,
        "best_valid_loss": best_val_loss, "model_state_dict": best_state,
    }, rdir / "best.pt")
    pd.DataFrame(history).to_csv(rdir / "history.csv", index=False)

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()}, strict=True)
    _, te_df = eval_split_with_native(train_mod, model, model_key, te_cases, geo_t, None, index, torch)
    te_df.insert(0, "seed", seed)
    te_df.insert(0, "model_tag", tag)
    te_df.insert(0, "model", model_key)
    te_df.to_csv(cases_p, index=False)

    summary = {
        "model": model_key, "model_tag": tag, "init_mode": "from_scratch",
        "budget_epochs": budget_epochs, "seed": seed, "n_params": n_params,
        "best_epoch": best_ep, "best_valid_loss": best_val_loss, "train_time_s": train_s,
    }
    for col in ("u_S_X", "u_S_Y", "u_S_XY", "v_S_XY", "a_S_XY", "a_nat_S_XY", "root_rmse_X_mm", "roughness_ratio_Y"):
        if col in te_df.columns:
            summary[f"test20__{col}"] = float(te_df[col].mean())
    summary_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"  ==> DONE {tag} s={seed} (best_ep={best_ep}, {train_s/60:.1f}m) | "
        f"TEST20: u={summary['test20__u_S_XY']:.3f}, v={summary['test20__v_S_XY']:.3f}, "
        f"a={summary['test20__a_S_XY']:.2f} (a_nat={summary.get('test20__a_nat_S_XY', float('nan')):.2f}), "
        f"rootX={summary['test20__root_rmse_X_mm']:.2f} mm",
        flush=True,
    )
    del model, optimizer, scheduler, best_state
    gc.collect()
    torch.cuda.empty_cache()
    return summary, te_df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["1D-FNO", "PhyCNN", "RT", "PhyCoD"])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--output-dir", type=Path, default=None, help="Optional isolated output directory.")
    ap.add_argument("--resume", action="store_true", help="Explicitly skip completed runs if eval_summary.json already exists.")
    args_cli = ap.parse_args()
    active_out_dir = args_cli.output_dir if args_cli.output_dir is not None else OUT_DIR
    active_out_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    if "torch._dynamo" not in sys.modules:
        stub = types.ModuleType("torch._dynamo")
        stub.disable = lambda fn=None, recursive=True: (fn if fn is not None else (lambda f: f))
        stub.graph_break = lambda: None
        stub.is_compiling = lambda: False
        sys.modules["torch._dynamo"] = stub

    train_mod, device = final.runtime()
    torch = train_mod.torch
    install_exact_fast_alignment_loss(train_mod)

    meta = json.loads((IEA15_DIR / "blade_meta.json").read_text(encoding="utf-8"))
    blade_csv = Path(meta["blade_csv"])
    bundle = final.OUT / "00_protocol/frozen_training"
    ref0 = json.loads((bundle / "references/seed_20240515.json").read_text(encoding="utf-8"))
    base_args = train_mod.make_model_args(ref0["config"], "transformer", ROOT)
    loading_args = argparse.Namespace(**{**vars(base_args), "blade_csv": str(blade_csv), "use_load_spectral_features": False})

    geo_b = train_mod.residual.build_blade_geometry_features(train_mod.residual.BladeGeometryFeatureConfig(
        blade_csv=str(blade_csv), twist_column="initial_twist_deg", phi_sign=-1.0, exclude_root_station=True,
    ))
    geo_t = torch.as_tensor(geo_b.features, dtype=torch.float32, device=device)

    from spectral_cache_utils import load_or_build_spectral_by_case

    def load_split(npz_paths: list[Path], cache_path: Path, split_label: str):
        cases = []
        for p in npz_paths:
            c = train_mod.residual.load_case(p, device=device, dtype=torch.float64, max_steps=None, args=loading_args)
            c.name = p.stem
            c.family = "frequency_sweep" if "sweep" in c.name else "random_nonstationary"
            cases.append(c)
        load_or_build_spectral_by_case(
            cases=cases,
            cache_path=cache_path,
            compute_fn=train_mod.residual.compute_causal_load_spectral_features_from_force,
            base_args=base_args,
            device=device,
            torch_mod=torch,
            blade_id="iea15mw",
            split=split_label,
            batch_size=12,
        )
        return cases

    tr_cases = load_split(sorted((FS_DIR / "cases_train24").glob("fs_train_*.npz")), FS_DIR / "spectral_train24_by_case.pt", "train24")
    va_cases = load_split(sorted((FS_DIR / "cases_valid6").glob("fs_valid_*.npz")), FS_DIR / "spectral_valid6_by_case.pt", "valid6")
    te_cases = load_split(sorted((IEA15_DIR / "cases").glob("iea15mw_*.npz")), IEA15_DIR / "spectral_features_20cases_by_case.pt", "test20")
    sp_stats = train_mod.fit_common_spectral_stats(tr_cases)
    residual_scale_15mw = train_mod.residual.fit_residual_scale(tr_cases, floor=base_args.residual_scale_floor)

    index = train_mod.indices_for(48, device)
    schedule = train_mod.read_schedule(bundle / "references/full_history_20240517.csv")
    cfg_ep = train_mod.epoch_config(ref0["config"], schedule[-1])
    train_mod.full.prime_alignment_loss_caches(cases=tr_cases + va_cases, cfg=cfg_ep, x_idx=index["x_idx"], y_idx=index["y_idx"])

    all_s, all_c = [], []
    for mkey in args_cli.models:
        for seed in args_cli.seeds:
            s, df_c = run_one_scratch(
                train_mod, mkey, args_cli.epochs, seed, ref0["config"],
                blade_csv, geo_t, geo_b.feature_dim, base_args,
                tr_cases, va_cases, te_cases, sp_stats, residual_scale_15mw,
                cfg_ep, index, device, torch,
                out_dir=active_out_dir,
                resume=bool(args_cli.resume),
            )
            all_s.append(s)
            all_c.append(df_c)

    df_s = pd.DataFrame(all_s)
    df_s.to_csv(active_out_dir / "from_scratch_by_seed.csv", index=False)
    pd.concat(all_c, ignore_index=True).to_csv(active_out_dir / "from_scratch_by_case.csv", index=False)

    # Compare side-by-side against pretrained 20-ep few-shot results
    pt_df = pd.read_csv(FS_DIR / "fewshot_by_seed.csv")
    pt_df = pt_df[pt_df["budget_epochs"] == 20]
    comp_rows = []
    for mkey in args_cli.models:
        gs = df_s[df_s["model"] == mkey]
        gp = pt_df[pt_df["model"] == mkey]
        comp_rows.append({
            "model": mkey,
            "scratch_u_mean": float(gs["test20__u_S_XY"].mean()),
            "scratch_u_std": float(gs["test20__u_S_XY"].std(ddof=1)) if len(gs) > 1 else 0.0,
            "pretrained_u_mean": float(gp["test20__u_S_XY"].mean()) if not gp.empty else float("nan"),
            "pretrained_u_std": float(gp["test20__u_S_XY"].std(ddof=1)) if len(gp) > 1 else 0.0,
            "scratch_v_mean": float(gs["test20__v_S_XY"].mean()),
            "pretrained_v_mean": float(gp["test20__v_S_XY"].mean()) if not gp.empty else float("nan"),
            "scratch_a_mean": float(gs["test20__a_S_XY"].mean()),
            "pretrained_a_mean": float(gp["test20__a_S_XY"].mean()) if not gp.empty else float("nan"),
            "scratch_a_nat_mean": float(gs["test20__a_nat_S_XY"].mean()) if "test20__a_nat_S_XY" in gs else float("nan"),
            "scratch_rootX_mm": float(gs["test20__root_rmse_X_mm"].mean()),
            "pretrained_rootX_mm": float(gp["test20__root_rmse_X_mm"].mean()) if not gp.empty else float("nan"),
        })
    df_comp = pd.DataFrame(comp_rows)
    df_comp.to_csv(active_out_dir / "pretrained_vs_scratch_comparison.csv", index=False)
    print("\n================ IEA 15-MW FROM-SCRATCH CONTROL: PRETRAINED vs FROM-SCRATCH (IEA 15-MW, 24 cases, 20 ep) ================", flush=True)
    for _, r in df_comp.iterrows():
        print(
            f"  {r['model']:8s} | u: scratch={r['scratch_u_mean']:.3f}±{r['scratch_u_std']:.3f} vs pretrain={r['pretrained_u_mean']:.3f}±{r['pretrained_u_std']:.3f} "
            f"| v: {r['scratch_v_mean']:.3f} vs {r['pretrained_v_mean']:.3f} "
            f"| a: {r['scratch_a_mean']:.2f} vs {r['pretrained_a_mean']:.2f} (nat={r['scratch_a_nat_mean']:.2f}) "
            f"| rootX: {r['scratch_rootX_mm']:.2f} vs {r['pretrained_rootX_mm']:.2f} mm",
            flush=True,
        )
    print(f"\n[IEA 15-MW FROM-SCRATCH COMPLETE] Total elapsed: {(time.perf_counter()-t_all)/60:.1f} min -> {active_out_dir}", flush=True)


if __name__ == "__main__":
    main()
