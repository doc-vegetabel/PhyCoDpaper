"""IEA 15-MW Few-Shot Adaptation: IEA 15-MW Few-Shot Cross-Blade Adaptation (24 train / 6 valid -> held-out 20 test).

Compares PhyCoD against all 5 neural baselines (1D-FNO, PhyCNN, RT, DeepONet, RL) across all
3 frozen seeds (20240515, 20240516, 20240517):
  - Strictly matched 20-epoch (120 gradient steps, bs=4) fine-tuning budget for all 6 models.
  - Extended 100-epoch (600 gradient steps, 5x budget) converged control for all 5 neural baselines.
All runs initialize from their respective NREL 5-MW pretrained checkpoints, re-fit spectral
normalization exclusively on IEA 15-MW train24, select best checkpoint by valid6 loss, and
evaluate on the strictly held-out 20 IEA 15-MW test cases from Cross-Blade Zero-Shot.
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

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "benchmarks"))
sys.path.insert(0, str(ROOT / "scripts" / "benchmarks"))

OUT_P3 = ROOT / "metrics" / "cross_blade_iea10_15_22mw"
IEA15_DIR = OUT_P3 / "iea15mw"
FS_DIR = IEA15_DIR / "fewshot_adaptation"
RUNS_DIR = FS_DIR / "runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)


def calc_uva_scores(pred: np.ndarray, ref: np.ndarray, base: np.ndarray, dt: float = 0.01) -> dict:
    """Exact benchmark u, v, a scores + root boundary leakage + spanwise roughness."""
    out = {}
    for q, fn in (
        ("u", lambda a: a),
        ("v", lambda a: np.gradient(a, dt, axis=0, edge_order=2)),
        ("a", lambda a: np.gradient(np.gradient(a, dt, axis=0, edge_order=2), dt, axis=0, edge_order=2)),
    ):
        p, r, b = fn(pred), fn(ref), fn(base)
        for axis, offset in (("X", 0), ("Y", 1)):
            cols = np.arange(offset, 288, 6)
            mf_p = float(np.mean((p[:, cols] - r[:, cols]) ** 2))
            mf_b = float(np.mean((b[:, cols] - r[:, cols]) ** 2))
            ml_p = float(np.mean((p[:, cols[-5:]] - r[:, cols[-5:]]) ** 2))
            ml_b = float(np.mean((b[:, cols[-5:]] - r[:, cols[-5:]]) ** 2))
            mt_p = float(np.mean((p[:, cols[-1]] - r[:, cols[-1]]) ** 2))
            mt_b = float(np.mean((b[:, cols[-1]] - r[:, cols[-1]]) ** 2))
            out[f"{q}_S_{axis}"] = 0.4 * (mf_p / mf_b) + 0.4 * (ml_p / ml_b) + 0.2 * (mt_p / mt_b)
        out[f"{q}_S_XY"] = 0.6 * out[f"{q}_S_X"] + 0.4 * out[f"{q}_S_Y"]

    for axis, offset in (("X", 0), ("Y", 1)):
        cols = np.arange(offset, 288, 6)
        u_span, r_span = pred[:, cols], ref[:, cols]
        out[f"root_rmse_{axis}_mm"] = float(np.sqrt(np.mean((u_span[:, 0] - r_span[:, 0]) ** 2)) * 1000.0)
        d2_p = np.diff(u_span, n=2, axis=1)
        d2_r = np.diff(r_span, n=2, axis=1)
        norm_p = np.sqrt(np.mean(d2_p ** 2)) / max(np.sqrt(np.mean(u_span ** 2)), 1e-12)
        norm_r = np.sqrt(np.mean(d2_r ** 2)) / max(np.sqrt(np.mean(r_span ** 2)), 1e-12)
        out[f"roughness_ratio_{axis}"] = float(norm_p / max(norm_r, 1e-12))
    return out


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m, float)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        val = max(val, prev)
        adj[idx] = val
        prev = val
    return adj.tolist()


def set_spectral_norm_safe(model, mean, std) -> None:
    if mean is None or std is None:
        return
    if hasattr(model, "encoder") and hasattr(model.encoder, "set_load_spectral_normalization"):
        model.encoder.set_load_spectral_normalization(mean, std)
    elif hasattr(model, "set_load_spectral_stats"):
        model.set_load_spectral_stats(mean, std)
    elif hasattr(model, "encoder") and hasattr(model.encoder, "load_spectral_mean"):
        model.encoder.load_spectral_mean.copy_(mean.to(device=model.encoder.load_spectral_mean.device))
        model.encoder.load_spectral_std.copy_(std.to(device=model.encoder.load_spectral_std.device))
    else:
        raise RuntimeError(f"Cannot set spectral normalization on {type(model).__name__}")


def forward_model(train_mod, model, model_key: str, chunk: list, geo_t, torch):
    if model_key == "PhyCoD":
        out = model(
            u_static=torch.stack([c.u_static for c in chunk]),
            v_static=torch.stack([c.v_static for c in chunk]),
            a_static=torch.stack([c.a_static for c in chunk]),
            F=torch.stack([c.F_raw for c in chunk]),
            geometry_features=geo_t,
            load_spectral_features=torch.stack([c.F_spectral for c in chunk]),
            u0=torch.stack([c.u_static[0] for c in chunk]).float(),
            v0=torch.stack([c.v_static[0] for c in chunk]).float(),
            a0=torch.stack([c.a_static[0] for c in chunk]).float(),
        )
        return out.u_pred, out
    else:
        u_pred = train_mod.forward_batch(model, chunk, geo_t)
        return u_pred, None


def build_pretrained_model(
    final, train_mod, build_comparator_model, model_key: str, seed: int,
    blade_csv: Path, geo_dim: int, base_args, device, torch
):
    if model_key == "PhyCoD":
        ckpt = torch.load(
            final.OUT / f"00_protocol/models/phycod/seed_{seed}/best.pt",
            map_location="cpu", weights_only=False,
        )
        values = {
            **asdict(train_mod.full.TransformerPhysicalTrainConfig()),
            **ckpt["cfg"],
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
        sd = {k: v for k, v in ckpt["model_state_dict"].items() if not k.startswith("physical_core.")}
        model.load_state_dict(sd, strict=False)
        return model
    elif model_key in ("RT", "RL"):
        mname = "residual_transformer" if model_key == "RT" else "residual_lstm"
        model, _, _, _ = final.load_model(train_mod, device, mname, seed)
        return model
    elif model_key in ("1D-FNO", "PhyCNN", "DeepONet"):
        mname = {"1D-FNO": "fno1d", "PhyCNN": "phycnn", "DeepONet": "deeponet"}[model_key]
        ckpt = torch.load(
            ROOT / f"metrics/six_model_benchmark/comparators/runs/{mname}/seed_{seed}/best.pt",
            map_location="cpu", weights_only=False,
        )
        model = build_comparator_model(
            mname, residual_mod=train_mod.residual, geometry_dim=geo_dim,
            residual_scale=ckpt["residual_scale"], args=base_args,
        ).to(device)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        return model
    else:
        raise ValueError(f"Unknown model_key={model_key}")


def eval_split(train_mod, model, model_key: str, cases: list, geo_t, cfg_ep, index, torch, save_dir: Path | None = None):
    model.eval()
    losses = []
    case_rows = []
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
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
            if not np.isfinite(pred_np).all():
                raise FloatingPointError(f"Non-finite prediction in {model_key} on {c.name}")
            scores = calc_uva_scores(pred_np, ref_np, base_np)
            case_rows.append({"case_name": c.name, "family": c.family, **scores})
            if save_dir is not None:
                payload = {
                    "time": c.time.detach().cpu().numpy().astype(np.float64),
                    "u_pred": pred_np,
                    "u_teacher": ref_np,
                    "u_base_static": base_np,
                }
                if out_obj is not None and hasattr(out_obj, "params") and isinstance(out_obj.params, dict):
                    for pk, pv in out_obj.params.items():
                        payload[f"param_{pk}"] = pv[0].detach().cpu().numpy().astype(np.float64)
                np.savez_compressed(save_dir / f"{c.name}_prediction.npz", **payload)
    df = pd.DataFrame(case_rows)
    mean_loss = float(np.mean(losses)) if losses else float("nan")
    return mean_loss, df


def run_single_adaptation(
    final, train_mod, build_comparator_model,
    model_key: str, budget_epochs: int, seed: int,
    blade_csv: Path, geo_t, geo_dim: int, base_args,
    tr_cases: list, va_cases: list, te_cases: list,
    sp_stats: tuple, cfg_ep, index, device, torch,
    runs_dir: Path | None = None,
    resume: bool = False,
):
    tag = f"{model_key}_ep{budget_epochs}"
    slug = tag.lower().replace("-", "").replace(" ", "_")
    rdir = (runs_dir or RUNS_DIR) / slug / f"seed_{seed}"
    rdir.mkdir(parents=True, exist_ok=True)
    summary_p = rdir / "eval_summary.json"
    cases_p = rdir / "test_cases.csv"
    if resume and summary_p.exists() and cases_p.exists():
        print(f"[RESUME-SKIP] {tag} seed={seed} already complete.", flush=True)
        return json.loads(summary_p.read_text(encoding="utf-8")), pd.read_csv(cases_p)

    print(f"\n=== [FEW-SHOT] {tag} | seed={seed} | 24 train / 6 valid / 20 test ===", flush=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()

    model = build_pretrained_model(
        final, train_mod, build_comparator_model, model_key, seed,
        blade_csv, geo_dim, base_args, device, torch,
    )
    set_spectral_norm_safe(model, *sp_stats)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=budget_epochs, eta_min=3e-5)

    # Record epoch-0 (before fine-tuning, after target spectral-norm re-fit) on valid6
    va0_loss, va0_df = eval_split(train_mod, model, model_key, va_cases, geo_t, cfg_ep, index, torch)
    print(f"  ep=000 (init) | valid_loss={va0_loss:.4f} | valid_u={va0_df['u_S_XY'].mean():.4f} | valid_v={va0_df['v_S_XY'].mean():.4f} | valid_a={va0_df['a_S_XY'].mean():.2f}", flush=True)

    best_val_loss = float("inf")
    best_ep = 0
    best_state = None
    history = []
    bs = 4
    t_train0 = time.perf_counter()

    for ep in range(1, budget_epochs + 1):
        model.train()
        te0 = time.perf_counter()
        rng = np.random.default_rng(seed * 1000 + ep)
        perm = rng.permutation(len(tr_cases))
        ep_losses = []

        for st in range(0, len(tr_cases), bs):
            idx_b = perm[st:st + bs]
            chunk = [tr_cases[i] for i in idx_b]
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
        tr_loss = float(np.mean(ep_losses))
        va_loss, va_df = eval_split(train_mod, model, model_key, va_cases, geo_t, cfg_ep, index, torch)
        va_u = float(va_df["u_S_XY"].mean())
        va_v = float(va_df["v_S_XY"].mean())
        va_a = float(va_df["a_S_XY"].mean())
        dt_ep = time.perf_counter() - te0

        improved = va_loss < best_val_loss
        if improved:
            best_val_loss = va_loss
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        history.append({
            "epoch": ep, "lr": float(scheduler.get_last_lr()[0]),
            "train_loss": tr_loss, "valid_loss": va_loss,
            "valid_u_S_XY": va_u, "valid_v_S_XY": va_v, "valid_a_S_XY": va_a,
            "epoch_s": dt_ep, "is_best": improved,
        })
        if model_key == "PhyCoD" or ep in (1, 5, 10, 20, 40, 60, 80, 100) or ep == budget_epochs:
            mark = "*" if improved else " "
            print(
                f"  ep={ep:03d}/{budget_epochs:03d}{mark} ({dt_ep:5.1f}s) | tr={tr_loss:.4f} | "
                f"va={va_loss:.4f} (u={va_u:.4f}, v={va_v:.4f}, a={va_a:.2f})",
                flush=True,
            )

    train_s = time.perf_counter() - t_train0
    peak_vram_gb = float(torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0

    # Save best checkpoint & history
    torch.save({
        "model_key": model_key, "budget_epochs": budget_epochs, "seed": seed,
        "best_epoch": best_ep, "best_valid_loss": best_val_loss,
        "model_state_dict": best_state,
    }, rdir / "best.pt")
    pd.DataFrame(history).to_csv(rdir / "history.csv", index=False)

    # Restore best state and evaluate on strictly held-out 20 test cases
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()}, strict=True)
    save_pred_dir = (rdir / "predictions_test20") if seed == 20240517 else None
    _, te_df = eval_split(train_mod, model, model_key, te_cases, geo_t, None, index, torch, save_dir=save_pred_dir)
    te_df.insert(0, "seed", seed)
    te_df.insert(0, "budget_epochs", budget_epochs)
    te_df.insert(0, "model_tag", tag)
    te_df.insert(0, "model", model_key)
    te_df.to_csv(cases_p, index=False)

    summary = {
        "model": model_key,
        "budget_epochs": budget_epochs,
        "model_tag": tag,
        "seed": seed,
        "n_params": int(n_params),
        "best_epoch": int(best_ep),
        "best_valid_loss": float(best_val_loss),
        "train_time_s": float(train_s),
        "peak_vram_gb": float(peak_vram_gb),
    }
    for col in (
        "u_S_X", "u_S_Y", "u_S_XY", "v_S_X", "v_S_Y", "v_S_XY",
        "a_S_X", "a_S_Y", "a_S_XY", "root_rmse_X_mm", "root_rmse_Y_mm",
        "roughness_ratio_X", "roughness_ratio_Y",
    ):
        summary[f"test20__{col}"] = float(te_df[col].mean())

    summary_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"  ==> DONE {tag} seed={seed} (best_ep={best_ep}, {train_s/60:.1f} min, VRAM={peak_vram_gb:.2f} GB) | "
        f"TEST20: u={summary['test20__u_S_XY']:.4f} (X={summary['test20__u_S_X']:.4f}, Y={summary['test20__u_S_Y']:.4f}) | "
        f"v={summary['test20__v_S_XY']:.4f} | a={summary['test20__a_S_XY']:.2f} | rootX={summary['test20__root_rmse_X_mm']:.2f} mm",
        flush=True,
    )

    del model, optimizer, scheduler, best_state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary, te_df


def aggregate_and_report(all_summaries: list[dict], all_cases_dfs: list[pd.DataFrame], out_dir: Path | None = None):
    target_dir = Path(out_dir) if out_dir is not None else FS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    df_seed = pd.DataFrame(all_summaries)
    df_case = pd.concat(all_cases_dfs, ignore_index=True)

    df_seed.to_csv(target_dir / "fewshot_by_seed.csv", index=False)
    df_case.to_csv(target_dir / "fewshot_by_case.csv", index=False)

    # Zero-shot IEA 15-MW reference from Cross-Blade Zero-Shot for side-by-side before/after comparison
    zs_df = pd.read_csv(OUT_P3 / "cross_blade_master_table.csv")
    zs_15 = zs_df[zs_df["blade_id"] == "iea15mw"].set_index("model")

    order = [
        "PhyCoD_ep20",
        "1D-FNO_ep20", "PhyCNN_ep20", "RT_ep20", "DeepONet_ep20", "RL_ep20",
        "1D-FNO_ep100", "PhyCNN_ep100", "RT_ep100", "DeepONet_ep100", "RL_ep100",
    ]
    master_rows = []
    for tag in order:
        sub = df_seed[df_seed["model_tag"] == tag]
        if sub.empty:
            continue
        mkey = sub["model"].iloc[0]
        row = {
            "model_tag": tag,
            "model": mkey,
            "budget_epochs": int(sub["budget_epochs"].iloc[0]),
            "n_seeds": len(sub),
            "train_time_min_mean": float(sub["train_time_s"].mean() / 60.0),
            "best_epoch_mean": float(sub["best_epoch"].mean()),
            "zs_u_S_XY": float(zs_15.loc[mkey, "u_S_XY_mean"]) if mkey in zs_15.index else float("nan"),
            "zs_v_S_XY": float(zs_15.loc[mkey, "v_S_XY_mean"]) if mkey in zs_15.index else float("nan"),
            "zs_a_S_XY": float(zs_15.loc[mkey, "a_S_XY_mean"]) if mkey in zs_15.index else float("nan"),
        }
        for col in (
            "u_S_X", "u_S_Y", "u_S_XY", "v_S_X", "v_S_Y", "v_S_XY",
            "a_S_X", "a_S_Y", "a_S_XY", "root_rmse_X_mm", "root_rmse_Y_mm",
            "roughness_ratio_X", "roughness_ratio_Y",
        ):
            vals = sub[f"test20__{col}"].values
            row[f"{col}_mean"] = float(np.mean(vals))
            row[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        master_rows.append(row)
    df_master = pd.DataFrame(master_rows)
    df_master.to_csv(target_dir / "fewshot_master_table.csv", index=False)

    # Paired Wilcoxon across 20 held-out test cases (seed-averaged per case): PhyCoD_ep20 vs all comparators
    case_avg = df_case.groupby(["model_tag", "case_name"], as_index=False)[["u_S_XY", "v_S_XY", "a_S_XY", "root_rmse_X_mm"]].mean()
    phy_avg = case_avg[case_avg["model_tag"] == "PhyCoD_ep20"].set_index("case_name")

    stat_rows = []
    for metric in ("u_S_XY", "v_S_XY", "a_S_XY", "root_rmse_X_mm"):
        for group_name, comps in (
            ("matched_ep20", ["1D-FNO_ep20", "PhyCNN_ep20", "RT_ep20", "DeepONet_ep20", "RL_ep20"]),
            ("extended_ep100", ["1D-FNO_ep100", "PhyCNN_ep100", "RT_ep100", "DeepONet_ep100", "RL_ep100"]),
        ):
            pvals, tmp = [], []
            for comp in comps:
                c_avg = case_avg[case_avg["model_tag"] == comp].set_index("case_name")
                if c_avg.empty or phy_avg.empty:
                    continue
                common = sorted(set(phy_avg.index) & set(c_avg.index))
                a = phy_avg.loc[common, metric].values
                b = c_avg.loc[common, metric].values
                diff = b - a
                _, pval = wilcoxon(diff, alternative="two-sided") if np.any(diff != 0) else (0.0, 1.0)
                pvals.append(float(pval))
                tmp.append({
                    "comparison_group": group_name,
                    "metric": metric,
                    "comparator": comp,
                    "phycod_mean": float(a.mean()),
                    "comp_mean": float(b.mean()),
                    "phycod_wins_of_20": int(np.sum(a < b)),
                    "p_raw": float(pval),
                })
            if pvals:
                adj = holm_adjust(pvals)
                for r, pa in zip(tmp, adj):
                    r["p_holm"] = pa
                    stat_rows.append(r)
    df_stats = pd.DataFrame(stat_rows)
    df_stats.to_csv(target_dir / "fewshot_wilcoxon_stats.csv", index=False)

    # Write markdown summary
    md = [
        "# IEA 15-MW Few-Shot Adaptation: IEA 15-MW Few-Shot Cross-Blade Adaptation Summary\n",
        "- **Protocol**: Strictly disjoint `24 train` (12 sweep + 12 random) + `6 valid` (3 sweep + 3 random) IEA 15-MW cases; evaluated on the strictly held-out **20 IEA 15-MW test cases** from Cross-Blade Zero-Shot.",
        "- **Initialization & Fairness**: All 6 models initialized from their respective NREL 5-MW pretrained checkpoints (`seeds 20240515, 20240516, 20240517`); spectral normalization re-fit solely on IEA 15-MW `train24`; identical AdamW (`lr=3e-4`, cosine decay to `3e-5`, `bs=4`, 6 steps/epoch) and exact `full_shared_response_kernel_v1` loss.",
        "- **Matched vs 5x Extended Budget**: PhyCoD fine-tuned for **20 epochs** (`120` gradient steps). All 5 neural baselines evaluated at **BOTH 20 epochs** (strictly matched) **AND 100 epochs** (`600` steps, 5× budget converged control).\n",
        "## Held-Out 20-Case IEA 15-MW Test Performance (3-Seed Mean ± s.d., EB = 1.000)\n",
        "| Model (Budget) | Train (min) | Zero-Shot `u` | Adapted `u_S_XY` | `u_S_X` | `u_S_Y` | `v_S_XY` | `a_S_XY` | `rootX (mm)` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in df_master.iterrows():
        md.append(
            f"| **{r['model_tag']}** | {r['train_time_min_mean']:.1f} | {r['zs_u_S_XY']:.3f} | "
            f"**{r['u_S_XY_mean']:.3f} ± {r['u_S_XY_std']:.3f}** | {r['u_S_X_mean']:.3f} | {r['u_S_Y_mean']:.3f} | "
            f"{r['v_S_XY_mean']:.3f} ± {r['v_S_XY_std']:.3f} | {r['a_S_XY_mean']:.2f} ± {r['a_S_XY_std']:.2f} | "
            f"{r['root_rmse_X_mm_mean']:.2f} |"
        )
    md.append("\n## Paired Wilcoxon Tests vs `PhyCoD_ep20` (20 Held-Out Cases, Seed-Averaged)\n")
    md.append("| Group | Metric | Comparator | PhyCoD | Comp | Wins (/20) | `p_Holm` |")
    md.append("|---|---|---|---:|---:|---:|---:|")
    for _, r in df_stats.iterrows():
        md.append(
            f"| {r['comparison_group']} | {r['metric']} | {r['comparator']} | "
            f"{r['phycod_mean']:.3f} | {r['comp_mean']:.3f} | {int(r['phycod_wins_of_20'])}/20 | {r['p_holm']:.3e} |"
        )
    (target_dir / "FEWSHOT_SUMMARY.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md), flush=True)


def main():
    ap = argparse.ArgumentParser(description="IEA 15-MW few-shot adaptation benchmark (24 train / 6 valid / 20 test).")
    ap.add_argument("--output-dir", type=Path, default=None, help="Optional isolated output directory for fresh training runs.")
    ap.add_argument("--resume", action="store_true", help="Explicitly resume and skip runs whose eval_summary.json & test_cases.csv already exist.")
    args_cli = ap.parse_args()
    active_fs_dir = args_cli.output_dir if args_cli.output_dir is not None else FS_DIR
    out_runs_dir = active_fs_dir / "runs"
    t_all0 = time.perf_counter()
    import finalize_and_verify_nrel5mw as final
    stub = types.ModuleType("torch._dynamo")
    stub.disable = lambda fn=None, recursive=True: (fn if fn is not None else (lambda f: f))
    stub.graph_break = lambda: None
    stub.is_compiling = lambda: False
    sys.modules["torch._dynamo"] = stub

    train_mod, device = final.runtime()
    torch = train_mod.torch
    from neural_comparators import build_comparator_model
    from fast_alignment_loss import install_exact_fast_alignment_loss
    install_exact_fast_alignment_loss(train_mod)

    meta = json.loads((IEA15_DIR / "blade_meta.json").read_text(encoding="utf-8"))
    blade_csv = Path(meta["blade_csv"])
    bundle = final.OUT / "00_protocol/frozen_training"
    ref0 = json.loads((bundle / "references/seed_20240515.json").read_text(encoding="utf-8"))
    base_args = train_mod.make_model_args(ref0["config"], "transformer", ROOT)
    loading_args = argparse.Namespace(**{**vars(base_args), "blade_csv": str(blade_csv), "use_load_spectral_features": False})

    geo_bundle = train_mod.residual.build_blade_geometry_features(train_mod.residual.BladeGeometryFeatureConfig(
        blade_csv=str(blade_csv), twist_column="initial_twist_deg", phi_sign=-1.0, exclude_root_station=True,
    ))
    geo_t = torch.as_tensor(geo_bundle.features, dtype=torch.float32, device=device)

    from spectral_cache_utils import load_or_build_spectral_by_case

    def load_split(npz_paths: list[Path], cache_path: Path, split_label: str):
        cases = []
        for p in npz_paths:
            cname = p.stem
            fam = "frequency_sweep" if "sweep" in cname else "random_nonstationary"
            c = train_mod.residual.load_case(p, device=device, dtype=torch.float64, max_steps=None, args=loading_args)
            c.name, c.family = cname, fam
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

    tr_paths = sorted((FS_DIR / "cases_train24").glob("fs_train_*.npz"))
    va_paths = sorted((FS_DIR / "cases_valid6").glob("fs_valid_*.npz"))
    te_paths = sorted((IEA15_DIR / "cases").glob("iea15mw_*.npz"))
    assert len(tr_paths) == 24 and len(va_paths) == 6 and len(te_paths) == 20, (len(tr_paths), len(va_paths), len(te_paths))

    tr_cases = load_split(tr_paths, FS_DIR / "spectral_train24_by_case.pt", "train24")
    va_cases = load_split(va_paths, FS_DIR / "spectral_valid6_by_case.pt", "valid6")
    te_cases = load_split(te_paths, IEA15_DIR / "spectral_features_20cases_by_case.pt", "test20")
    sp_stats = train_mod.fit_common_spectral_stats(tr_cases)

    index = train_mod.indices_for(48, device)
    schedule = train_mod.read_schedule(bundle / "references/full_history_20240517.csv")
    cfg_ep = train_mod.epoch_config(ref0["config"], schedule[-1])
    train_mod.full.prime_alignment_loss_caches(cases=tr_cases + va_cases, cfg=cfg_ep, x_idx=index["x_idx"], y_idx=index["y_idx"])
    print(f"Loaded IEA 15-MW splits: train={len(tr_cases)}, valid={len(va_cases)}, held-out test={len(te_cases)}", flush=True)

    # Order: fast neural baselines first (both 20-ep matched & 100-ep extended), then PhyCoD 20-ep (3 seeds)
    plan = []
    for mkey in ("1D-FNO", "PhyCNN", "RT", "DeepONet", "RL"):
        for ep_budget in (20, 100):
            for seed in final.SEEDS:
                plan.append((mkey, ep_budget, seed))
    for seed in final.SEEDS:
        plan.append(("PhyCoD", 20, seed))

    all_summaries, all_cases_dfs = [], []
    for mkey, ep_budget, seed in plan:
        s, df_c = run_single_adaptation(
            final, train_mod, build_comparator_model,
            mkey, ep_budget, seed,
            blade_csv, geo_t, geo_bundle.feature_dim, base_args,
            tr_cases, va_cases, te_cases,
            sp_stats, cfg_ep, index, device, torch,
            runs_dir=out_runs_dir,
            resume=bool(args_cli.resume),
        )
        all_summaries.append(s)
        all_cases_dfs.append(df_c)

    aggregate_and_report(all_summaries, all_cases_dfs, out_dir=active_fs_dir)
    print(f"\nALL IEA 15-MW FEW-SHOT ADAPTATION RUNS FINISHED IN {(time.perf_counter()-t_all0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
