"""Standalone resumable trainer & full evaluator for Comparator Benchmark external AI baselines.

Runs 1D-FNO, DeepONet, and PhyCNN under the EXACT frozen data splits, 3 seeds,
240-epoch curriculum, and machine-exact vectorized `full_shared_response_kernel_v1`
loss protocol used for PhyCoD / RT / RL.

All outputs are stored exclusively under `metrics/six_model_benchmark/comparators/` without ever
modifying `result/paper_final_v1/` or `paper/`.
"""
from __future__ import annotations

import argparse
import csv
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

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "benchmarks"))
sys.path.insert(0, str(ROOT / "scripts" / "benchmarks"))
import finalize_and_verify_nrel5mw as final

OUT_DATA = final.OUT
COMPARATORS_DIR = ROOT / "metrics" / "six_model_benchmark" / "comparators"
CACHE_DIR = COMPARATORS_DIR / "feature_cache"
ALL_MODELS = ("fno1d", "deeponet", "phycnn")
ALL_SEEDS = (20240515, 20240516, 20240517)
DT = 0.01


def _install_dynamo_stub() -> None:
    if "torch._dynamo" not in sys.modules:
        stub = types.ModuleType("torch._dynamo")
        stub.disable = lambda fn=None, recursive=True: (fn if fn is not None else (lambda f: f))
        stub.graph_break = lambda: None
        stub.is_compiling = lambda: False
        sys.modules["torch._dynamo"] = stub


def load_cached_split(train_mod, split_name: str, args: argparse.Namespace, device, limit: int | None = None):
    """Load split cases from frozen data + SHA-256 verified spectral feature cache."""
    torch = train_mod.torch
    rows = final.read_csv(OUT_DATA / f"00_protocol/{split_name}_manifest.csv")
    if limit is not None:
        rows = rows[:limit]
    loading_args = argparse.Namespace(**{**vars(args), "use_load_spectral_features": False})
    cases = []
    for r in rows:
        src = OUT_DATA / r["path"]
        digest = final.sha(src)
        cache_pt = CACHE_DIR / f"{split_name}__{r['case_name']}__{digest[:16]}.pt"
        if not cache_pt.exists():
            raise FileNotFoundError(
                f"Missing feature cache {cache_pt}. Run build_comparator_feature_cache.py first."
            )
        payload = torch.load(cache_pt, map_location="cpu", weights_only=True)
        if payload["input_sha256"] != digest or payload["torch"] != str(torch.__version__):
            raise ValueError(f"Feature cache provenance mismatch for {r['case_name']}")
        c = train_mod.residual.load_case(src, device=device, dtype=torch.float64, max_steps=None, args=loading_args)
        c.F_spectral = payload["features"].to(device=device, dtype=torch.float32)
        c.manifest_row = r
        cases.append(c)
    return cases


def calc_uva_scores(pred: np.ndarray, ref: np.ndarray, base: np.ndarray, t_slice=slice(None)) -> dict[str, float]:
    out = {}
    for q, (up, ur, ub) in (
        ("u", (pred, ref, base)),
        ("v", (np.gradient(pred, DT, axis=0, edge_order=2),
               np.gradient(ref, DT, axis=0, edge_order=2),
               np.gradient(base, DT, axis=0, edge_order=2))),
        ("a", (np.gradient(np.gradient(pred, DT, axis=0, edge_order=2), DT, axis=0, edge_order=2),
               np.gradient(np.gradient(ref, DT, axis=0, edge_order=2), DT, axis=0, edge_order=2),
               np.gradient(np.gradient(base, DT, axis=0, edge_order=2), DT, axis=0, edge_order=2))),
    ):
        p, r, b = up[t_slice], ur[t_slice], ub[t_slice]
        for axis, offset in (("X", 0), ("Y", 1)):
            cols = np.arange(offset, 288, 6)
            mf_p = float(np.mean((p[:, cols] - r[:, cols]) ** 2))
            mf_b = float(np.mean((b[:, cols] - r[:, cols]) ** 2))
            ml_p = float(np.mean((p[:, cols[-5:]] - r[:, cols[-5:]]) ** 2))
            ml_b = float(np.mean((b[:, cols[-5:]] - r[:, cols[-5:]]) ** 2))
            mt_p = float(np.mean((p[:, cols[-1]] - r[:, cols[-1]]) ** 2))
            mt_b = float(np.mean((b[:, cols[-1]] - r[:, cols[-1]]) ** 2))
            out[f"{q}_S_{axis}"] = 0.4 * (mf_p / mf_b) + 0.4 * (ml_p / ml_b) + 0.2 * (mt_p / mt_b)
            out[f"{q}_full_rmse_{axis}"] = float(np.sqrt(mf_p))
            out[f"{q}_tip_rmse_{axis}"] = float(np.sqrt(mt_p))
        out[f"{q}_S_XY"] = 0.6 * out[f"{q}_S_X"] + 0.4 * out[f"{q}_S_Y"]
    return out


def verify_exact_fast_loss(train_mod, sample_case, cfg, index) -> None:
    """Assert that vectorized lag loss matches frozen loop to < 1e-12 before training."""
    torch = train_mod.torch
    from src.student.transformer import frequency_losses as fl
    from fast_alignment_loss import install_exact_fast_alignment_loss

    orig_fn = fl.peak_and_lag_alignment_loss_from_cache
    p0 = (sample_case.u_static + 0.05 * torch.randn_like(sample_case.u_static)).detach().requires_grad_(True)
    p1 = p0.detach().clone().requires_grad_(True)
    out_orig = orig_fn(p0, sample_case.loss_cache["align_x"])
    (out_orig["peak_time_loss"] + out_orig["lag_loss"]).backward()

    install_exact_fast_alignment_loss(train_mod)
    out_fast = train_mod.full.peak_and_lag_alignment_loss_from_cache(p1, sample_case.loss_cache["align_x"])
    (out_fast["peak_time_loss"] + out_fast["lag_loss"]).backward()

    val_diff = abs(float(out_orig["lag_loss"]) - float(out_fast["lag_loss"]))
    grad_diff = float((p0.grad - p1.grad).abs().max())
    print(f"EXACT_LOSS_VERIFIED: lag_val_diff={val_diff:.3e}, max_grad_diff={grad_diff:.3e}", flush=True)
    if val_diff > 1e-12 or grad_diff > 1e-12:
        raise RuntimeError(f"Fast loss precision check failed: val={val_diff}, grad={grad_diff}")


def _case_to_device(c, device):
    """Move a ResidualCase's tensors to target device on demand (keeps eval sets off VRAM during training)."""
    return types.SimpleNamespace(
        path=c.path, name=c.name,
        time=c.time.to(device),
        u_teacher=c.u_teacher.to(device),
        u_static=c.u_static.to(device),
        v_static=c.v_static.to(device),
        a_static=c.a_static.to(device),
        F_raw=c.F_raw.to(device),
        F_spectral=c.F_spectral.to(device) if c.F_spectral is not None else None,
        base_full_mse=c.base_full_mse, base_x_mse=c.base_x_mse, base_y_mse=c.base_y_mse,
        base_last5_x_mse=c.base_last5_x_mse, base_last5_y_mse=c.base_last5_y_mse,
    )


def evaluate_and_save(
    train_mod,
    model,
    geometry,
    model_name: str,
    seed: int,
    run_dir: Path,
    eval_datasets: dict,
    device,
    save_npz: bool = True,
) -> dict:
    """Evaluate best checkpoint on main31, continuation20s (0-20s & 10-20s), engineering9_A + latency."""
    torch = train_mod.torch
    model.eval()
    summary = {"model": model_name, "seed": seed, "n_params": sum(p.numel() for p in model.parameters() if p.requires_grad)}
    all_case_rows = []

    with torch.inference_mode():
        for split_name, cases in eval_datasets.items():
            pred_dir = run_dir / "predictions" / split_name
            if save_npz:
                pred_dir.mkdir(parents=True, exist_ok=True)
            split_metrics = []
            split_metrics_post = []
            for c_cpu in cases:
                c = _case_to_device(c_cpu, device)
                pred = train_mod.forward_batch(model, [c], geometry)[0].cpu().numpy().astype(np.float64)
                ref = c_cpu.u_teacher.cpu().numpy().astype(np.float64)
                base = c_cpu.u_static.cpu().numpy().astype(np.float64)
                if not np.isfinite(pred).all():
                    raise FloatingPointError(f"Non-finite prediction for {model_name} seed={seed} {split_name}/{c.name}")
                if save_npz:
                    np.savez_compressed(
                        pred_dir / f"{c.name}_prediction.npz",
                        time=c_cpu.time.cpu().numpy().astype(np.float64),
                        u_pred=pred,
                        u_teacher=ref,
                        u_base_static=base,
                    )
                m_full = calc_uva_scores(pred, ref, base)
                split_metrics.append(m_full)
                all_case_rows.append({"model": model_name, "seed": seed, "split": split_name, "case_name": c.name, **m_full})
                if split_name == "continuation20s" and pred.shape[0] >= 1500:
                    m_post = calc_uva_scores(pred, ref, base, t_slice=slice(1001, None))
                    split_metrics_post.append(m_post)
                    all_case_rows.append({"model": model_name, "seed": seed, "split": "continuation20s_10_20s", "case_name": c.name, **m_post})
                del c

            df_s = pd.DataFrame(split_metrics)
            for k in ("u_S_X", "u_S_Y", "u_S_XY", "v_S_XY", "a_S_XY"):
                summary[f"{split_name}__{k}"] = float(df_s[k].mean())
            if split_metrics_post:
                df_p = pd.DataFrame(split_metrics_post)
                for k in ("u_S_X", "u_S_Y", "u_S_XY", "v_S_XY", "a_S_XY"):
                    summary[f"continuation20s_10_20s__{k}"] = float(df_p[k].mean())

        # Latency benchmark on 10-s shared sweep case (batch=1 and batch=4)
        c_lat_cpu = next((c for c in eval_datasets["main31"] if c.name == "highamp_20261116_02"), eval_datasets["main31"][0])
        c_lat = _case_to_device(c_lat_cpu, device)
        for _ in range(3):
            _ = train_mod.forward_batch(model, [c_lat], geometry)
        torch.cuda.synchronize()
        t1_list = []
        for _ in range(10):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = train_mod.forward_batch(model, [c_lat], geometry)
            torch.cuda.synchronize()
            t1_list.append((time.perf_counter() - t0) * 1000.0)
        summary["infer_10s_single_ms"] = float(np.median(t1_list))

        batch4 = [c_lat, c_lat, c_lat, c_lat]
        for _ in range(2):
            _ = train_mod.forward_batch(model, batch4, geometry)
        torch.cuda.synchronize()
        t4_list = []
        for _ in range(6):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = train_mod.forward_batch(model, batch4, geometry)
            torch.cuda.synchronize()
            t4_list.append((time.perf_counter() - t0) * 1000.0 / 4.0)
        summary["infer_10s_batch4_ms_per_case"] = float(np.median(t4_list))

    pd.DataFrame(all_case_rows).to_csv(run_dir / "eval_case_metrics.csv", index=False)
    (run_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def train_one_run(
    *,
    train_mod,
    model_name: str,
    seed: int,
    epochs: int,
    case_batch_size: int,
    run_root: Path,
    datasets_cache: dict,
    eval_datasets: dict,
    device,
    smoke: bool,
) -> dict:
    torch = train_mod.torch
    from neural_comparators import build_comparator_model

    run_dir = run_root / model_name / f"seed_{seed}"
    eval_done = run_dir / "eval_summary.json"
    if eval_done.exists() and not smoke:
        print(f"[SKIP] {model_name} seed={seed} already completed ({eval_done})", flush=True)
        return json.loads(eval_done.read_text(encoding="utf-8"))

    run_dir.mkdir(parents=True, exist_ok=True)
    bundle = OUT_DATA / "00_protocol/frozen_training"
    ref = json.loads((bundle / f"references/seed_{seed}.json").read_text(encoding="utf-8"))
    config = ref["config"]
    schedule = train_mod.read_schedule(bundle / f"references/full_history_{seed}.csv")[:epochs]
    model_args = train_mod.make_model_args(config, "transformer", ROOT)
    model_args.blade_csv = str(OUT_DATA / "00_protocol/blade_master.csv")
    model_args.batch_size = model_args.case_batch_size = case_batch_size

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    geo = train_mod.residual.build_blade_geometry_features(train_mod.residual.BladeGeometryFeatureConfig(
        blade_csv=model_args.blade_csv, twist_column=model_args.twist_column,
        phi_sign=model_args.phi_sign, exclude_root_station=True))
    geometry = torch.as_tensor(geo.features, dtype=torch.float32, device=device)

    train_cases = datasets_cache["train"]
    valid_cases = datasets_cache["valid"]
    scale = train_mod.residual.fit_residual_scale(train_cases, floor=model_args.residual_scale_floor)
    spectral = train_mod.fit_common_spectral_stats(train_cases)

    model = build_comparator_model(
        model_name,
        residual_mod=train_mod.residual,
        geometry_dim=geometry.shape[-1],
        residual_scale=scale,
        args=model_args,
    ).to(device)
    if spectral[0] is not None and spectral[1] is not None:
        model.encoder.set_load_spectral_normalization(*spectral)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    index = train_mod.indices_for(48, device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(config["lr"]), weight_decay=float(config["weight_decay"])
    )

    start_epoch = 1
    best_epoch, best_score = -1, math.inf
    last_ckpt = run_dir / "last_checkpoint.pt"
    best_ckpt = run_dir / "best.pt"
    hist_csv = run_dir / "training_history.csv"

    # Resume from last_checkpoint.pt if interrupted mid-training
    if last_ckpt.exists() and not smoke:
        ckpt = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_epoch = int(ckpt["best_epoch"])
        best_score = float(ckpt["best_score"])
        print(f"[RESUME] {model_name} seed={seed} from epoch {start_epoch}/{epochs} (best={best_score:.5f} @ ep {best_epoch})", flush=True)
    else:
        print(f"\n[START] {model_name} seed={seed} | params={n_params:,d} | train={len(train_cases)} valid={len(valid_cases)} | epochs={epochs}", flush=True)

    fieldnames = [
        "epoch", "lr", "online_total_loss", "online_response_score",
        "post_train_response_score", "valid_response_score", "valid_selection_score",
        "train_seconds", "valid_seconds", "valid_ran", "best_epoch", "best_score",
    ]
    mode = "a" if (hist_csv.exists() and start_epoch > 1) else "w"
    total_wall_start = time.perf_counter()

    with hist_csv.open(mode, newline="", encoding="utf-8") as hf:
        writer = csv.DictWriter(hf, fieldnames=fieldnames)
        if mode == "w":
            writer.writeheader()

        for epoch in range(start_epoch, epochs + 1):
            scheduled = schedule[epoch - 1]
            cfg = train_mod.epoch_config(config, scheduled)
            for g in optimizer.param_groups:
                g["lr"] = scheduled["lr"]

            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            online = train_mod.train_epoch(model, train_cases, geometry, cfg, index, optimizer, case_batch_size)
            torch.cuda.synchronize(device)
            train_s = time.perf_counter() - t0

            train_resp_summary, _ = train_mod.evaluate_response_cases(model, train_cases, geometry, index, case_batch_size)
            post_train_score = train_mod.response_score(train_resp_summary)

            valid_ran = bool(train_mod.validation_epoch(epoch) or epoch == epochs or smoke)
            valid_s = 0.0
            valid_resp = ""
            valid_sel = ""
            if valid_ran:
                torch.cuda.synchronize(device)
                tv0 = time.perf_counter()
                v_summary, _ = train_mod.evaluate_cases(model, valid_cases, geometry, cfg, index, case_batch_size)
                torch.cuda.synchronize(device)
                valid_s = time.perf_counter() - tv0
                sel_score = float(train_mod.full.select_best_score(v_summary, cfg))
                valid_resp = train_mod.response_score(v_summary)
                valid_sel = sel_score
                if sel_score < best_score:
                    best_epoch, best_score = epoch, sel_score
                    tmp = best_ckpt.with_suffix(".pt.tmp")
                    torch.save({
                        "model_name": model_name, "seed": seed, "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "best_epoch": best_epoch, "best_score": best_score,
                        "residual_scale": model.residual_scale.detach().cpu().reshape(-1),
                        "spectral_mean": spectral[0], "spectral_std": spectral[1],
                        "n_params": n_params,
                    }, tmp)
                    os.replace(tmp, best_ckpt)

            writer.writerow({
                "epoch": epoch, "lr": scheduled["lr"],
                "online_total_loss": online["total_loss"],
                "online_response_score": train_mod.response_score(online),
                "post_train_response_score": post_train_score,
                "valid_response_score": valid_resp,
                "valid_selection_score": valid_sel,
                "train_seconds": round(train_s, 3),
                "valid_seconds": round(valid_s, 3),
                "valid_ran": int(valid_ran),
                "best_epoch": best_epoch,
                "best_score": best_score,
            })
            hf.flush()

            if epoch % 20 == 0 or epoch == epochs:
                tmp = last_ckpt.with_suffix(".pt.tmp")
                torch.save({
                    "model_name": model_name, "seed": seed, "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_epoch": best_epoch, "best_score": best_score,
                    "residual_scale": model.residual_scale.detach().cpu().reshape(-1),
                    "spectral_mean": spectral[0], "spectral_std": spectral[1],
                }, tmp)
                os.replace(tmp, last_ckpt)

            if epoch == 1 or epoch % 10 == 0 or valid_ran:
                v_str = f"{valid_resp:.4f}" if isinstance(valid_resp, float) else "-"
                print(
                    f"  [{model_name}|s{seed}] ep={epoch:03d}/{epochs} "
                    f"loss={online['total_loss']:.4f} tr_S={post_train_score:.4f} va_S={v_str} "
                    f"best={best_score:.4f}@ep{best_epoch} ({train_s:.1f}s+{valid_s:.1f}s)",
                    flush=True,
                )

    total_train_h = (time.perf_counter() - total_wall_start) / 3600.0
    (run_dir / "training_summary.json").write_text(json.dumps({
        "model": model_name, "seed": seed, "epochs": epochs, "n_params": n_params,
        "best_epoch": best_epoch, "best_score": best_score,
        "session_wall_hours": round(total_train_h, 4),
        "device": torch.cuda.get_device_name(device),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / 1e9, 3),
    }, indent=2), encoding="utf-8")

    # Load best checkpoint and run full 3-split evaluation
    best_payload = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(best_payload["model_state_dict"], strict=True)
    eval_summary = evaluate_and_save(
        train_mod, model, geometry, model_name, seed, run_dir, eval_datasets, device, save_npz=(not smoke)
    )
    eval_summary["best_epoch"] = best_epoch
    eval_summary["train_wall_hours"] = round(total_train_h, 4)
    (run_dir / "eval_summary.json").write_text(json.dumps(eval_summary, indent=2), encoding="utf-8")
    print(
        f"[DONE] {model_name} seed={seed} | main31 u_S_XY={eval_summary['main31__u_S_XY']:.3f}, "
        f"v_S_XY={eval_summary['main31__v_S_XY']:.3f}, a_S_XY={eval_summary['main31__a_S_XY']:.2f} | "
        f"20s(10-20s) u_S_XY={eval_summary.get('continuation20s_10_20s__u_S_XY', float('nan')):.3f} | "
        f"Aero u_S_XY={eval_summary['engineering9_A__u_S_XY']:.3f} | "
        f"infer={eval_summary['infer_10s_single_ms']:.2f}ms",
        flush=True,
    )
    return eval_summary


def write_aggregate_table(run_root: Path) -> None:
    rows = []
    for p in sorted(run_root.glob("*/*/eval_summary.json")):
        rows.append(json.loads(p.read_text(encoding="utf-8")))
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(run_root.parent / "comparators_by_seed_summary.csv", index=False)
    num_cols = [c for c in df.columns if c not in ("model", "seed")]
    agg = df.groupby("model", sort=False)[num_cols].agg(["mean", "std"]).reset_index()
    agg.columns = ["model"] + [f"{a}_{b}" for a, b in agg.columns[1:]]
    agg.to_csv(run_root.parent / "comparators_model_means.csv", index=False)
    print(f"\nUpdated aggregate tables under {run_root.parent}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=ALL_MODELS, default=list(ALL_MODELS))
    parser.add_argument("--seeds", nargs="+", type=int, choices=ALL_SEEDS, default=list(ALL_SEEDS))
    parser.add_argument("--epochs", type=int, default=240)
    parser.add_argument("--case-batch-size", type=int, default=12)
    parser.add_argument("--smoke", action="store_true", help="Fast 1-epoch end-to-end smoke test into _smoke_test/")
    args = parser.parse_args()

    _install_dynamo_stub()
    train_mod, device = final.runtime()
    torch = train_mod.torch
    print(f"Device: {torch.cuda.get_device_name(device)} | VRAM={torch.cuda.get_device_properties(device).total_memory/1e9:.2f} GB", flush=True)

    bundle = OUT_DATA / "00_protocol/frozen_training"
    ref0 = json.loads((bundle / "references/seed_20240515.json").read_text(encoding="utf-8"))
    config0 = ref0["config"]
    schedule0 = train_mod.read_schedule(bundle / "references/full_history_20240515.csv")
    base_args = train_mod.make_model_args(config0, "transformer", ROOT)
    base_args.blade_csv = str(OUT_DATA / "00_protocol/blade_master.csv")

    cpu_dev = torch.device("cpu")
    t_load = time.perf_counter()
    if args.smoke:
        train_cases = load_cached_split(train_mod, "train", base_args, device, limit=14)
        valid_cases = load_cached_split(train_mod, "valid", base_args, device, limit=4)
        eval_datasets = {
            "main31": load_cached_split(train_mod, "main31", base_args, cpu_dev, limit=2),
            "continuation20s": load_cached_split(train_mod, "continuation20s", base_args, cpu_dev, limit=1),
            "engineering9_A": load_cached_split(train_mod, "engineering9_A", base_args, cpu_dev, limit=2),
        }
        run_root = COMPARATORS_DIR / "_smoke_test"
        epochs = 1
    else:
        train_cases = load_cached_split(train_mod, "train", base_args, device)
        valid_cases = load_cached_split(train_mod, "valid", base_args, device)
        eval_datasets = {
            "main31": load_cached_split(train_mod, "main31", base_args, cpu_dev),
            "continuation20s": load_cached_split(train_mod, "continuation20s", base_args, cpu_dev),
            "engineering9_A": load_cached_split(train_mod, "engineering9_A", base_args, cpu_dev),
        }
        run_root = COMPARATORS_DIR / "runs"
        epochs = int(args.epochs)
    print(f"Loaded all cached splits in {time.perf_counter() - t_load:.2f}s", flush=True)

    # Prime teacher-side alignment caches once for all models/seeds
    index = train_mod.indices_for(48, device)
    cfg0 = train_mod.epoch_config(config0, schedule0[0])
    train_mod.full.prime_alignment_loss_caches(cases=train_cases + valid_cases, cfg=cfg0, x_idx=index["x_idx"], y_idx=index["y_idx"])

    # Verify exact zero-error vectorized lag loss before installing
    verify_exact_fast_loss(train_mod, train_cases[0], cfg0, index)

    datasets_cache = {"train": train_cases, "valid": valid_cases}
    for model_name in args.models:
        for seed in args.seeds:
            train_one_run(
                train_mod=train_mod,
                model_name=model_name,
                seed=seed,
                epochs=epochs,
                case_batch_size=args.case_batch_size,
                run_root=run_root,
                datasets_cache=datasets_cache,
                eval_datasets=eval_datasets,
                device=device,
                smoke=args.smoke,
            )
            if not args.smoke:
                write_aggregate_table(run_root)

    print("\nALL_REQUESTED_COMPARATOR_RUNS_FINISHED", flush=True)


if __name__ == "__main__":
    main()
