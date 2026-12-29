"""New runs only: per-case Full loss, full-set accumulation, paired eval logs."""
from __future__ import annotations
import sys
from pathlib import Path
for _p in (Path(__file__).resolve().parents[2], Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT))

import numpy as np
import torch

from scripts.benchmarks import train_fullorder_residual_baseline as residual
from scripts.benchmarks import train_transformer_physical_params_torch_only_alpha as full
from scripts.benchmarks.alpha_beta_from_scratch_losses import compute_alpha_beta_stage0_loss
from scripts.benchmarks.strict_nocore_protocol import (
    EXPERIMENT_DIR, PROTOCOL_ID, SEEDS, bind_runtime_paths, common_config, epoch_config,
    mean_metrics, preflight, read_schedule, resolve_case_paths, response_score, sha256,
    validation_epoch,
)

METRICS = ("total_loss", "response_loss", "spectrum_loss", "peak_time_loss",
           "lag_loss", "adaptive_phase_loss", "freq_loss", "x_ratio", "y_ratio",
           "last5_x_ratio", "last5_y_ratio", "x_guard", "last5_x_envelope_loss",
           "last5_y_envelope_loss")


def make_model_args(config: dict, model: str, project: Path) -> argparse.Namespace:
    args = residual.build_arg_parser().parse_args([
        "--output-dir", "unused", "--train-case-paths", "unused",
        "--valid-case-paths", "unused", "--temporal-model", model])
    for name, value in config.items():
        if name not in {"output_dir", "train_case_paths", "valid_case_paths", "device", "seed"} and hasattr(args, name):
            setattr(args, name, value)
    # Full stores None when the spectral window inherits the temporal window.
    args.load_spectral_window_size = full._infer_load_spectral_window_size(SimpleNamespace(**config))
    if args.load_spectral_window_size is None or args.load_spectral_window_size < 1:
        raise ValueError("The Full reference must resolve to a positive load-spectral window")
    args.temporal_model = model
    args.prediction_mode = "window_sequence"
    args.train_sampling = args.eval_sampling = "full_case"
    args.residual_window_size = args.residual_window_stride = 1001
    args.eval_window_size = args.eval_window_stride = 1001
    args.loss_protocol = "full_shared_response_kernel_v1"
    args.n_nodes, args.dof_per_node = 48, 6
    args.spatial_mlp_hidden_dim = args.temporal_ff_dim = 2 * int(config["d_model"])
    args.lstm_layers = int(config["n_temporal_layers"])
    args.blade_csv = str(project / "data/raw/nrel5mw/blade_master.csv")
    args.twist_column = str(config["base_phi_twist_column"])
    args.phi_sign = float(config["base_phi_sign"])
    args.residual_clip = 0.0
    args.w_full = 0.0
    args.w_residual_amp = args.w_residual_smooth = args.w_small_response_silence = 0.0
    args.w_envelope_x = config["w_stage0_last5_x_envelope"]
    args.w_envelope_y = config["w_stage0_last5_y_envelope"]
    args.envelope_window_seconds = config["stage0_envelope_window_seconds"]
    args.amplitude_curriculum_mode = "full_history_replay"
    args.optimizer_update_mode = "full_set_accumulation"
    args.batch_size = args.case_batch_size = 32
    args.valid_every = 5
    args.ratio_mse_floor = args.last5_ratio_mse_floor = 1e-12
    args.zero_init_head = True
    args.best_start_epoch = 1
    args.use_x_constraint_for_best = False
    args.x_best_constraint_max = math.inf
    return args


def indices_for(n_nodes: int, device) -> dict:
    x = torch.arange(n_nodes, device=device) * 6
    y = x + 1
    return {"x_idx": x, "y_idx": y, "last5_x_idx": x[-5:],
            "last5_y_idx": y[-5:], "tip_y_idx": int(y[-1])}


def forward_batch(model, cases, geometry):
    out = model(**{
        name: torch.stack([getattr(c, attr) for c in cases]).float()
        for name, attr in (("u_static", "u_static"), ("v_static", "v_static"),
                           ("a_static", "a_static"), ("F", "F_raw"))
    }, geometry_features=geometry.float(), load_spectral_features=(
        torch.stack([c.F_spectral for c in cases]).float()
        if cases[0].F_spectral is not None else None))
    # Float32 encoder/decoder; retain the unrounded baseline and float64 loss.
    return torch.stack([c.u_static for c in cases]) + out["residual"].double()


def case_loss(pred, case, cfg, indices):
    adapter = SimpleNamespace(
        u_teacher=case.u_teacher, u_static=case.u_static, loss_cache=getattr(case, "loss_cache", None),
        base_x_mse=case.base_x_mse, base_y_mse=case.base_y_mse,
        base_last5_x_mse=case.base_last5_x_mse, base_last5_y_mse=case.base_last5_y_mse,
        base_tip_y_mse=float(torch.mean((case.u_static[:, indices["tip_y_idx"]]
                                       - case.u_teacher[:, indices["tip_y_idx"]]) ** 2)),
    )
    theta = pred.new_zeros((1, pred.shape[0], 3))
    metrics = full.compute_response_loss(u_pred=pred.unsqueeze(0), case=adapter,
                                        cfg=cfg, theta=theta, theta_aux=None, **indices)
    envelope = compute_alpha_beta_stage0_loss(
        pred=pred, teacher=case.u_teacher, static=case.u_static, theta=theta[0],
        registry=None, cfg=cfg, last5_x_idx=indices["last5_x_idx"],
        last5_y_idx=indices["last5_y_idx"], dt=float(cfg.dt))
    metrics["total_loss"] = metrics["total_loss"] + envelope["alpha_beta_stage0_loss"]
    metrics.update(envelope)
    return metrics


def detach_metrics(metrics):
    row = {k: float(metrics[k].detach().cpu()) for k in METRICS}
    if not all(math.isfinite(v) for v in row.values()):
        raise FloatingPointError(f"Nonfinite response metric: {row}")
    return row


def train_epoch(model, cases, geometry, cfg, indices, optimizer, batch_size):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    rows = []
    for start in range(0, len(cases), batch_size):
        batch = cases[start:start + batch_size]
        predictions = forward_batch(model, batch, geometry)
        losses = []
        for pred, case in zip(predictions, batch):
            metrics = case_loss(pred, case, cfg, indices)
            rows.append(detach_metrics(metrics))
            losses.append(metrics["total_loss"])
        (torch.stack(losses).sum() / len(cases)).backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.grad_clip_norm))
    if not torch.isfinite(norm):
        raise FloatingPointError("Nonfinite accumulated gradient")
    optimizer.step()
    return mean_metrics(rows)


def evaluate_cases(model, cases, geometry, cfg, indices, batch_size):
    model.eval()
    rows = []
    with torch.no_grad():
        for start in range(0, len(cases), batch_size):
            batch = cases[start:start + batch_size]
            predictions = forward_batch(model, batch, geometry)
            for pred, case in zip(predictions, batch):
                rows.append(detach_metrics(case_loss(pred, case, cfg, indices)))
    return mean_metrics(rows), rows


def response_metrics(pred, case, indices):
    diff = pred - case.u_teacher
    result = {}
    for key, index_name, base_name in (
        ("x_ratio", "x_idx", "base_x_mse"), ("y_ratio", "y_idx", "base_y_mse"),
        ("last5_x_ratio", "last5_x_idx", "base_last5_x_mse"),
        ("last5_y_ratio", "last5_y_idx", "base_last5_y_mse"),
    ):
        value = (diff[:, indices[index_name]] ** 2).mean() / max(float(getattr(case, base_name)), 1e-12)
        result[key] = float(value.detach().cpu())
    if not all(math.isfinite(v) for v in result.values()):
        raise FloatingPointError("Nonfinite post-update response score")
    return result


def evaluate_response_cases(model, cases, geometry, indices, batch_size):
    model.eval()
    rows = []
    with torch.no_grad():
        for start in range(0, len(cases), batch_size):
            batch = cases[start:start + batch_size]
            predictions = forward_batch(model, batch, geometry)
            rows.extend(response_metrics(pred, case, indices) for pred, case in zip(predictions, batch))
    return mean_metrics(rows), rows


def fit_common_spectral_stats(cases):
    return full.fit_load_spectral_normalization(train_cases=cases)


def save_checkpoint(path, model, optimizer, epoch, cfg, model_args, spectral, best_epoch, best_score):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({"protocol_id": PROTOCOL_ID, "epoch": epoch,
                "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                "args": vars(model_args), "effective_cfg": vars(cfg),
                "best_epoch": best_epoch, "best_score": best_score,
                "residual_scale": model.residual_scale.detach().cpu().reshape(-1),
                "spectral_mean": spectral[0], "spectral_std": spectral[1]}, tmp)
    os.replace(tmp, path)


def run(args):
    bundle, project = args.bundle_root.resolve(), args.project_root.resolve()
    preflight(bundle, project)
    reference_path = bundle / f"references/seed_{args.seed}.json"
    reference = json.loads(reference_path.read_text())
    config = reference["config"]
    schedule = read_schedule(bundle / f"references/full_history_{args.seed}.csv")
    if not torch.cuda.is_available() and args.device != "cpu":
        raise RuntimeError("CUDA is unavailable; refusing silent CPU training")
    device = torch.device(args.device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    full.configure_torch_fast_runtime(str(device), allow_tf32_encoder=bool(config["allow_tf32_encoder"]),
                                     matmul_precision=str(config["matmul_precision"]))
    model_args = make_model_args(config, args.temporal_model, project)
    model_args.batch_size = model_args.case_batch_size = args.case_batch_size
    paths = {s: resolve_case_paths(reference, s, project) for s in ("train", "valid")}
    if set(paths["train"]) & set(paths["valid"]):
        raise ValueError("Training/validation overlap")
    out = args.output_dir.resolve()
    expected = (project / "result" / EXPERIMENT_DIR / f"residual_{args.temporal_model}" / f"seed_{args.seed}").resolve()
    if out != expected:
        raise ValueError(f"Output must be the isolated new run directory: {expected}")
    out.mkdir(parents=True, exist_ok=False)
    bind_runtime_paths(model_args, out, paths, args.seed, str(device))
    manifest = {
        "protocol_id": PROTOCOL_ID, "seed": args.seed, "temporal_model": args.temporal_model,
        "bundle_manifest_sha256": sha256(bundle / "bundle_manifest.json"),
        "reference_sha256": sha256(reference_path), "reference_config": config,
        "shared_loss_base_config": common_config(config),
        "schedule_sha256": sha256(bundle / f"references/full_history_{args.seed}.csv"),
        "model_args": vars(model_args), "optimizer_updates_per_epoch": 1,
        "case_loss_reduction": "equal case mean before full-set backward/step",
        "evaluation": "fixed post-update checkpoint; eval mode; same four per-case response ratios for both splits",
        "train_evaluation_epochs": list(range(1, 241)),
        "valid_evaluation_epochs": [e for e in range(1, 241) if validation_epoch(e)],
        "normalization": "Full fit_load_spectral_normalization, fitted on training cases only",
        "alignment_cache": "Full in-memory teacher-side caches, with the same reference setting",
        "timing": "train_seconds excludes post-update train evaluation, validation and checkpoint I/O",
        "selection": "Full teacher_goal response formula; validation epochs from 1; no X eligibility gate",
        "physical_regularizers": "absent: no alpha/slow-fast/gate outputs",
        "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "inputs": {s: [{"path": str(p), "sha256": sha256(p)} for p in ps] for s, ps in paths.items()},
        "formal_test_used": False,
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    datasets = {s: residual.load_cases_with_progress(
        ps, split_name=s, device=device, dtype=torch.float64, max_steps=None,
        args=model_args, output_dir=out) for s, ps in paths.items()}
    geo = residual.build_blade_geometry_features(residual.BladeGeometryFeatureConfig(
        blade_csv=model_args.blade_csv, twist_column=model_args.twist_column,
        phi_sign=model_args.phi_sign, exclude_root_station=True))
    geometry = torch.as_tensor(geo.features, dtype=torch.float32, device=device)
    scale = residual.fit_residual_scale(datasets["train"], floor=model_args.residual_scale_floor)
    spectral = fit_common_spectral_stats(datasets["train"])
    model = residual.FullOrderResidualBaseline(temporal_model=args.temporal_model,
        geometry_dim=geometry.shape[-1], residual_scale=scale, args=model_args).to(device)
    if spectral[0] is not None and spectral[1] is not None:
        model.encoder.set_load_spectral_normalization(*spectral)
    index = indices_for(48, device)
    initial_cfg = epoch_config(config, schedule[0])
    full.prime_alignment_loss_caches(cases=datasets["train"] + datasets["valid"], cfg=initial_cfg,
                                    x_idx=index["x_idx"], y_idx=index["y_idx"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["lr"]),
                                  weight_decay=float(config["weight_decay"]))
    best_epoch, best_score = -1, math.inf
    with (out / "training_history.csv").open("w", newline="") as hf,\
         (out / "evaluation_history.csv").open("w", newline="") as ef,\
         (out / "case_evaluation.csv").open("w", newline="") as cf:
        hist = csv.DictWriter(hf, fieldnames=["epoch", "lr", "w_envelope_x", "w_last5_x", "w_peak_x",
            "optimizer_updates", "online_total_loss", "online_response_score",
            "post_update_train_response_score", "valid_response_score",
            "train_seconds", "train_evaluation_seconds", "validation_seconds",
            "valid_ran", "best_epoch", "best_score"])
        ev = csv.DictWriter(ef, fieldnames=["epoch", "split", "evaluation_kind", "num_cases", "response_score", "selection_score", *METRICS])
        case_writer = csv.DictWriter(cf, fieldnames=["epoch", "split", "evaluation_kind", "case", "response_score", *METRICS])
        hist.writeheader(); ev.writeheader(); case_writer.writeheader()
        for epoch, scheduled in enumerate(schedule, 1):
            cfg = epoch_config(config, scheduled)
            for group in optimizer.param_groups:
                group["lr"] = scheduled["lr"]
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            online = train_epoch(model, datasets["train"], geometry, cfg, index, optimizer, args.case_batch_size)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            train_seconds = time.perf_counter() - start
            valid_ran = validation_epoch(epoch)
            valid_response = ""
            start = time.perf_counter()
            train_summary, train_rows = evaluate_response_cases(
                model, datasets["train"], geometry, index, args.case_batch_size)
            train_evaluation_seconds = time.perf_counter() - start
            post_train_score = response_score(train_summary)
            ev.writerow({"epoch": epoch, "split": "train", "evaluation_kind": "response_only",
                         "num_cases": len(train_rows), "response_score": post_train_score, **train_summary})
            for case, row in zip(datasets["train"], train_rows):
                case_writer.writerow({"epoch": epoch, "split": "train", "evaluation_kind": "response_only",
                                      "case": case.name, "response_score": response_score(row), **row})
            validation_seconds = 0.0
            if valid_ran:
                start = time.perf_counter()
                summary, case_rows = evaluate_cases(model, datasets["valid"], geometry, cfg, index, args.case_batch_size)
                validation_seconds = time.perf_counter() - start
                score = full.select_best_score(summary, cfg)
                valid_response = response_score(summary)
                ev.writerow({"epoch": epoch, "split": "valid", "evaluation_kind": "shared_objective",
                             "num_cases": len(case_rows), "response_score": valid_response,
                             "selection_score": score, **summary})
                for case, row in zip(datasets["valid"], case_rows):
                    case_writer.writerow({"epoch": epoch, "split": "valid", "evaluation_kind": "shared_objective",
                                          "case": case.name, "response_score": response_score(row), **row})
                if score < best_score:
                    best_epoch, best_score = epoch, score
                    save_checkpoint(out / "best_fullorder_residual_baseline.pt", model, optimizer,
                                    epoch, cfg, model_args, spectral, best_epoch, best_score)
            ef.flush(); cf.flush()
            if epoch % 10 == 0:
                save_checkpoint(out / f"checkpoint_epoch_{epoch:04d}.pt", model, optimizer,
                                epoch, cfg, model_args, spectral, best_epoch, best_score)
            hist.writerow({"epoch": epoch, "lr": scheduled["lr"], "optimizer_updates": 1,
                           "w_envelope_x": cfg.w_stage0_last5_x_envelope,
                           "w_last5_x": cfg.w_last5_x, "w_peak_x": cfg.w_peak_x,
                           "online_total_loss": online["total_loss"],
                           "online_response_score": response_score(online),
                           "post_update_train_response_score": post_train_score,
                           "train_seconds": train_seconds,
                           "train_evaluation_seconds": train_evaluation_seconds,
                           "validation_seconds": validation_seconds,
                           "valid_response_score": valid_response, "valid_ran": int(valid_ran),
                           "best_epoch": best_epoch, "best_score": best_score})
            hf.flush()
            print(f"epoch={epoch:03d} online_loss={online['total_loss']:.6g} train_score={post_train_score:.6g} valid_score={valid_response} best_epoch={best_epoch} best={best_score:.6g}", flush=True)
    save_checkpoint(out / "last_fullorder_residual_baseline.pt", model, optimizer,
                    240, cfg, model_args, spectral, best_epoch, best_score)
    (out / "training_summary.json").write_text(json.dumps({
        "protocol_id": PROTOCOL_ID, "status": "complete", "epochs": 240,
        "best_epoch": best_epoch, "best_score": best_score, "formal_test_used": False,
        "best_checkpoint": str(out / "best_fullorder_residual_baseline.pt")}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-root", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--temporal-model", choices=("transformer", "lstm"), required=True)
    parser.add_argument("--case-batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    arguments = parser.parse_args()
    if arguments.case_batch_size < 1:
        parser.error("case-batch-size must be positive")
    run(arguments)
