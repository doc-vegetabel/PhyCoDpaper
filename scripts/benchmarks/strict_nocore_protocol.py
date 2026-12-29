"""Frozen, Full-matched response supervision for the new no-core experiment."""
from __future__ import annotations

import argparse
import ast
import copy
import csv
import hashlib
import json
import math
import struct
import zipfile
from pathlib import Path
from types import SimpleNamespace

SEEDS = (20240515, 20240516, 20240517)
MODELS = ("transformer", "lstm")
PROTOCOL_ID = "strict_nocore_full_schedule_replay_20261111_v2"
EXPERIMENT_DIR = "strict_nocore_replay_20261111_v2"
METRIC_WEIGHTS = {"x_ratio": 0.3, "last5_x_ratio": 0.3,
                  "y_ratio": 0.2, "last5_y_ratio": 0.2}
SCHEDULE_COLUMNS = ("lr", "effective_w_stage0_last5_x_envelope",
                    "effective_w_last5_x", "effective_w_peak_x")
SOURCE_CHECKS = {
    "scripts/train_transformer_physical_params_torch_only_alpha.py":
        ("compute_response_loss", "adaptive_phase_window_training_loss", "select_best_score",
         "fit_load_spectral_normalization", "build_case_alignment_loss_cache",
         "_infer_load_spectral_window_size"),
    "scripts/alpha_beta_from_scratch_losses.py": None,
    "src/student/transformer/frequency_losses.py": None,
    "src/student/transformer/spatiotemporal_physics_encoder.py": None,
    "src/student/transformer/blade_geometry_features.py": None,
    "scripts/train_fullorder_residual_baseline.py":
        ("FullOrderResidualBaseline", "_causal_local_response_scale"),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def ast_fingerprint(path: Path, names: tuple[str, ...] | None) -> str:
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    if names is not None:
        nodes = {n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        tree = ast.Module(body=[nodes[name] for name in names], type_ignores=[])
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr):
                value = node.body[0].value
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    node.body = node.body[1:] or [ast.Pass()]
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()


def read_schedule(path: Path, epochs: int = 240) -> list[dict[str, float]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if [int(float(r["epoch"])) for r in rows] != list(range(1, epochs + 1)):
        raise ValueError(f"Incomplete or reordered Full history: {path}")
    schedule = [{k: float(row[k]) for k in SCHEDULE_COLUMNS} for row in rows]
    if any(not math.isfinite(v) or v < 0 for row in schedule for v in row.values()):
        raise ValueError("Nonfinite/negative frozen schedule")
    if any(row["lr"] <= 0 for row in schedule):
        raise ValueError("Nonpositive learning rate")
    return schedule


def common_config(config: dict) -> dict:
    cfg = copy.deepcopy(config)
    # No fictitious alpha/gate outputs are added to a displacement decoder.
    for k in cfg:
        if k.startswith(("w_theta_", "w_phase_gate_", "w_stage0_alpha_", "w_stage0_beta_")):
            cfg[k] = 0.0
    cfg.update(w_phase_gate_align=0.0, use_phase_gated_decomposition=False,
               best_start_epoch=1,
               use_x_constraint_for_best=False, x_best_constraint_max=math.inf,
               amplitude_curriculum_mode="full_history_replay")
    if cfg.get("use_loss_curriculum") or cfg.get("use_parameter_activation_schedule"):
        raise ValueError("Additional Full curricula require an explicit matched adapter")
    return cfg


def epoch_config(base: dict, row: dict[str, float]) -> SimpleNamespace:
    cfg = common_config(base)
    cfg["w_stage0_last5_x_envelope"] = row["effective_w_stage0_last5_x_envelope"]
    cfg["w_last5_x"] = row["effective_w_last5_x"]
    cfg["w_peak_x"] = row["effective_w_peak_x"]
    cfg["lr"] = row["lr"]
    return SimpleNamespace(**cfg)


def response_score(metrics: dict) -> float:
    return sum(w * float(metrics[k]) for k, w in METRIC_WEIGHTS.items())


def mean_metrics(rows: list[dict]) -> dict[str, float]:
    if not rows:
        raise ValueError("Cannot average an empty case set")
    keys = rows[0].keys()
    return {k: math.fsum(float(row[k]) for row in rows) / len(rows) for k in keys}


def validation_epoch(epoch: int) -> bool:
    return epoch == 1 or epoch % 5 == 0


def bind_runtime_paths(args, output: Path, paths: dict, seed: int, device: str) -> None:
    args.output_dir = str(output)
    args.seed, args.device = seed, device
    for split in ("train", "valid"):
        manifest = output / f"{split}_case_paths.txt"
        manifest.write_text("".join(str(p) + "\n" for p in paths[split]), encoding="utf-8")
        setattr(args, split + "_case_paths", str(manifest))


def resolve_case_paths(reference: dict, split: str, project: Path) -> list[Path]:
    paths = []
    for old in reference[split + "_case_paths"]:
        relative = str(old).replace("\\", "/").split("/phycod_repo/", 1)[-1]
        path = project / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        paths.append(path.resolve())
    if len(paths) != {"train": 140, "valid": 31}[split] or len(set(paths)) != len(paths):
        raise ValueError(f"Unexpected {split} case count/duplicates")
    return paths


def check_input_headers(path: Path) -> None:
    required = {"time": (1001,), **{k: (1001, 288) for k in
                ("u_teacher", "u_base", "v_base", "a_base", "F_raw")}}
    with zipfile.ZipFile(path) as z:
        for name, shape in required.items():
            with z.open(name + ".npy") as f:
                if f.read(6) != b"\x93NUMPY":
                    raise ValueError(f"Invalid NPY header: {path}:{name}")
                version = tuple(f.read(2))
                count = struct.unpack("<H" if version == (1, 0) else "<I",
                                      f.read(2 if version == (1, 0) else 4))[0]
                header = ast.literal_eval(f.read(count).decode("latin1"))
            if header["shape"] != shape or header["descr"] not in ("<f8", "=f8"):
                raise ValueError(f"Unexpected shape/dtype: {path}:{name}:{header}")


def original_full_dir(project: Path, seed: int) -> Path:
    if seed == SEEDS[0]:
        return project / "result/final_ablation_study_v2/full_no_progressive_000_240"
    return project / f"result/multiseed_robustness_v1/full/seed_{seed}"


def preflight(bundle: Path, project: Path) -> None:
    blade = project / "data/raw/nrel5mw/blade_master.csv"
    if not blade.is_file():
        raise FileNotFoundError(blade)
    manifest = json.loads((bundle / "bundle_manifest.json").read_text())
    for rel, digest in manifest["files"].items():
        if sha256(bundle / rel) != digest:
            raise ValueError(f"Bundle changed after freezing: {rel}")
    for rel, names in SOURCE_CHECKS.items():
        if ast_fingerprint(project / rel, names) != ast_fingerprint(bundle / "code" / rel, names):
            raise ValueError(f"Reference loss/encoder source differs: {rel}. Review before training.")
    common_case_lists = None
    for seed in SEEDS:
        ref = json.loads((bundle / f"references/seed_{seed}.json").read_text())
        schedule = read_schedule(bundle / f"references/full_history_{seed}.csv")
        actual = json.loads((original_full_dir(project, seed) / "training_summary.json").read_text())
        keys = [k for k in ref["config"] if k.startswith((
            "w_", "stage0_", "phase_window_", "best_teacher_", "freq_", "peak_", "lag_",
            "alignment_", "load_spectral_"))]
        keys += ["lr", "weight_decay", "grad_clip_norm", "dt", "d_model", "dropout", "epochs",
                 "n_spatial_heads", "n_temporal_heads", "n_temporal_layers", "temporal_window_size",
                 "use_adaptive_phase_window_loss", "use_cached_alignment_loss",
                 "allow_tf32_encoder", "matmul_precision"]
        for k in keys:
            if actual["config"].get(k) != ref["config"][k]:
                raise ValueError(f"Full configuration differs: seed={seed}, {k}")
        actual_schedule = read_schedule(original_full_dir(project, seed) / "training_history.csv")
        if actual_schedule != schedule:
            raise ValueError(f"Full schedule differs for seed {seed}")
        paths = {s: resolve_case_paths(ref, s, project) for s in ("train", "valid")}
        if set(paths["train"]) & set(paths["valid"]):
            raise ValueError("Training/validation overlap")
        if common_case_lists is None:
            common_case_lists = paths
            for p in paths["train"] + paths["valid"]:
                check_input_headers(p)
        elif paths != common_case_lists:
            raise ValueError("Seeds do not share the same ordered input lists")
        common_config(ref["config"])
        print(f"PASS seed={seed}: 140 train, 31 valid, 240 replay rows; no Full weights required")
    print("PREFLIGHT PASS: configuration/schedule/inputs only; Full weights were not loaded.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle-root", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    args = parser.parse_args()
    preflight(args.bundle_root.resolve(), args.project_root.resolve())
