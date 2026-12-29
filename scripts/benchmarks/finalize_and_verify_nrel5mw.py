"""Build the portable, single-source paper result set without training/reselection."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import re
import shutil
import statistics
import sys
from dataclasses import asdict, fields
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "result/paper_final_v1"
SNAPSHOT = ROOT / "result/_current_final_20260821"
STRICT = ROOT / "result/strict_nocore_completed_20261114_v1"
EXT = ROOT / "result/test31_extension_20261113_v2"
ENG = ROOT / "result/engineering_load_eval_20261114_v1"
SEEDS = (20240515, 20240516, 20240517)
PHYSICAL = {"phycod": "physics_core_full", "no_alpha_y": "structural_ablation/no_alpha_y",
            "no_alpha_xy": "structural_ablation/no_alpha_xy", "alpha_x_only": "structural_ablation/alpha_x_only"}
MODELS = (*PHYSICAL, "residual_transformer", "residual_lstm")
SCORES = ("S_X", "S_Y", "S_XY")
ENGINEERING_SPLIT = "engineering9_A"
ENGINEERING_FOLDER = "02_engineering9_A"
ENGINEERING_CASES = 9
ENGINEERING_MODELS = ("phycod", "residual_transformer", "residual_lstm")
ENGINEERING_STATISTICS_REFERENCE = ROOT / (
    "archive/engineering_models_20261125_main_comparators/before/"
    "result/paper_final_v1/02_engineering9_A/all_case_metrics.csv")


def models_for_split(split):
    if split in (ENGINEERING_SPLIT, "continuation20s"):
        return ENGINEERING_MODELS
    if split == "main31":
        return MODELS
    raise ValueError(f"Unknown assessment split: {split}")


def engineering_statistics_rows(records):
    # Keep the original multiplicity family and bootstrap draw order after archiving ablations.
    reference = read_json(OUT / "00_protocol/protocol.json")["engineering_statistics_reference"]
    path = (ROOT / reference["path"]).resolve()
    if not path.is_relative_to(ROOT / "archive/") or sha(path) != reference["sha256"]:
        raise ValueError("Engineering statistical history is outside its archive or has changed")
    history = read_csv(path)
    archived = [r for r in history if r["model"] not in ENGINEERING_MODELS]
    merged = [*records, *archived]
    cases = {r["case_name"] for r in records}
    expected = {(m, s, c) for m in MODELS for s in SEEDS for c in cases}
    actual = {(r["model"], int(r["seed"]), r["case_name"]) for r in merged}
    if len(merged) != len(expected) or actual != expected:
        raise ValueError("Incomplete frozen engineering statistical family")
    return merged


def category_a_cases(rows):
    selected = [r for r in rows if r.get("turbulence") == "A"]
    expected = {(speed, 3) for speed in (8., 11.4, 16.)}
    counts = {speed: sum(float(r["mean_wind_mps"]) == speed for r in selected)
              for speed in (8., 11.4, 16.)}
    if (len(selected) != ENGINEERING_CASES
            or len({r["case_name"] for r in selected}) != ENGINEERING_CASES
            or set(counts.items()) != expected
            or len({r["wind_seed"] for r in selected}) != ENGINEERING_CASES):
        raise ValueError("Expected nine category-A cases, three per wind speed, with distinct wind seeds")
    return selected


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"Empty result: {path}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(rows)


def copy_verified(source, target):
    source, target = Path(source), Path(target)
    digest = sha(source)
    if target.exists():
        if sha(target) != digest:
            raise ValueError(f"Refusing conflicting copy: {target}")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    return digest


def local(path):
    value = str(path).replace("\\", "/")
    if "phycod_repo/" in value:
        relative = value.split("phycod_repo/", 1)[1]
        candidate = ROOT / relative
        if not candidate.exists() and relative.startswith("result/"):
            candidate = ROOT / "result/legacy_snapshot" / relative[7:]
        return candidate
    return Path(value)


def residual_run(model, seed):
    return STRICT / f"00_import/result/strict_nocore_replay_20261111_v2/{model}/seed_{seed}"


def prepare():
    assets, registry = [], []

    def keep(src, dst):
        dst = OUT / dst
        digest = copy_verified(src, dst)
        assets.append({"path": dst.relative_to(OUT).as_posix(), "sha256": digest,
                       "source": str(Path(src).relative_to(ROOT)), "bytes": dst.stat().st_size})
        return dst.relative_to(OUT).as_posix()

    # An untouched pre-update paper snapshot also preserves hand-edited material.
    backup = ROOT / "archive/paper_results_history/pre_final_v1/paper/phycod_latex"
    if not backup.exists():
        shutil.copytree(ROOT / "paper/phycod_latex", backup)
    manifest = read_json(residual_run("residual_transformer", SEEDS[0]) / "run_manifest.json")
    main = read_csv(EXT / "00_protocol/test31_manifest.csv")
    engineering = category_a_cases(read_csv(ENG / "00_protocol/case_manifest.csv"))
    continuation = read_csv(SNAPSHOT / "14_20s_matched_core_vs_nocore_extrapolation/00_manifest/selected5_20s_cases.csv")
    datasets = {}
    for split, rows in (("train", manifest["inputs"]["train"]), ("valid", manifest["inputs"]["valid"]),
                        ("main31", main), (ENGINEERING_SPLIT, engineering), ("continuation20s", continuation)):
        records = []
        for r in rows:
            src = local(r.get("case_path", r.get("npz_path", r.get("path"))))
            name = r.get("case_name", src.name.removesuffix("_phi_base_training_case.npz"))
            path = keep(src, f"00_protocol/data/{split}/{name}.npz")
            family = r.get("load_family", "frequency_sweep" if name.startswith("freq_") else "random_nonstationary")
            if split == ENGINEERING_SPLIT:
                family = "aerodynamic_replay"
            records.append({"case_name": name, "path": path, "load_family": family,
                            **{k: r[k] for k in ("mean_wind_mps", "turbulence", "wind_seed") if k in r}})
        datasets[split] = records
        write_csv(OUT / f"00_protocol/{split}_manifest.csv", records)
    validate_splits(datasets)
    keep(ROOT / "data/raw/nrel5mw/blade_master.csv", "00_protocol/blade_master.csv")
    bundle = STRICT / "00_import/recipes/strict_nocore_20261111_v2"
    for src in sorted(bundle.rglob("*")):
        if src.is_file() and "__pycache__" not in src.parts:
            keep(src, "00_protocol/frozen_training/" + src.relative_to(bundle).as_posix())
    for model in MODELS:
        for seed in SEEDS:
            run = (SNAPSHOT / f"01_models/{PHYSICAL[model]}/seed_{seed}/training") if model in PHYSICAL else residual_run(model, seed)
            filename = "best_transformer_physical_params.pt" if model in PHYSICAL else "best_fullorder_residual_baseline.pt"
            checkpoint = keep(run / filename, f"00_protocol/models/{model}/seed_{seed}/best.pt")
            for filename in ("training_history.csv", "training_summary.json", "run_manifest.json", "completion_audit.json", "e0_recipe_config.json"):
                if (run / filename).exists():
                    keep(run / filename, f"00_protocol/models/{model}/seed_{seed}/{filename}")
            registry.append({"model": model, "seed": seed, "checkpoint": checkpoint, "sha256": sha(OUT / checkpoint),
                             "source_run": run.relative_to(ROOT).as_posix(), "selection_changed": False})
    write_json(OUT / "90_audit/engineering_source_reference.json", {
        "source_root": str(ENG.relative_to(ROOT)), "active_category": "A",
        "n_active_cases": ENGINEERING_CASES,
        "selection_timing": "Category-A scope adopted after inspecting the earlier aerodynamic comparison",
        "analysis_role": "exploratory subset; not a new pre-specified independent test"})
    for row in engineering:
        keep(local(row["load_file"]), "00_protocol/generation_inputs/engineering_loads/" + Path(row["load_file"]).name)
    for src in (ROOT / "data/raw/reference_cases/beamdyn/nrel5mw").rglob("*"):
        if src.is_file() and src.suffix.lower() in (".inp", ".dat", ".csv", ".yaml"):
            keep(src, "00_protocol/generation_inputs/beamdyn/" + src.relative_to(ROOT / "data/raw/reference_cases/beamdyn/nrel5mw").as_posix())
    for src in (ENG / "03_wind").rglob("*.inp"):
        if not re.search(r"eng_U\d+p\d+_TIC_w\d+", src.as_posix()):
            keep(src, "00_protocol/generation_inputs/wind/" + src.relative_to(ENG / "03_wind").as_posix())
    for src in (ENG / "04_aerodynamic").rglob("*"):
        if (src.is_file() and src.suffix.lower() in (".fst", ".dat", ".inp")
                and not re.search(r"eng_U\d+p\d+_TIC_w\d+", src.as_posix())):
            keep(src, "00_protocol/generation_inputs/aerodynamic/" + src.relative_to(ENG / "04_aerodynamic").as_posix())
    for role, name in (("limitation", "freq_medium_freq_low_test_01_fullspan_xy_holdout_f0p150"),
                       ("strength", "rand_nominal_xl1_0033_burst_fullspan_quadratic")):
        for seed in SEEDS:
            keep(SNAPSHOT / f"10_core_regime_analysis/03_mechanism/theta/{name}/seed_{seed}.npz",
                 f"00_protocol/retained_diagnostics/theta/{name}/seed_{seed}.npz")
    for src in (SNAPSHOT / "13_single_case_physical_interpretability/01_data").glob("*"):
        if src.is_file():
            keep(src, "00_protocol/retained_diagnostics/single_case/" + src.name)
    stat = ROOT / "result/legacy_snapshot/00_provenance/aggregate_multiseed_results.py"
    keep(stat, "scripts/benchmarks/statistics_kernel.py")
    write_json(OUT / "00_protocol/model_registry.json", registry)
    write_json(OUT / "00_protocol/asset_manifest.json", assets)
    write_json(OUT / "00_protocol/protocol.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(), "n_train": 140, "n_valid": 31,
        "n_main_test": 31, "n_engineering": ENGINEERING_CASES, "seeds": SEEDS, "models": MODELS,
        "engineering_split": ENGINEERING_SPLIT, "engineering_category": "A",
        "engineering_models": ENGINEERING_MODELS, "engineering_prediction_count": 81,
        "engineering_statistics_reference": {
            "path": ENGINEERING_STATISTICS_REFERENCE.relative_to(ROOT).as_posix(),
            "sha256": sha(ENGINEERING_STATISTICS_REFERENCE),
            "role": "Frozen original five-comparison multiplicity family and bootstrap stream"},
        "engineering_analysis_role": "exploratory category-A subset selected after earlier result inspection",
        "main_test_regimes": {"frequency_sweep": 15, "random_nonstationary": 16},
        "scores": "S_X/S_Y=0.4 full+0.4 last5+0.2 tip; S_XY=0.6 X+0.4 Y; raw MSE denominators",
        "bootstrap_resamples": 10000, "bootstrap_seed": 20260728, "regime_bootstrap_seed": 20260730,
        "holm": "five comparators within each primary metric; six tests jointly for RT regime decomposition",
        "no_training": True, "checkpoint_reselection": False,
        "history_policy": "Original archives remain immutable; final benchmark identity does not imply historical pre-specification",
        "reproduction_scope": "Inference, numerical analysis, figures and paper; historical Full training was not rerun"})
    # Reuse only independently audited residual/engineering predictions.
    for split, rows, models in (("01_main31", datasets["main31"], MODELS[4:]),
                                (ENGINEERING_FOLDER, datasets[ENGINEERING_SPLIT], ENGINEERING_MODELS)):
        for model in models:
            for seed in SEEDS:
                for r in rows:
                    name = r["case_name"]
                    if split == "01_main31":
                        options = [STRICT / f"{folder}/{model}/seed_{seed}/predictions/{name}_prediction.npz"
                                   for folder in ("02_original29", "03_extension31")]
                        src = next(p for p in options if p.exists())
                    else:
                        src = ENG / f"07_model_evaluation/{model}/seed_{seed}/{name}_prediction.npz"
                    copy_verified(src, OUT / f"{split}/{model}/seed_{seed}/{name}_prediction.npz")
    print("PREPARE_PASS: manifests, 18 retained checkpoints, frozen source, protected backup", flush=True)


def validate_splits(datasets):
    for key, n in (("train", 140), ("valid", 31), ("main31", 31), (ENGINEERING_SPLIT, ENGINEERING_CASES), ("continuation20s", 5)):
        names = [r["case_name"] for r in datasets[key]]
        if len(names) != n or len(set(names)) != n:
            raise ValueError(f"Wrong case identities/count: {key}")
    category_a_cases(datasets[ENGINEERING_SPLIT])
    groups = [{r["case_name"] for r in datasets[s]} for s in ("train", "valid", "main31", ENGINEERING_SPLIT)]
    if any(a & b for i, a in enumerate(groups) for b in groups[i+1:]):
        raise ValueError("Overlapping main dataset identities")
    if sum(r["load_family"] == "frequency_sweep" for r in datasets["main31"]) != 15:
        raise ValueError("Unexpected main-test loading regimes")


def runtime():
    package = Path(os.environ.get("PHYCOD_TORCH_ROOT", ROOT / "archive/runtime_envs/torch270"))
    if not package.exists():
        package = ROOT / "result/strict_nocore_completed_20261114_v1/00_runtime/torch270"
    if package.exists():
        sys.path.insert(0, str(package))
    import torch
    if str(torch.__version__) != "2.7.0+cu118":
        raise RuntimeError("Install PyTorch 2.7.0+cu118 or supply the verified isolated runtime")
    torch.set_num_threads(4)
    bundle = OUT / "00_protocol/frozen_training"
    for name, digest in read_json(bundle / "bundle_manifest.json")["files"].items():
        if sha(bundle / name) != digest:
            raise ValueError("Frozen numerical source changed: " + name)
    code = OUT / "00_protocol/frozen_training/code"
    sys.path.insert(0, str(code))
    from scripts.benchmarks import train_strict_nocore as train
    if not Path(train.__file__).resolve().is_relative_to(code.resolve()):
        raise RuntimeError("Frozen source import was shadowed")
    ref = read_json(OUT / "00_protocol/models/residual_transformer/seed_20240515/run_manifest.json")["reference_config"]
    train.full.configure_torch_fast_runtime("cuda", allow_tf32_encoder=ref["allow_tf32_encoder"], matmul_precision=ref["matmul_precision"])
    return train, torch.device("cuda")


def load_model(train, device, model_name, seed):
    torch = train.torch
    record = next(r for r in read_json(OUT / "00_protocol/model_registry.json") if r["model"] == model_name and r["seed"] == seed)
    path = OUT / record["checkpoint"]
    if sha(path) != record["sha256"]:
        raise ValueError("Registered checkpoint changed")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    blade = str(OUT / "00_protocol/blade_master.csv")
    if model_name in PHYSICAL:
        values = {**asdict(train.full.TransformerPhysicalTrainConfig()), **ckpt["cfg"],
                  "device": "cuda", "blade_csv": blade, "use_load_spectral_disk_cache": False}
        cfg = train.full.TransformerPhysicalTrainConfig(**{f.name: values[f.name] for f in fields(train.full.TransformerPhysicalTrainConfig)})
        geo = train.full.build_blade_geometry_features(train.full.BladeGeometryFeatureConfig(
            blade_csv=blade, twist_column=cfg.base_phi_twist_column, phi_sign=cfg.base_phi_sign, exclude_root_station=True))
        geometry = torch.as_tensor(geo.features, dtype=torch.float32, device=device)
        model, _ = train.full.build_training_model(cfg=cfg,
            registry=train.full.build_physical_parameter_registry(enabled_params=cfg.enabled_params),
            geometry_dim=geo.feature_dim, dtype_core=torch.float64, device=device)
    else:
        cfg = argparse.Namespace(**ckpt["args"])
        cfg.blade_csv, cfg.device = blade, str(device)
        geo = train.residual.build_blade_geometry_features(train.residual.BladeGeometryFeatureConfig(
            blade_csv=blade, twist_column=cfg.twist_column, phi_sign=cfg.phi_sign, exclude_root_station=True))
        geometry = torch.as_tensor(geo.features, dtype=torch.float32, device=device)
        model = train.residual.FullOrderResidualBaseline(temporal_model=model_name.removeprefix("residual_"),
            geometry_dim=geometry.shape[-1], residual_scale=ckpt["residual_scale"], args=cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    return model, geometry, cfg, ckpt.get("epoch")


def infer(split, case_filter=None, only_model=None):
    allowed = models_for_split(split)
    if only_model and only_model not in allowed:
        raise ValueError(f"Model {only_model} is not in the active {split} comparison")
    train, device = runtime()
    torch = train.torch
    _, _, args, _ = load_model(train, device, "residual_transformer", SEEDS[0])
    cases = read_csv(OUT / f"00_protocol/{split}_manifest.csv")
    if split == ENGINEERING_SPLIT and category_a_cases(cases) != cases:
        raise ValueError("Inference requires the registered category-A-only manifest")
    folder = {"main31": "01_main31", ENGINEERING_SPLIT: ENGINEERING_FOLDER, "continuation20s": "04_continuation20s"}[split]
    handles = {(m, s): load_model(train, device, m, s) for m in allowed for s in SEEDS
               if not only_model or m == only_model}
    with torch.inference_mode():
        for i, r in enumerate(cases, 1):
            name = r["case_name"]
            if case_filter and name != case_filter:
                continue
            pending = [(key, value) for key, value in handles.items()
                       if not (OUT / f"{folder}/{key[0]}/seed_{key[1]}/{name}_prediction.npz").exists()]
            if not pending:
                continue
            src = OUT / r["path"]
            # Raw features use the identical frozen kernel and per-checkpoint training normalization.
            key = sha(src)[:16]
            cached = OUT / f"90_audit/feature_cache/{name}_{key}.pt"
            if cached.exists():
                loading = argparse.Namespace(**{**vars(args), "use_load_spectral_features": False})
                case = train.residual.load_case(src, device=device, dtype=torch.float64, max_steps=None, args=loading)
                payload = torch.load(cached, map_location=device, weights_only=True)
                if payload["torch"] != str(torch.__version__) or payload["input_sha256"] != sha(src):
                    raise ValueError("Feature cache provenance mismatch")
                case.F_spectral = payload["features"]
            else:
                case = train.residual.load_case(src, device=device, dtype=torch.float64, max_steps=None, args=args)
                cached.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"torch": str(torch.__version__), "input_sha256": sha(src), "features": case.F_spectral.cpu()}, cached)
            print(f"INPUT {split} {i}/{len(cases)} {name}", flush=True)
            for (m, s), (model, geo, cfg, epoch) in pending:
                if m in PHYSICAL:
                    output = model(u_static=case.u_static.unsqueeze(0), v_static=case.v_static.unsqueeze(0),
                        a_static=case.a_static.unsqueeze(0), F=case.F_raw.unsqueeze(0), geometry_features=geo,
                        load_spectral_features=case.F_spectral.unsqueeze(0), u0=case.u_static[:1].float(),
                        v0=case.v_static[:1].float(), a0=case.a_static[:1].float())
                    pred = output.u_pred.squeeze(0)
                else:
                    output = None
                    pred = train.forward_batch(model, [case], geo)[0]
                arrays = {"time": case.time.cpu().numpy(), "u_pred": pred.cpu().numpy().astype(np.float64),
                          "u_teacher": case.u_teacher.cpu().numpy(), "u_base_static": case.u_static.cpu().numpy()}
                if output is not None:
                    arrays["theta"] = output.theta.squeeze(0).cpu().numpy()
                    for k, v in (output.theta_aux or {}).items():
                        if torch.is_tensor(v):
                            arrays["aux_" + k] = v.cpu().numpy()
                target = OUT / f"{folder}/{m}/seed_{s}/{name}_prediction.npz"
                target.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(target, **arrays)
                write_json(target.with_suffix(".json"), {"checkpoint_epoch": epoch, "runtime": str(torch.__version__),
                    "input_sha256": sha(src), "checkpoint_sha256": sha(OUT / next(x["checkpoint"] for x in read_json(OUT / "00_protocol/model_registry.json") if x["model"] == m and x["seed"] == s)),
                    "prediction_sha256": sha(target), "no_training": True})
                print(f"PREDICT {split} {i}/{len(cases)} {m} {s}", flush=True)
            del case


def metrics(pred, teacher, base):
    if pred.shape != teacher.shape or pred.shape != base.shape or pred.ndim != 2 or pred.shape[1] != 288:
        raise ValueError("Response dimensions differ")
    if not all(np.isfinite(a).all() for a in (pred, teacher, base)):
        raise ValueError("Nonfinite response")
    result = {}
    for scope, nodes in (("full", np.arange(48)), ("last5", np.arange(43, 48)), ("tip", np.array([47]))):
        for axis, off in (("x", 0), ("y", 1)):
            idx = nodes * 6 + off
            mse = float(np.mean((pred[:, idx] - teacher[:, idx])**2))
            bmse = float(np.mean((base[:, idx] - teacher[:, idx])**2))
            if bmse <= 0:
                raise ValueError("Undefined raw baseline denominator")
            key = scope + "_" + axis
            result.update({key + "_mse_ratio": mse / bmse, key + "_rmse_m": mse**0.5, "base_" + key + "_mse": bmse})
    for axis in ("x", "y"):
        result["S_" + axis.upper()] = sum(w * result[scope + "_" + axis + "_mse_ratio"]
                                           for scope, w in (("full", .4), ("last5", .4), ("tip", .2)))
    result["S_XY"] = .6 * result["S_X"] + .4 * result["S_Y"]
    return result


def bootstrap(delta, rng, n=10000):
    # Preserve the established paired Cartesian seed/case resampling kernel.
    draws = np.empty(n)
    for b in range(n):
        ss = rng.integers(0, delta.shape[0], delta.shape[0])
        cc = rng.integers(0, delta.shape[1], delta.shape[1])
        draws[b] = delta[np.ix_(ss, cc)].mean()
    return np.percentile(draws, [2.5, 97.5])


def holm(values):
    order = np.argsort(values)
    result = np.empty(len(values))
    result[order] = np.minimum(1, np.maximum.accumulate(np.array(values)[order] * np.arange(len(values), 0, -1)))
    return result


def paired(rows, models, cases, rng):
    from scipy.stats import wilcoxon
    lookup = {(r["model"], int(r["seed"]), r["case_name"]): r for r in rows}
    records = []
    for metric in SCORES:
        family = []
        for model in sorted(set(models) - {"phycod"}):
            full = np.array([[float(lookup["phycod", s, c][metric]) for c in cases] for s in SEEDS])
            alt = np.array([[float(lookup[model, s, c][metric]) for c in cases] for s in SEEDS])
            delta = alt - full
            d = delta.mean(axis=0)
            low, high = bootstrap(delta, rng)
            p = 1. if np.all(d == 0) else float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)
            family.append({"metric": metric, "comparator": model, "n_cases": len(cases), "n_seeds": 3,
                           "full_mean": full.mean(), "comparator_mean": alt.mean(), "mean_difference": delta.mean(),
                           "ci_low": low, "ci_high": high, "p": p, "wins": int((d > 0).sum()),
                           "losses": int((d < 0).sum()), "ties": int((d == 0).sum()), "median": np.median(d)})
        for r, p in zip(family, holm([r["p"] for r in family])):
            r["p_holm"] = p
        records.extend(family)
    return records


def analyze(only_split=None):
    for split, folder, models in (("main31", "01_main31", MODELS), (ENGINEERING_SPLIT, ENGINEERING_FOLDER, ENGINEERING_MODELS),
                                  ("continuation20s", "04_continuation20s", ("phycod", *MODELS[4:]))):
        if only_split and split != only_split:
            continue
        manifest = read_csv(OUT / f"00_protocol/{split}_manifest.csv")
        if split == ENGINEERING_SPLIT:
            if category_a_cases(manifest) != manifest:
                raise ValueError("Analysis requires the registered category-A-only manifest")
        records = []
        for r in manifest:
            source = np.load(OUT / r["path"])
            for m in models:
                for s in SEEDS:
                    path = OUT / f"{folder}/{m}/seed_{s}/{r['case_name']}_prediction.npz"
                    with np.load(path) as data:
                        base = data["u_base_static"] if "u_base_static" in data else data["u_base"]
                        teacher = data["u_teacher"]
                        if len(data["time"]) != (2001 if split == "continuation20s" else 1001):
                            raise ValueError("Incomplete response history")
                        if not np.array_equal(teacher, source["u_teacher"]):
                            raise ValueError("Prediction paired with different reference")
                        if not np.array_equal(base, source["u_base"]):
                            raise ValueError("Prediction paired with different EB baseline")
                        mask = data["time"] > 10 if split == "continuation20s" else np.ones(len(teacher), dtype=bool)
                        records.append({"model": m, "seed": s, "case_name": r["case_name"], "load_family": r["load_family"],
                                        "prediction_path": path.relative_to(OUT).as_posix(), "prediction_sha256": sha(path),
                                        **metrics(data["u_pred"][mask], teacher[mask], base[mask])})
            source.close()
        write_csv(OUT / f"{folder}/all_case_metrics.csv", records)
        summary, runs = [], []
        for m in models:
            for s in SEEDS:
                chosen = [r for r in records if r["model"] == m and r["seed"] == s]
                runs.append({"model": m, "seed": s, **{k: statistics.mean(r[k] for r in chosen) for k in SCORES}})
            for k in SCORES:
                v = [r[k] for r in runs if r["model"] == m]
                summary.append({"model": m, "metric": k, "n_cases": len(manifest), "mean": statistics.mean(v), "sample_sd": statistics.stdev(v)})
        write_csv(OUT / f"05_statistics/{split}_seed_scores.csv", runs)
        write_csv(OUT / f"05_statistics/{split}_mean_sd.csv", summary)
        if split != "continuation20s":
            statistical_rows = engineering_statistics_rows(records) if split == ENGINEERING_SPLIT else records
            tests_all = paired(statistical_rows, MODELS, sorted(r["case_name"] for r in manifest), np.random.default_rng(20260728))
            write_csv(OUT / f"05_statistics/{split}_paired_tests.csv",
                      [r for r in tests_all if r["comparator"] in models])
        groups = []
        tests = []
        rng = np.random.default_rng(20260730)
        families = ("aerodynamic_replay",) if split == ENGINEERING_SPLIT else ("frequency_sweep", "random_nonstationary")
        for family in families:
            names = sorted(r["case_name"] for r in manifest if r["load_family"] == family)
            if not names:
                continue
            for m in models:
                for k in SCORES:
                    v = [statistics.mean(r[k] for r in records if r["model"] == m and r["seed"] == s and r["case_name"] in names) for s in SEEDS]
                    groups.append({"load_family": family, "model": m, "metric": k, "mean": statistics.mean(v), "sample_sd": statistics.stdev(v), "n_cases": len(names)})
            if split == "main31":
                tests.extend({"load_family": family, **r} for r in paired(records, ("phycod", "residual_transformer"), names, rng))
        if groups:
            write_csv(OUT / f"05_statistics/{split}_regime_means.csv", groups)
        if tests:
            for r, p in zip(tests, holm([r["p"] for r in tests])):
                r["p_holm"] = p
            write_csv(OUT / "05_statistics/main31_regime_tests.csv", tests)
        print("ANALYZE_PASS", split, len(records), flush=True)
    if not only_split:
        convergence()
        verify()


def convergence():
    records, summaries = [], []
    for m in ("phycod", *MODELS[4:]):
        for s in SEEDS:
            history = read_csv(OUT / f"00_protocol/models/{m}/seed_{s}/training_history.csv")
            if len(history) != 240:
                raise ValueError("Incomplete training history")
            loss0 = float(history[0]["train_total_loss" if m == "phycod" else "online_total_loss"])
            best, values, new_minima = np.inf, [], 0
            for r in history:
                epoch = int(float(r["epoch"]))
                ran = epoch == 1 or epoch % 5 == 0
                train_score = (.3 * float(r["train_x_ratio"]) + .3 * float(r["train_last5_x_ratio"]) + .2 * float(r["train_y_ratio"]) + .2 * float(r["train_last5_y_ratio"])) if m == "phycod" else float(r["online_response_score"])
                valid = (.3 * float(r["valid_x_ratio"]) + .3 * float(r["valid_last5_x_ratio"]) + .2 * float(r["valid_y_ratio"]) + .2 * float(r["valid_last5_y_ratio"])) if ran and m == "phycod" else (float(r["valid_response_score"]) if ran else None)
                if ran:
                    if valid < best and values:
                        new_minima += 1
                    best = min(best, valid)
                    values.append(valid)
                records.append({"model": m, "seed": s, "epoch": epoch, "training_response_score": train_score,
                                "normalized_training_objective": float(r["train_total_loss" if m == "phycod" else "online_total_loss"]) / loss0,
                                "validation_response_score": valid if ran else "", "best_validation_score": best if ran else ""})
            summaries.append({"model": m, "seed": s, "minimum": min(values), "final": values[-1],
                              "final_minus_minimum": values[-1] - min(values), "new_minima_after_first": new_minima})
    write_csv(OUT / "03_convergence/history.csv", records)
    write_csv(OUT / "03_convergence/summary.csv", summaries)


def verify():
    for r in read_json(OUT / "00_protocol/asset_manifest.json"):
        if sha(OUT / r["path"]) != r["sha256"]:
            raise ValueError(f"Protected asset changed: {r['path']}")
    counts = {}
    recomputed = 0
    maximum_error = 0.
    for folder, expected in (("01_main31", 558), (ENGINEERING_FOLDER, ENGINEERING_CASES * len(ENGINEERING_MODELS) * len(SEEDS)), ("04_continuation20s", 45)):
        records = read_csv(OUT / folder / "all_case_metrics.csv")
        if len(records) != expected or len({(r["model"], r["seed"], r["case_name"]) for r in records}) != expected:
            raise ValueError(f"Incomplete/duplicate prediction grid: {folder}")
        split = {"01_main31": "main31", ENGINEERING_FOLDER: ENGINEERING_SPLIT, "04_continuation20s": "continuation20s"}[folder]
        models = models_for_split(split)
        cases = read_csv(OUT / f"00_protocol/{split}_manifest.csv")
        expected_keys = {(m, str(s), r["case_name"]) for m in models for s in SEEDS for r in cases}
        if {(r["model"], r["seed"], r["case_name"]) for r in records} != expected_keys:
            raise ValueError("Prediction identities differ from registered Cartesian grid")
        for r in records:
            if sha(OUT / r["prediction_path"]) != r["prediction_sha256"]:
                raise ValueError("Prediction changed after statistical calculation")
            with np.load(OUT / r["prediction_path"]) as data:
                mask = data["time"] > 10 if split == "continuation20s" else np.ones(len(data["time"]), bool)
                pred = data["u_pred"][mask].reshape(-1, 48, 6)
                ref = data["u_teacher"][mask].reshape(-1, 48, 6)
                base = data["u_base_static"] if "u_base_static" in data else data["u_base"]
                base = base[mask].reshape(-1, 48, 6)
                directional = []
                for j in (0, 1):
                    parts = []
                    for subset in (slice(None), slice(-5, None), slice(-1, None)):
                        parts.append(np.square(pred[:, subset, j]-ref[:, subset, j]).mean()/np.square(base[:, subset, j]-ref[:, subset, j]).mean())
                    directional.append(float(np.dot([.4, .4, .2], parts)))
                actual = [*directional, .6*directional[0]+.4*directional[1]]
                stored = [float(r[k]) for k in SCORES]
                np.testing.assert_allclose(actual, stored, rtol=1e-12, atol=1e-14)
                maximum_error = max(maximum_error, max(abs(a-b) for a, b in zip(actual, stored)))
                recomputed += 1
        counts[folder] = expected
    write_json(OUT / "90_audit/completion.json", {"status": "PASS", "prediction_counts": counts,
               "protected_asset_count": len(read_json(OUT / "00_protocol/asset_manifest.json")),
               "independently_recomputed_predictions": recomputed, "max_absolute_score_error": maximum_error,
               "training_started": False, "checkpoint_reselection": False})
    print("FINAL_RESULT_AUDIT_PASS", counts, flush=True)


def verify_statistics():
    from scipy.stats import wilcoxon
    spec = importlib.util.spec_from_file_location("retained_statistics_audit", OUT / "scripts/benchmarks/statistics_kernel.py")
    kernel = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kernel)
    count = 0
    for split, folder in (("main31", "01_main31"), (ENGINEERING_SPLIT, ENGINEERING_FOLDER)):
        records = read_csv(OUT / f"{folder}/all_case_metrics.csv")
        if split == ENGINEERING_SPLIT:
            records = engineering_statistics_rows(records)
        lookup = {(r["model"], int(r["seed"]), r["case_name"]): r for r in records}
        cases = sorted({r["case_name"] for r in records})
        stored = {(r["metric"], r["comparator"]): r for r in read_csv(OUT / f"05_statistics/{split}_paired_tests.csv")}
        rng = np.random.default_rng(20260728)
        for k in SCORES:
            family = []
            for m in sorted(set(MODELS)-{"phycod"}):
                d = np.array([[float(lookup[m,s,c][k])-float(lookup['phycod',s,c][k]) for c in cases] for s in SEEDS])
                lo, hi = kernel.hierarchical_bootstrap_ci(d, n_bootstrap=10000, rng=rng)
                p = float(wilcoxon(d.mean(0), zero_method='wilcox', alternative='two-sided').pvalue)
                if (k, m) in stored:
                    r = stored[k, m]
                    np.testing.assert_allclose([lo, hi, d.mean()], [float(r['ci_low']), float(r['ci_high']), float(r['mean_difference'])], rtol=1e-12, atol=1e-14)
                    np.testing.assert_allclose(p, float(r['p']), rtol=1e-12, atol=1e-14)
                    assert int((d.mean(0)>0).sum()) == int(r['wins'])
                    count += 1
                family.append(p)
            for m, adjusted in zip(sorted(set(MODELS)-{'phycod'}), kernel.holm_adjust(np.array(family))):
                if (k, m) in stored:
                    np.testing.assert_allclose(adjusted, float(stored[k, m]['p_holm']), rtol=1e-12, atol=1e-14)
    final_record = {"status": "PASS", "primary_comparisons_recomputed": count,
                    "bootstrap_kernel_sha256": sha(OUT / "scripts/benchmarks/statistics_kernel.py"),
                    "resamples": 10000, "main_test_cases": 31, "engineering_cases": ENGINEERING_CASES,
                    "engineering_models": ENGINEERING_MODELS,
                    "engineering_holm_family": "Five original alternatives, including archived comparisons",
                    "engineering_bootstrap_stream": "Original six-model ordering retained"}
    write_json(OUT / "90_audit/independent_statistics.json", final_record)
    print("INDEPENDENT_STATISTICS_PASS", count, flush=True)


def smoke():
    train, device = runtime()
    torch = train.torch
    r = read_csv(OUT / "00_protocol/main31_manifest.csv")[0]
    _, _, args, _ = load_model(train, device, "residual_transformer", SEEDS[0])
    case = train.residual.load_case(OUT / r["path"], device=device, dtype=torch.float64, max_steps=None, args=args)
    results = []
    with torch.inference_mode():
        for name in ("phycod", "residual_transformer", "residual_lstm"):
            model, geo, _, _ = load_model(train, device, name, SEEDS[0])
            if name == "phycod":
                output = model(u_static=case.u_static.unsqueeze(0), v_static=case.v_static.unsqueeze(0),
                    a_static=case.a_static.unsqueeze(0), F=case.F_raw.unsqueeze(0), geometry_features=geo,
                    load_spectral_features=case.F_spectral.unsqueeze(0), u0=case.u_static[:1].float(),
                    v0=case.v_static[:1].float(), a0=case.a_static[:1].float()).u_pred.squeeze(0)
            else:
                output = train.forward_batch(model, [case], geo)[0]
            actual = output.cpu().numpy()
            with np.load(OUT / f"01_main31/{name}/seed_{SEEDS[0]}/{r['case_name']}_prediction.npz") as saved:
                np.testing.assert_allclose(actual, saved["u_pred"], rtol=1e-5, atol=1e-7)
                error = float(np.max(np.abs(actual-saved["u_pred"])))
            results.append({"model": name, "seed": SEEDS[0], "max_absolute_response_error": error})
            print("PORTABLE_INFERENCE_PASS", name, error, flush=True)
    write_json(OUT / "90_audit/portable_inference_smoke.json", {"status": "PASS", "root": str(ROOT), "results": results,
        "data_and_numerical_source_from_package_only": True, "torch": str(torch.__version__), "training_started": False})


def main():
    global OUT
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "main31", ENGINEERING_SPLIT, "continuation20s", "analyze", "verify", "verify-statistics", "smoke"))
    p.add_argument("--output", type=Path, default=OUT)
    p.add_argument("--case")
    p.add_argument("--model", choices=MODELS)
    p.add_argument("--analysis-split", choices=("main31", ENGINEERING_SPLIT, "continuation20s"))
    a = p.parse_args()
    OUT = a.output.resolve()
    if not OUT.is_relative_to(ROOT.resolve()):
        raise ValueError("Output must stay inside this project/release")
    if a.stage == "prepare":
        prepare()
    elif a.stage in ("main31", ENGINEERING_SPLIT, "continuation20s"):
        infer(a.stage, a.case, a.model)
    elif a.stage == "analyze":
        analyze(a.analysis_split)
    elif a.stage == "verify-statistics":
        verify_statistics()
    elif a.stage == "smoke":
        smoke()
    else:
        verify()


if __name__ == "__main__":
    main()
