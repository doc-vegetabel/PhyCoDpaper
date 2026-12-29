"""Portable path adapter for the immutable training source; dry-run by default."""
from __future__ import annotations
import sys
from pathlib import Path
for _p in (Path(__file__).resolve().parents[2], Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import argparse
from dataclasses import asdict, fields
from pathlib import Path

import finalize_and_verify_nrel5mw as final


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=final.MODELS, required=True)
    p.add_argument("--seed", choices=final.SEEDS, type=int, required=True)
    p.add_argument("--execute", action="store_true", help="Explicitly start NEW training; never replaces retained runs")
    a = p.parse_args()
    out = final.OUT
    for item in final.read_json(out / "00_protocol/asset_manifest.json"):
        if final.sha(out / item["path"]) != item["sha256"]:
            raise ValueError("Training asset hash mismatch")
    train, device = final.runtime()
    manifests = {s: final.read_csv(out / f"00_protocol/{s}_manifest.csv") for s in ("train", "valid")}
    paths = {s: [out / r["path"] for r in rows] for s, rows in manifests.items()}
    original = final.read_json(out / f"00_protocol/models/residual_transformer/seed_{a.seed}/run_manifest.json")
    for split in ("train", "valid"):
        expected = [(Path(r["path"].replace("\\", "/")).name.removesuffix("_phi_base_training_case.npz"), r["sha256"])
                    for r in original["inputs"][split]]
        actual = [(r["case_name"], final.sha(out / r["path"])) for r in manifests[split]]
        if actual != expected:
            raise ValueError("Portable training manifest differs from the archived development split")
    bundle = out / "00_protocol/frozen_training"
    if a.model.startswith("residual_"):
        # Only filesystem bindings are adapted; frozen numerical functions are unchanged.
        train.preflight = lambda b, r: None  # Asset and original split checks above replace absolute-path preflight.
        train.resolve_case_paths = lambda reference, split, project: paths[split]
        original_args = train.make_model_args
        def make_args(config, model, project):
            args = original_args(config, model, project)
            args.blade_csv = str(out / "00_protocol/blade_master.csv")
            return args
        train.make_model_args = make_args
        destination = final.ROOT / f"result/{train.EXPERIMENT_DIR}/residual_{a.model.removeprefix('residual_')}/seed_{a.seed}"
        call = argparse.Namespace(bundle_root=bundle, project_root=final.ROOT, output_dir=destination,
                                  seed=a.seed, temporal_model=a.model.removeprefix("residual_"), case_batch_size=32, device="cuda")
        ref = final.read_json(bundle / f"references/seed_{a.seed}.json")
        args = make_args(ref["config"], call.temporal_model, final.ROOT)
        if args.load_spectral_window_size != 192 or args.residual_clip != 0 or args.optimizer_update_mode != "full_set_accumulation":
            raise ValueError("Portable adapter changed the frozen residual protocol")
        if a.execute:
            train.run(call)
    else:
        ckpt = train.torch.load(out / f"00_protocol/models/{a.model}/seed_{a.seed}/best.pt", map_location="cpu", weights_only=False)
        destination = final.ROOT / f"result/retrained_physical_core/{a.model}/seed_{a.seed}"
        values = {**asdict(train.full.TransformerPhysicalTrainConfig()), **ckpt["cfg"],
                  "output_dir": str(destination), "blade_csv": str(out / "00_protocol/blade_master.csv"),
                  "device": "cuda", "prepare_cases": False, "run_test_after_training": False,
                  "use_load_spectral_disk_cache": False}
        cfg = train.full.TransformerPhysicalTrainConfig(**{f.name: values[f.name] for f in fields(train.full.TransformerPhysicalTrainConfig)})
        train.full.parse_args = lambda: (cfg, [], [], [], paths["train"], paths["valid"])
        if a.execute:
            if destination.exists():
                raise FileExistsError(destination)
            train.full.main()
    print("TRAINING_ADAPTER_PASS", a.model, a.seed, "140 train / 31 valid", "EXECUTED" if a.execute else "DRY_RUN_ONLY")


if __name__ == "__main__":
    main()
