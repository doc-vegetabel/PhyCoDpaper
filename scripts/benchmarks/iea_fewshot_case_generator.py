"""Step 3.2a: Generate strictly disjoint 24-train / 6-valid IEA 15-MW cases + benchmark PhyCoD fine-tuning throughput."""
from __future__ import annotations

import argparse
from dataclasses import asdict, fields
import json
import os
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["TORCHDYNAMO_DISABLE"] = "1"
import sys
import time
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "benchmarks"))
sys.path.insert(0, str(ROOT / "scripts" / "benchmarks"))

from run_cross_blade_suite import BD_EXE, OUT_P3, write_load_dat
from src.teacher.beamdyn_teacher_adapter import (
    BeamDynTeacherCaseConfig, run_teacher_case_beamdyn, load_teacher_6dof_response, resample_response_to_time_grid
)
from scripts.data_generation.run_eb_baseline_cases import run_student_case

IEA15_DIR = OUT_P3 / "iea15mw"
FS_DIR = IEA15_DIR / "fewshot_adaptation"
FS_DIR.mkdir(parents=True, exist_ok=True)


def make_disjoint_iea15_cases(etas_48: np.ndarray, meta: dict, n_sweep: int, n_rand: int, prefix: str, seed: int):
    t = np.linspace(0.0, 10.0, 1001)
    ramp = np.clip(t / 1.0, 0.0, 1.0)
    ramp = 0.5 * (1.0 - np.cos(np.pi * ramp))

    w_outer = etas_48 ** 1.5; w_outer /= w_outer.sum()
    w_quad = etas_48 ** 2.0; w_quad /= w_quad.sum()
    w_lin = etas_48 / etas_48.sum()
    w_last10 = np.zeros_like(etas_48); w_last10[-10:] = 1.0 / 10.0
    w_tip5 = np.zeros_like(etas_48); w_tip5[-5:] = 1.0 / 5.0
    profiles = [w_outer, w_lin, w_quad, w_last10, w_tip5]

    f1 = meta["f1_hz"]
    F0 = meta["F_10pct_L_N"]
    rng = np.random.default_rng(seed)

    cases = []
    for i in range(1, n_sweep + 1):
        w_sp = profiles[(i - 1) % len(profiles)]
        f0x = rng.uniform(0.18 * f1, 0.72 * f1)
        f1x = rng.uniform(max(f0x + 0.35 * f1, 0.70 * f1), 1.95 * f1)
        f0y = rng.uniform(0.25 * f1, 0.90 * f1)
        f1y = rng.uniform(max(f0y + 0.40 * f1, 0.90 * f1), 2.30 * f1)
        amp_base = 0.32 if w_sp is w_tip5 else (0.40 if w_sp is w_last10 else 0.55)
        ax = amp_base * rng.uniform(0.75, 1.25) * F0
        ay = amp_base * rng.uniform(0.35, 0.65) * F0
        ph_x = rng.uniform(0, 2 * np.pi)
        ph_y = rng.uniform(0, 2 * np.pi)
        px = 2.0 * np.pi * (f0x * t + 0.5 * (f1x - f0x) / 10.0 * t**2) + ph_x
        py = 2.0 * np.pi * (f0y * t + 0.5 * (f1y - f0y) / 10.0 * t**2) + ph_y
        F = np.zeros((len(t), 288), float)
        F[:, 0::6] = (ax * ramp * np.sin(px))[:, None] * w_sp[None, :]
        F[:, 1::6] = (ay * ramp * np.sin(py))[:, None] * w_sp[None, :]
        cases.append((f"{prefix}_sweep_{i:02d}", "frequency_sweep", t, F))

    for i in range(1, n_rand + 1):
        w_sp = profiles[(i - 1) % len(profiles)]
        amp_base = 0.50 if w_sp is w_tip5 else (0.62 if w_sp is w_last10 else 0.82)
        ax = amp_base * rng.uniform(0.75, 1.15) * F0
        ay = amp_base * rng.uniform(0.35, 0.60) * F0
        sx, sy = np.zeros_like(t), np.zeros_like(t)
        for _ in range(9):
            fx = rng.uniform(0.22 * f1, 2.2 * f1)
            fy = rng.uniform(0.30 * f1, 2.6 * f1)
            sx += rng.uniform(0.4, 1.2) * np.sin(2.0 * np.pi * fx * t + rng.uniform(0, 2 * np.pi))
            sy += rng.uniform(0.4, 1.2) * np.sin(2.0 * np.pi * fy * t + rng.uniform(0, 2 * np.pi))
        sx /= max(np.abs(sx).max(), 1e-6)
        sy /= max(np.abs(sy).max(), 1e-6)
        if i % 2 == 0:
            tc, sig = rng.uniform(2.8, 7.5), rng.uniform(1.3, 2.4)
            env = ramp * (0.28 + 0.72 * np.exp(-0.5 * ((t - tc) / sig) ** 2))
        else:
            env = ramp * (0.55 + 0.45 * np.sin(2.0 * np.pi * rng.uniform(0.08, 0.19) * t + rng.uniform(0, np.pi)))
        F = np.zeros((len(t), 288), float)
        F[:, 0::6] = (ax * env * sx)[:, None] * w_sp[None, :]
        F[:, 1::6] = (ay * env * sy)[:, None] * w_sp[None, :]
        cases.append((f"{prefix}_rand_{i:02d}", "random_nonstationary", t, F))
    return cases


def ensure_split_cases(split_name: str, cases_spec: list, blade_csv: Path, bd_dir: Path, etas_48: np.ndarray):
    sdir = FS_DIR / f"cases_{split_name}"
    sdir.mkdir(parents=True, exist_ok=True)
    npz_paths = []
    for cname, fam, t_grid, F_raw in cases_spec:
        npz_p = sdir / f"{cname}.npz"
        if not npz_p.exists():
            load_p = sdir / f"{cname}.dat"
            write_load_dat(load_p, etas_48, t_grid, F_raw)
            bd_out = sdir / f"bd_{cname}"
            bd_out.mkdir(exist_ok=True)
            t_cfg = BeamDynTeacherCaseConfig(
                case_name=cname, teacher_exe=str(BD_EXE),
                template_inp=str(bd_dir / "bd_driver_dynamic_iea15mw.inp"),
                output_dir=str(bd_out), use_time_series_load=True,
                t_initial=0.0, t_final=10.0, dt=0.002,
                time_series_load_file=str(load_p), keep_temp_inp=False,
            )
            bd_res = run_teacher_case_beamdyn(t_cfg)
            t_t, u_t_raw, _ = load_teacher_6dof_response(
                out_path=Path(bd_res["out"]).resolve(), node_start=2, node_end=49, demean=False
            )
            u_teacher = resample_response_to_time_grid(np.asarray(t_t, float), np.asarray(u_t_raw, float), t_grid)
            u_teacher = u_teacher - u_teacher[:1]

            run_student_case(
                blade_csv=str(blade_csv), output_dir=sdir / f"st_{cname}", case_name=cname,
                use_time_series_load=True, t_initial=0.0, t_final=10.0, dt=0.01,
                time_series_load_file=str(load_p),
                student_params={
                    "alpha_flap": 1.0, "alpha_edge": 1.0, "alpha_torsion": 1.0,
                    "zeta_structural": 0.015, "ref_freq_hz": None,
                    "use_base_initial_twist_phi": True, "base_phi_twist_column": "initial_twist_deg",
                    "base_phi_sign": -1.0, "rotate_mass": False,
                },
            )
            st_npz = np.load(sdir / f"st_{cname}" / f"{cname}_student_response.npz")
            np.savez_compressed(
                npz_p, time=t_grid, u_teacher=u_teacher,
                u_base=np.asarray(st_npz["u_full"], float),
                v_base=np.asarray(st_npz["v_full"], float),
                a_base=np.asarray(st_npz["a_full"], float),
                F_raw=np.asarray(st_npz["F_time"], float),
            )
        npz_paths.append((cname, fam, npz_p))
    return npz_paths


def main():
    meta = json.loads((IEA15_DIR / "blade_meta.json").read_text(encoding="utf-8"))
    blade_csv = Path(meta["blade_csv"])
    bd_dir = ROOT / "beamdyn_inputs" / "iea15mw"
    etas_48 = np.linspace(0.0, 1.0, 49)[1:]

    t0 = time.perf_counter()
    tr_spec = make_disjoint_iea15_cases(etas_48, meta, n_sweep=12, n_rand=12, prefix="fs_train", seed=20269001)
    va_spec = make_disjoint_iea15_cases(etas_48, meta, n_sweep=3, n_rand=3, prefix="fs_valid", seed=20269002)
    tr_list = ensure_split_cases("train24", tr_spec, blade_csv, bd_dir, etas_48)
    va_list = ensure_split_cases("valid6", va_spec, blade_csv, bd_dir, etas_48)
    print(f"Generated 24 train + 6 valid IEA 15-MW cases in {time.perf_counter()-t0:.1f}s", flush=True)

    # Cache GPU-batched spectral features for 24 train + 6 valid
    import finalize_and_verify_nrel5mw as final
    stub = types.ModuleType("torch._dynamo")
    stub.disable = lambda fn=None, recursive=True: (fn if fn is not None else (lambda f: f))
    stub.graph_break = lambda: None
    stub.is_compiling = lambda: False
    sys.modules["torch._dynamo"] = stub

    train_mod, device = final.runtime()
    torch = train_mod.torch
    from fast_alignment_loss import install_exact_fast_alignment_loss
    install_exact_fast_alignment_loss(train_mod)

    bundle = final.OUT / "00_protocol/frozen_training"
    ref0 = json.loads((bundle / "references/seed_20240515.json").read_text(encoding="utf-8"))
    base_args = train_mod.make_model_args(ref0["config"], "transformer", ROOT)
    loading_args = argparse.Namespace(**{**vars(base_args), "blade_csv": str(blade_csv), "use_load_spectral_features": False})

    from spectral_cache_utils import load_or_build_spectral_by_case

    def load_and_cache(split_tag, items):
        cases = []
        for cname, fam, npz_p in items:
            c = train_mod.residual.load_case(npz_p, device=device, dtype=torch.float64, max_steps=None, args=loading_args)
            c.name, c.family = cname, fam
            cases.append(c)
        cache_p = FS_DIR / f"spectral_{split_tag}_by_case.pt"
        load_or_build_spectral_by_case(
            cases=cases,
            cache_path=cache_p,
            compute_fn=train_mod.residual.compute_causal_load_spectral_features_from_force,
            base_args=base_args,
            device=device,
            torch_mod=torch,
            blade_id="iea15mw",
            split=split_tag,
            batch_size=12,
        )
        return cases

    tr_cases = load_and_cache("train24", tr_list)
    va_cases = load_and_cache("valid6", va_list)
    print("Cached spectral features for 24 train + 6 valid IEA 15-MW cases.", flush=True)

    # Throughput timing: 2 epochs of PhyCoD fine-tuning on 24 IEA 15-MW cases (batch_size=4)
    geo_bundle = train_mod.residual.build_blade_geometry_features(train_mod.residual.BladeGeometryFeatureConfig(
        blade_csv=str(blade_csv), twist_column="initial_twist_deg", phi_sign=-1.0, exclude_root_station=True
    ))
    geo_t = torch.as_tensor(geo_bundle.features, dtype=torch.float32, device=device)

    ckpt = torch.load(final.OUT / "00_protocol/models/phycod/seed_20240517/best.pt", map_location="cpu", weights_only=False)
    values = {**asdict(train_mod.full.TransformerPhysicalTrainConfig()), **ckpt["cfg"],
              "device": "cuda", "blade_csv": str(blade_csv), "use_load_spectral_disk_cache": False}
    cfg = train_mod.full.TransformerPhysicalTrainConfig(**{f.name: values[f.name] for f in fields(train_mod.full.TransformerPhysicalTrainConfig)})
    phy_model, _ = train_mod.full.build_training_model(
        cfg=cfg, registry=train_mod.full.build_physical_parameter_registry(enabled_params=cfg.enabled_params),
        geometry_dim=geo_bundle.feature_dim, dtype_core=torch.float64, device=device,
    )
    sd = {k: v for k, v in ckpt["model_state_dict"].items() if not k.startswith("physical_core.")}
    phy_model.load_state_dict(sd, strict=False)
    # Re-fit spectral normalization on IEA 15-MW train24
    sp_stats = train_mod.fit_common_spectral_stats(tr_cases)
    if sp_stats[0] is not None:
        phy_model.encoder.set_load_spectral_normalization(*sp_stats)

    index = train_mod.indices_for(48, device)
    schedule = train_mod.read_schedule(bundle / "references/full_history_20240517.csv")
    cfg_ep = train_mod.epoch_config(ref0["config"], schedule[-1])
    train_mod.full.prime_alignment_loss_caches(cases=tr_cases + va_cases, cfg=cfg_ep, x_idx=index["x_idx"], y_idx=index["y_idx"])
    optimizer = torch.optim.AdamW(phy_model.parameters(), lr=3e-4, weight_decay=1e-4)

    for ep in range(1, 3):
        phy_model.train()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        te0 = time.perf_counter()
        ep_losses = []
        bs = 4
        for st in range(0, len(tr_cases), bs):
            chunk = tr_cases[st:st+bs]
            out = phy_model(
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
            b_losses = []
            for pred, c in zip(out.u_pred, chunk):
                m = train_mod.case_loss(pred, c, cfg_ep, index)
                b_losses.append(m["total_loss"])
                ep_losses.append(float(m["total_loss"].detach().cpu()))
            (torch.stack(b_losses).sum() / len(tr_cases)).backward()
        torch.nn.utils.clip_grad_norm_(phy_model.parameters(), 1.0)
        optimizer.step()
        torch.cuda.synchronize()
        dt_ep = time.perf_counter() - te0
        print(
            f"[TIMING] PhyCoD IEA15MW ep={ep} (24 cases, bs=4): {dt_ep:.1f}s | loss={np.mean(ep_losses):.4f} "
            f"| peak_vram={torch.cuda.max_memory_allocated()/1e9:.2f} GB | est 30ep={dt_ep*30/60:.1f} min",
            flush=True,
        )


if __name__ == "__main__":
    main()
