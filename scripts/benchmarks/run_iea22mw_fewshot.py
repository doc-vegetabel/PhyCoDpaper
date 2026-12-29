"""IEA 22-MW Few-Shot Adaptation: IEA 22-MW 24-Case Few-Shot Adaptation (All 6 Pretrained Models + PhyCoD From-Scratch, 3 Seeds).

Mirrors the exact IEA 15-MW few-shot adaptation protocol (24 disjoint train / 6 valid -> 20 strictly
held-out test cases, 20 epochs = 120 gradient steps, bs=4, AdamW lr=3e-4->3e-5, wd=1e-4) across
all 3 frozen seeds (20240515, 20240516, 20240517) and evaluates native BeamDyn accelerations.

All outputs are stored exclusively under `metrics/cross_blade_iea10_15_22mw/iea22mw_fewshot/`.
Reference benchmark archives are treated as read-only.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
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
from scipy.stats import wilcoxon

from run_cross_blade_suite import BD_EXE, OUT_P3, write_load_dat
from src.teacher.beamdyn_teacher_adapter import (
    BeamDynTeacherCaseConfig, run_teacher_case_beamdyn, load_teacher_6dof_response, resample_response_to_time_grid,
)
from scripts.data_generation.run_eb_baseline_cases import run_student_case
from iea_fewshot_case_generator import make_disjoint_iea15_cases

IEA22_DIR = OUT_P3 / "iea22mw"
HP_CROSS_22 = ROOT / "metrics" / "native_acceleration_audit" / "cross_blade" / "iea22mw"
OUT_DIR = ROOT / "metrics" / "cross_blade_iea10_15_22mw" / "iea22mw_fewshot"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEEDS = (20240515, 20240516, 20240517)
DT = 0.01


def _gen_one_22mw_case(job: tuple):
    cname, fam, t_grid, F_raw, etas_48, blade_csv_str, bd_dir_str, sdir_str = job
    sdir = Path(sdir_str)
    npz_p = sdir / f"{cname}.npz"
    if npz_p.exists():
        return cname, "cached"
    sdir.mkdir(parents=True, exist_ok=True)
    load_p = sdir / f"{cname}.dat"
    write_load_dat(load_p, etas_48, t_grid, F_raw)
    bd_out = sdir / f"bd_{cname}"
    bd_out.mkdir(exist_ok=True)
    t_cfg = BeamDynTeacherCaseConfig(
        case_name=cname, teacher_exe=str(BD_EXE),
        template_inp=str(Path(bd_dir_str) / "bd_driver_dynamic_iea22mw.inp"),
        output_dir=str(bd_out), use_time_series_load=True,
        t_initial=0.0, t_final=10.0, dt=0.002,
        time_series_load_file=str(load_p), keep_temp_inp=False,
    )
    bd_res = run_teacher_case_beamdyn(t_cfg)
    t_t, u_raw, _ = load_teacher_6dof_response(out_path=Path(bd_res["out"]).resolve(), node_start=2, node_end=49, demean=False)
    u_teacher = resample_response_to_time_grid(np.asarray(t_t, float), np.asarray(u_raw, float), t_grid)
    u_teacher = u_teacher - u_teacher[:1]

    run_student_case(
        blade_csv=blade_csv_str, output_dir=sdir / f"st_{cname}", case_name=cname,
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
    # Remove bulky raw BeamDyn text output after packing
    for p_rm in bd_out.glob("*"):
        try:
            p_rm.unlink()
        except OSError:
            pass
    try:
        bd_out.rmdir()
    except OSError:
        pass
    return cname, "ok"


def ensure_22mw_splits(meta: dict, workers: int = 6):
    etas_48 = np.linspace(0.0, 1.0, 49)[1:]
    blade_csv = str(meta["blade_csv"])
    bd_dir = str(ROOT / "beamdyn_inputs" / "iea22mw")
    tr_spec = make_disjoint_iea15_cases(etas_48, meta, n_sweep=12, n_rand=12, prefix="fs22_train", seed=20269201)
    va_spec = make_disjoint_iea15_cases(etas_48, meta, n_sweep=3, n_rand=3, prefix="fs22_valid", seed=20269202)

    jobs = []
    for sp_name, spec in (("train24", tr_spec), ("valid6", va_spec)):
        sdir = str(OUT_DIR / f"cases_{sp_name}")
        for cname, fam, t_g, F_r in spec:
            jobs.append((cname, fam, t_g, F_r, etas_48, blade_csv, bd_dir, sdir))

    pending = [j for j in jobs if not (Path(j[7]) / f"{j[0]}.npz").exists()]
    print(f"IEA 22-MW adaptation cases: {len(jobs)} total | cached={len(jobs)-len(pending)} | pending={len(pending)}", flush=True)
    if pending:
        t0 = time.perf_counter()
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for i, (cn, st) in enumerate(ex.map(_gen_one_22mw_case, pending), 1):
                if i % 10 == 0 or i == len(pending):
                    print(f"  [IEA 22-MW GEN] {i}/{len(pending)} ({time.perf_counter()-t0:.1f}s)", flush=True)


def calc_native_a_sxy(pred: np.ndarray, a_nat: np.ndarray, base: np.ndarray) -> float:
    ap = np.gradient(np.gradient(pred, DT, axis=0, edge_order=2), DT, axis=0, edge_order=2)
    ab = np.gradient(np.gradient(base, DT, axis=0, edge_order=2), DT, axis=0, edge_order=2)
    sx = sy = 0.0
    for ax, off in (("X", 0), ("Y", 1)):
        cols = np.arange(off, 288, 6)
        mf = float(np.mean((ap[:, cols] - a_nat[:, cols]) ** 2) / max(np.mean((ab[:, cols] - a_nat[:, cols]) ** 2), 1e-30))
        ml = float(np.mean((ap[:, cols[-5:]] - a_nat[:, cols[-5:]]) ** 2) / max(np.mean((ab[:, cols[-5:]] - a_nat[:, cols[-5:]]) ** 2), 1e-30))
        mt = float(np.mean((ap[:, cols[-1]] - a_nat[:, cols[-1]]) ** 2) / max(np.mean((ab[:, cols[-1]] - a_nat[:, cols[-1]]) ** 2), 1e-30))
        val = 0.4 * mf + 0.4 * ml + 0.2 * mt
        if ax == "X":
            sx = val
        else:
            sy = val
    return 0.6 * sx + 0.4 * sy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["1D-FNO", "PhyCNN", "RT", "DeepONet", "RL", "PhyCoD", "PhyCoD_scratch"])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--reeval-only", action="store_true", help="Re-evaluate existing frozen best.pt checkpoints on case-keyed test20 without retraining.")
    args_cli = ap.parse_args()

    t_all = time.perf_counter()
    meta = json.loads((IEA22_DIR / "blade_meta.json").read_text(encoding="utf-8"))
    if not args_cli.reeval_only:
        ensure_22mw_splits(meta, workers=args_cli.workers)

    if "torch._dynamo" not in sys.modules:
        stub = types.ModuleType("torch._dynamo")
        stub.disable = lambda fn=None, recursive=True: (fn if fn is not None else (lambda f: f))
        stub.graph_break = lambda: None
        stub.is_compiling = lambda: False
        sys.modules["torch._dynamo"] = stub

    import finalize_and_verify_nrel5mw as final
    from neural_comparators import build_comparator_model
    from fast_alignment_loss import install_exact_fast_alignment_loss
    from run_iea15mw_fewshot import (
        calc_uva_scores, set_spectral_norm_safe, forward_model, build_pretrained_model, holm_adjust,
    )

    train_mod, device = final.runtime()
    torch = train_mod.torch
    install_exact_fast_alignment_loss(train_mod)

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

    def load_split(npz_paths: list[Path], cache_p: Path, split_label: str):
        cases = []
        for p in npz_paths:
            c = train_mod.residual.load_case(p, device=device, dtype=torch.float64, max_steps=None, args=loading_args)
            c.name = p.stem
            c.family = "frequency_sweep" if "sweep" in c.name else "random_nonstationary"
            cases.append(c)
        load_or_build_spectral_by_case(
            cases=cases,
            cache_path=cache_p,
            compute_fn=train_mod.residual.compute_causal_load_spectral_features_from_force,
            base_args=base_args,
            device=device,
            torch_mod=torch,
            blade_id="iea22mw",
            split=split_label,
            batch_size=12,
        )
        return cases

    tr_c, va_c = [], []
    if not args_cli.reeval_only:
        tr_c = load_split(sorted((OUT_DIR / "cases_train24").glob("fs22_train_*.npz")), OUT_DIR / "spectral_train24_by_case.pt", "train24")
        va_c = load_split(sorted((OUT_DIR / "cases_valid6").glob("fs22_valid_*.npz")), OUT_DIR / "spectral_valid6_by_case.pt", "valid6")
        sp_stats = train_mod.fit_common_spectral_stats(tr_c)
    else:
        sp_stats = None
    te_dir = IEA22_DIR / "cases"
    if not te_dir.exists() and (ROOT / "trajectories_iea_cross_blade" / "iea22mw").exists():
        te_dir = ROOT / "trajectories_iea_cross_blade" / "iea22mw"
    te_c = load_split(sorted(te_dir.glob("iea22mw_*.npz")), IEA22_DIR / "spectral_features_20cases_by_case.pt", "test20")

    index = train_mod.indices_for(48, device)
    schedule = train_mod.read_schedule(bundle / "references/full_history_20240517.csv")
    cfg_ep = train_mod.epoch_config(ref0["config"], schedule[-1])
    if not args_cli.reeval_only:
        train_mod.full.prime_alignment_loss_caches(cases=tr_c + va_c, cfg=cfg_ep, x_idx=index["x_idx"], y_idx=index["y_idx"])

    def eval_22(model, mkey: str, cases: list, cfg_l):
        model.eval()
        fw_key = "PhyCoD" if mkey.startswith("PhyCoD") else mkey
        losses, rows = [], []
        with torch.inference_mode():
            for c in cases:
                u_pred_b, out_obj = forward_model(train_mod, model, fw_key, [c], geo_t, torch)
                up = u_pred_b[0]
                if cfg_l is not None:
                    losses.append(float(train_mod.case_loss(up, c, cfg_l, index)["total_loss"].detach().cpu()))
                pred_np = up.detach().cpu().numpy().astype(np.float64)
                ref_np = c.u_teacher.detach().cpu().numpy().astype(np.float64)
                base_np = c.u_static.detach().cpu().numpy().astype(np.float64)
                sc = calc_uva_scores(pred_np, ref_np, base_np)
                nat_p = HP_CROSS_22 / f"{c.name}_native.npz"
                if nat_p.exists():
                    sc["a_nat_S_XY"] = calc_native_a_sxy(pred_np, np.load(nat_p)["a_native"].astype(np.float64), base_np)
                if out_obj is not None and hasattr(out_obj, "theta"):
                    th = out_obj.theta[0].detach().cpu().numpy()
                    sc["alpha_x_mean"], sc["alpha_y_mean"], sc["alpha_xy_mean"] = float(th[:, 0].mean()), float(th[:, 1].mean()), float(th[:, 2].mean())
                rows.append({"case_name": c.name, "family": c.family, **sc})
        return (float(np.mean(losses)) if losses else float("nan")), pd.DataFrame(rows)

    all_s, all_c = [], []
    for mkey in args_cli.models:
        for seed in args_cli.seeds:
            slug = mkey.lower().replace("-", "").replace(" ", "_")
            rdir = OUT_DIR / "runs" / slug / f"seed_{seed}"
            sum_p, case_p = rdir / "eval_summary.json", rdir / "test20_cases.csv"
            if args_cli.reeval_only:
                ckpt_p = rdir / "best.pt"
                if not ckpt_p.exists():
                    alt_ck = ROOT / "checkpoints" / "iea22mw_fewshot" / slug / f"seed_{seed}" / "best.pt"
                    if alt_ck.exists():
                        ckpt_p = alt_ck
                assert ckpt_p.exists(), f"Missing frozen checkpoint {ckpt_p}"
                prev_sum = json.loads(sum_p.read_text(encoding="utf-8")) if sum_p.exists() else {}
                ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
                if mkey == "PhyCoD_scratch":
                    values = {**asdict(train_mod.full.TransformerPhysicalTrainConfig()), **ref0["config"],
                              "device": "cuda", "blade_csv": str(blade_csv), "use_load_spectral_disk_cache": False}
                    cfg = train_mod.full.TransformerPhysicalTrainConfig(**{f.name: values[f.name] for f in fields(train_mod.full.TransformerPhysicalTrainConfig)})
                    model, _ = train_mod.full.build_training_model(
                        cfg=cfg, registry=train_mod.full.build_physical_parameter_registry(enabled_params=cfg.enabled_params),
                        geometry_dim=geo_b.feature_dim, dtype_core=torch.float64, device=device,
                    )
                else:
                    model = build_pretrained_model(final, train_mod, build_comparator_model, mkey, seed, blade_csv, geo_b.feature_dim, base_args, device, torch)
                set_spectral_norm_safe(model, *sp_stats)
                model.load_state_dict({k: v.to(device) for k, v in ck["model_state_dict"].items()}, strict=True)
                _, te_df = eval_22(model, mkey, te_c, None)
                te_df.insert(0, "seed", seed)
                te_df.insert(0, "model", mkey)
                te_df.to_csv(case_p, index=False)
                s_row = {
                    "model": mkey,
                    "seed": seed,
                    "best_epoch": int(ck.get("best_epoch", prev_sum.get("best_epoch", 20))),
                    "train_min": float(prev_sum.get("train_min", 0.0)),
                }
                for col in ("u_S_X", "u_S_Y", "u_S_XY", "v_S_XY", "a_S_XY", "a_nat_S_XY", "root_rmse_X_mm", "roughness_ratio_Y",
                            "alpha_x_mean", "alpha_y_mean", "alpha_xy_mean"):
                    if col in te_df.columns:
                        s_row[f"test20__{col}"] = float(te_df[col].mean())
                sum_p.write_text(json.dumps(s_row, indent=2), encoding="utf-8")
                print(
                    f"  [REEVAL] {mkey:14s} s={seed} | TEST20: u={s_row['test20__u_S_XY']:.4f}, "
                    f"v={s_row['test20__v_S_XY']:.4f}, a={s_row['test20__a_S_XY']:.2f} "
                    f"(a_nat={s_row.get('test20__a_nat_S_XY', float('nan')):.4f}), rootX={s_row['test20__root_rmse_X_mm']:.2f} mm",
                    flush=True,
                )
                all_s.append(s_row)
                all_c.append(te_df)
                del model, ck
                gc.collect()
                torch.cuda.empty_cache()
                continue
            if sum_p.exists() and case_p.exists():
                print(f"[SKIP] {mkey} s={seed} already done.", flush=True)
                all_s.append(json.loads(sum_p.read_text(encoding="utf-8")))
                all_c.append(pd.read_csv(case_p))
                continue
            rdir.mkdir(parents=True, exist_ok=True)
            print(f"\n=== [IEA 22-MW FEW-SHOT] {mkey} | seed={seed} | 20 ep ===", flush=True)
            torch.manual_seed(seed)
            np.random.seed(seed)
            torch.cuda.manual_seed_all(seed)

            if mkey == "PhyCoD_scratch":
                values = {**asdict(train_mod.full.TransformerPhysicalTrainConfig()), **ref0["config"],
                          "device": "cuda", "blade_csv": str(blade_csv), "use_load_spectral_disk_cache": False}
                cfg = train_mod.full.TransformerPhysicalTrainConfig(**{f.name: values[f.name] for f in fields(train_mod.full.TransformerPhysicalTrainConfig)})
                model, _ = train_mod.full.build_training_model(
                    cfg=cfg, registry=train_mod.full.build_physical_parameter_registry(enabled_params=cfg.enabled_params),
                    geometry_dim=geo_b.feature_dim, dtype_core=torch.float64, device=device,
                )
            else:
                model = build_pretrained_model(final, train_mod, build_comparator_model, mkey, seed, blade_csv, geo_b.feature_dim, base_args, device, torch)

            set_spectral_norm_safe(model, *sp_stats)
            opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args_cli.epochs, eta_min=3e-5)

            fw_key = "PhyCoD" if mkey.startswith("PhyCoD") else mkey
            best_vl, best_ep, best_state = float("inf"), 0, None
            bs = 4
            t0 = time.perf_counter()
            for ep in range(1, args_cli.epochs + 1):
                model.train()
                te0 = time.perf_counter()
                rng = np.random.default_rng(seed * 1000 + ep)
                perm = rng.permutation(len(tr_c))
                ep_l = []
                for st in range(0, len(tr_c), bs):
                    chunk = [tr_c[i] for i in perm[st : st + bs]]
                    opt.zero_grad(set_to_none=True)
                    u_pred_b, _ = forward_model(train_mod, model, fw_key, chunk, geo_t, torch)
                    b_l = [train_mod.case_loss(p, c, cfg_ep, index)["total_loss"] for p, c in zip(u_pred_b, chunk)]
                    loss_b = torch.stack(b_l).mean()
                    loss_b.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    ep_l.append(float(loss_b.detach().cpu()))
                sched.step()
                va_l, va_df = eval_22(model, mkey, va_c, cfg_ep)
                if va_l < best_vl:
                    best_vl, best_ep = va_l, ep
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if ep in (1, 5, 10, 15, args_cli.epochs):
                    print(f"  ep={ep:02d}/{args_cli.epochs:02d} ({time.perf_counter()-te0:4.1f}s) | tr={np.mean(ep_l):.4f} | va={va_l:.4f} (u={va_df['u_S_XY'].mean():.3f}, a={va_df['a_S_XY'].mean():.2f})", flush=True)

            torch.save({"model": mkey, "seed": seed, "best_epoch": best_ep, "best_valid_loss": best_vl, "model_state_dict": best_state}, rdir / "best.pt")
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()}, strict=True)
            _, te_df = eval_22(model, mkey, te_c, None)
            te_df.insert(0, "seed", seed)
            te_df.insert(0, "model", mkey)
            te_df.to_csv(case_p, index=False)

            s_row = {"model": mkey, "seed": seed, "best_epoch": best_ep, "train_min": (time.perf_counter() - t0) / 60.0}
            for col in ("u_S_X", "u_S_Y", "u_S_XY", "v_S_XY", "a_S_XY", "a_nat_S_XY", "root_rmse_X_mm", "roughness_ratio_Y",
                        "alpha_x_mean", "alpha_y_mean", "alpha_xy_mean"):
                if col in te_df.columns:
                    s_row[f"test20__{col}"] = float(te_df[col].mean())
            sum_p.write_text(json.dumps(s_row, indent=2), encoding="utf-8")
            print(
                f"  ==> DONE {mkey} s={seed} ({s_row['train_min']:.1f}m) | TEST20: u={s_row['test20__u_S_XY']:.3f}, "
                f"v={s_row['test20__v_S_XY']:.3f}, a={s_row['test20__a_S_XY']:.2f} (a_nat={s_row.get('test20__a_nat_S_XY', float('nan')):.2f}), "
                f"rootX={s_row['test20__root_rmse_X_mm']:.2f} mm",
                flush=True,
            )
            all_s.append(s_row)
            all_c.append(te_df)
            del model, opt, sched, best_state
            gc.collect()
            torch.cuda.empty_cache()

    df_s = pd.DataFrame(all_s)
    df_c = pd.concat(all_c, ignore_index=True)
    df_s.to_csv(OUT_DIR / "iea22mw_fewshot_by_seed.csv", index=False)
    df_c.to_csv(OUT_DIR / "iea22mw_fewshot_by_case.csv", index=False)

    master_rows = []
    for mkey in args_cli.models:
        g = df_s[df_s["model"] == mkey]
        if g.empty:
            continue
        r = {"model": mkey, "n_seeds": len(g)}
        for col in ("test20__u_S_XY", "test20__v_S_XY", "test20__a_S_XY", "test20__a_nat_S_XY", "test20__root_rmse_X_mm",
                    "test20__alpha_x_mean", "test20__alpha_y_mean", "test20__alpha_xy_mean"):
            if col in g.columns and g[col].notna().any():
                r[f"{col}_mean"] = float(g[col].mean())
                r[f"{col}_std"] = float(g[col].std(ddof=1)) if len(g) > 1 else 0.0
        master_rows.append(r)
    df_m = pd.DataFrame(master_rows)
    df_m.to_csv(OUT_DIR / "iea22mw_fewshot_master_table.csv", index=False)

    # Automatically compute paired two-sided Wilcoxon + Holm statistics (single canonical source)
    if "PhyCoD" in set(df_c["model"].unique()):
        comps = [m for m in ("1D-FNO", "PhyCNN", "RT", "DeepONet", "RL") if m in set(df_c["model"].unique())]
        w_rows = []
        for metric in ("u_S_XY", "v_S_XY", "a_nat_S_XY"):
            if metric not in df_c.columns:
                continue
            piv = df_c.groupby(["case_name", "model"])[metric].mean().unstack("model")
            p_raw, wins_l, m_phy_l, m_cmp_l = [], [], [], []
            for comp in comps:
                diff = (piv[comp] - piv["PhyCoD"]).dropna().values
                wins_l.append(int((diff > 0).sum()))
                m_phy_l.append(float(piv["PhyCoD"].mean()))
                m_cmp_l.append(float(piv[comp].mean()))
                p_raw.append(float(wilcoxon(diff, alternative="two-sided").pvalue))
            p_holm = holm_adjust(p_raw)
            for comp, mp, mc, wv, pr, ph in zip(comps, m_phy_l, m_cmp_l, wins_l, p_raw, p_holm):
                w_rows.append({
                    "metric": metric, "comparator": comp,
                    "phycod_mean": mp, "comparator_mean": mc,
                    "phycod_wins_of_20": wv, "p_raw": pr, "p_holm": ph,
                })
        pd.DataFrame(w_rows).to_csv(OUT_DIR / "iea22mw_fewshot_wilcoxon_stats.csv", index=False)

    print("\n================ IEA 22-MW FEW-SHOT ADAPTATION: IEA 22-MW 24-CASE ADAPTATION SUMMARY (3 SEEDS) ================", flush=True)
    for _, r in df_m.iterrows():
        print(
            f"  {r['model']:15s} | u={r['test20__u_S_XY_mean']:.3f}+/-{r['test20__u_S_XY_std']:.3f} "
            f"| v={r['test20__v_S_XY_mean']:.3f} | a={r['test20__a_S_XY_mean']:.2f} "
            f"(a_nat={r.get('test20__a_nat_S_XY_mean', float('nan')):.2f}) | rootX={r['test20__root_rmse_X_mm_mean']:.2f} mm",
            flush=True,
        )
    print(f"\n[IEA 22-MW FEW-SHOT ADAPTATION: COMPLETE] Total elapsed: {(time.perf_counter()-t_all)/60:.1f} min -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
