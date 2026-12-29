"""High-Precision Kinematics-1: Run high-precision OpenFAST BeamDyn (OutFmt=ES20.12E3 + native TV/TA)
for all 45 NREL 5-MW benchmark cases (31 main31 + 5 continuation20s + 9 engineering9_A)
and extract native TV/TA for all 60 cross-blade test cases (IEA 10/15/22-MW) plus
high-precision ES20.12E3 verification on representative IEA 10-MW and 15-MW cases.

NEVER modifies result/paper_final_v1/ or metrics/cross_blade_iea10_15_22mw/.
All outputs are written to metrics/native_acceleration_audit/.
"""
from __future__ import annotations
from pathlib import Path
import os

import concurrent.futures
import json
import pathlib
import shutil
import subprocess
import time
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EXE = Path(os.environ.get("BEAMDYN_EXE", "beamdyn_driver"))
OUT_DIR = ROOT / "metrics" / "native_acceleration_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BD_5MW_SRC = ROOT / "beamdyn_inputs" / "nrel5mw"
GEN_PRESCRIBED = ROOT / "result" / "paper_final_v1" / "00_protocol" / "generation_inputs" / "prescribed_loads"
GEN_ENG = ROOT / "result" / "paper_final_v1" / "00_protocol" / "generation_inputs" / "engineering_loads"
DATA_PROTO = ROOT / "result" / "paper_final_v1" / "00_protocol" / "data"
BM_5MW = pd.read_csv(ROOT / "configs" / "blades" / "nrel5mw_blade_49stations.csv")
ETAS_5MW_FREE = BM_5MW["r_over_R"].values[1:]  # 48 free stations

P3_DIR = ROOT / "metrics" / "cross_blade_iea10_15_22mw"


def parse_beamdyn_full_kinematics(out_path: pathlib.Path, dt_target: float = 0.01):
    """Parse Time, 48-node (nodes 2..49) u (TD), v (TV), a (TA) in 6DOF (288 cols) + RootMxyz."""
    lines = out_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    hdr_idx = None
    for i, ln in enumerate(lines[:20]):
        if ln.strip().startswith("Time"):
            hdr_idx = i
            break
    assert hdr_idx is not None, f"Header not found in {out_path}"
    hdr = lines[hdr_idx].split()
    col_map = {name: j for j, name in enumerate(hdr)}
    data = np.loadtxt(lines[hdr_idx + 2:])
    t_raw = data[:, col_map["Time"]]

    # Build column indices for nodes 2..49, 6 DOF each: [Tx, Ty, Tz, Rx, Ry, Rz]
    def get_block(trans_prefix: str, rot_prefix: str):
        cols = []
        for n in range(2, 50):
            tag = f"N{n:03d}_"
            for suf in (f"{trans_prefix}xr", f"{trans_prefix}yr", f"{trans_prefix}zr",
                        f"{rot_prefix}xr", f"{rot_prefix}yr", f"{rot_prefix}zr"):
                cols.append(col_map[tag + suf])
        return data[:, cols]

    u_raw = get_block("TD", "RD")
    v_raw = get_block("TV", "RV")
    a_raw = get_block("TA", "RA")
    root_m_raw = np.column_stack([data[:, col_map[c]] for c in ("RootMxr", "RootMyr", "RootMzr")])
    return t_raw, u_raw, v_raw, a_raw, root_m_raw


def resample_to_grid(t_raw: np.ndarray, arr: np.ndarray, t_dst: np.ndarray) -> np.ndarray:
    if len(t_raw) >= len(t_dst) and np.allclose(t_raw[:len(t_dst)], t_dst, atol=1e-7):
        return arr[:len(t_dst)].copy()
    # Check exact integer stride (e.g. dt=0.002 -> dt=0.01, stride=5)
    dt_raw = float(np.median(np.diff(t_raw)))
    dt_dst = float(np.median(np.diff(t_dst)))
    stride = int(round(dt_dst / dt_raw))
    if stride >= 1 and abs(stride * dt_raw - dt_dst) < 1e-7:
        sel = np.arange(0, len(t_dst) * stride, stride)
        if sel[-1] < len(t_raw) and np.allclose(t_raw[sel], t_dst, atol=1e-6):
            return arr[sel].copy()
    out = np.zeros((len(t_dst), arr.shape[1]), dtype=np.float64)
    for j in range(arr.shape[1]):
        out[:, j] = np.interp(t_dst, t_raw, arr[:, j])
    return out


def write_dat_from_fraw(dat_path: pathlib.Path, t: np.ndarray, F_raw: np.ndarray, etas: np.ndarray):
    hdr_cols = ["time"] + [f"{c}{i}" for i in range(1, 49) for c in ("Fx", "Fy", "Fz", "Mx", "My", "Mz")]
    lines = ["48", " ".join(f"{e:.6f}" for e in etas), " ".join(hdr_cols)]
    for k in range(len(t)):
        vals = " ".join(f"{v:.9e}" for v in F_raw[k])
        lines.append(f"{t[k]:.6f} {vals}")
    dat_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_one_5mw_case(task: dict) -> dict:
    split = task["split"]
    case_name = task["case_name"]
    npz_path = pathlib.Path(task["npz_path"])
    out_npz = OUT_DIR / "nrel5mw" / split / f"{case_name}_hp.npz"
    out_npz.parent.mkdir(parents=True, exist_ok=True)

    z = np.load(npz_path)
    t_dst = z["time"]
    u_frozen = z["u_teacher"]
    t_final = float(t_dst[-1])
    dt_teacher = float(np.median(np.diff(z["time_teacher_raw"])))

    # Isolated workdir per case for safe parallel execution
    wdir = OUT_DIR / "_work_5mw" / f"{split}__{case_name}"
    if wdir.exists():
        shutil.rmtree(wdir)
    wdir.mkdir(parents=True, exist_ok=True)
    for fn in ("bd_primary_nrel_5mw.inp", "nrel_5mw_blade.inp", "bd_driver_dynamic_nrel_5mw.inp"):
        shutil.copy2(BD_5MW_SRC / fn, wdir / fn)

    # Upgrade OutFmt to ES20.12E3
    pri = wdir / "bd_primary_nrel_5mw.inp"
    ptxt = pri.read_text(encoding="utf-8")
    assert '"ES10.3E2"' in ptxt
    pri.write_text(ptxt.replace('"ES10.3E2"', '"ES20.12E3"'), encoding="utf-8")

    # Select load file: exact original .dat if present, else reconstruct from F_raw
    orig_dat = None
    if split == "main31":
        cand = GEN_PRESCRIBED / f"{case_name}.dat"
        if cand.exists():
            orig_dat = cand
    elif split == "continuation20s":
        cand = GEN_PRESCRIBED / f"{case_name}_20s.dat"
        if cand.exists():
            orig_dat = cand
    elif split == "engineering9_A":
        cand = GEN_ENG / f"{case_name}.dat"
        if cand.exists():
            orig_dat = cand

    if orig_dat is not None:
        dat_path = orig_dat.resolve()
        load_source = "original_dat"
    else:
        dat_path = (wdir / f"{case_name}_rec.dat").resolve()
        write_dat_from_fraw(dat_path, t_dst, z["F_raw"], ETAS_5MW_FREE)
        load_source = "reconstructed_F_raw"

    # Build driver
    drv = wdir / "run_driver.inp"
    dtxt = (wdir / "bd_driver_dynamic_nrel_5mw.inp").read_text(encoding="utf-8")
    dlines = []
    for ln in dtxt.splitlines():
        if "t_final" in ln:
            dlines.append(f"{t_final:<12g} t_final              - Ending time of simulation")
        elif ln.strip() and ln.strip().split(maxsplit=1)[-1].startswith("dt"):
            dlines.append(f"{dt_teacher:<12g} dt                   - Time increment size")
        elif "UseTimeSeriesLoad" in ln:
            dlines.append("True         UseTimeSeriesLoad    - Use time-series multi-point load?")
        elif "TimeSeriesLoadFile" in ln:
            dlines.append('"' + str(dat_path).replace("\\", "/") + '"   TimeSeriesLoadFile')
        else:
            dlines.append(ln)
    drv.write_text("\n".join(dlines) + "\n", encoding="utf-8")

    t0 = time.perf_counter()
    res = subprocess.run([str(EXE), drv.name], cwd=wdir, capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    if res.returncode != 0:
        raise RuntimeError(f"BeamDyn failed on {split}/{case_name}: {res.stderr[-400:]}")

    t_raw, u_raw, v_raw, a_raw, root_m_raw = parse_beamdyn_full_kinematics(wdir / "run_driver.out")
    u_hp = resample_to_grid(t_raw, u_raw, t_dst)
    v_nat = resample_to_grid(t_raw, v_raw, t_dst)
    a_nat = resample_to_grid(t_raw, a_raw, t_dst)
    root_m = resample_to_grid(t_raw, root_m_raw, t_dst)

    # Match initial-offset convention of frozen data
    if int(z["remove_initial_offset"].item()) == 1:
        u_hp = u_hp - u_hp[:1, :]

    # Quality check against frozen u_teacher
    x_cols = np.arange(0, 288, 6)
    y_cols = np.arange(1, 288, 6)
    rel_u_x = float(np.linalg.norm(u_hp[:, x_cols] - u_frozen[:, x_cols]) / max(np.linalg.norm(u_frozen[:, x_cols]), 1e-12))
    rel_u_y = float(np.linalg.norm(u_hp[:, y_cols] - u_frozen[:, y_cols]) / max(np.linalg.norm(u_frozen[:, y_cols]), 1e-12))
    max_u_x = float(np.max(np.abs(u_hp[:, x_cols] - u_frozen[:, x_cols])))

    # Save BD.sum.yaml once for NREL 5-MW
    sum_dst = OUT_DIR / "sum_files" / "nrel5mw.BD.sum.yaml"
    if not sum_dst.exists():
        sum_dst.parent.mkdir(parents=True, exist_ok=True)
        src_sum = wdir / "run_driver.BD.sum.yaml"
        if src_sum.exists():
            shutil.copy2(src_sum, sum_dst)

    np.savez_compressed(
        out_npz,
        time=t_dst,
        u_hp=u_hp,
        v_native=v_nat,
        a_native=a_nat,
        root_moment=root_m,
        dt_teacher=np.array([dt_teacher]),
    )
    shutil.rmtree(wdir, ignore_errors=True)
    return {
        "split": split,
        "case_name": case_name,
        "load_source": load_source,
        "dt_teacher": dt_teacher,
        "elapsed_s": round(elapsed, 2),
        "rel_u_x": rel_u_x,
        "rel_u_y": rel_u_y,
        "max_u_x_m": max_u_x,
    }


def extract_cross_blade_native():
    """Extract native TV/TA from existing 60 cross-blade .out files AND run ES20.12E3 check on 2 representative cases."""
    summary = []
    for bid in ("iea10mw", "iea15mw", "iea22mw"):
        cdir = P3_DIR / bid / "cases"
        out_bdir = OUT_DIR / "cross_blade" / bid
        out_bdir.mkdir(parents=True, exist_ok=True)
        df_c = pd.read_csv(P3_DIR / "cross_blade_by_case.csv")
        case_names = sorted(df_c[df_c["blade_id"] == bid]["case"].unique().tolist())

        # Save one BD.sum.yaml per blade if available
        sum_candidates = list((P3_DIR / bid / "beamdyn").glob("*.BD.sum.yaml"))
        if sum_candidates:
            sum_dst = OUT_DIR / "sum_files" / f"{bid}.BD.sum.yaml"
            sum_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(sum_candidates[0], sum_dst)

        for cname in case_names:
            out_p = cdir / f"bd_{cname}" / f"{cname}.out"
            assert out_p.exists(), f"Missing {out_p}"
            t_raw, u_raw, v_raw, a_raw, root_m_raw = parse_beamdyn_full_kinematics(out_p)
            t_dst = np.linspace(0.0, 10.0, 1001)
            u_nat = resample_to_grid(t_raw, u_raw, t_dst)
            v_nat = resample_to_grid(t_raw, v_raw, t_dst)
            a_nat = resample_to_grid(t_raw, a_raw, t_dst)
            root_m = resample_to_grid(t_raw, root_m_raw, t_dst)
            np.savez_compressed(
                out_bdir / f"{cname}_native.npz",
                time=t_dst,
                u_out=u_nat,
                v_native=v_nat,
                a_native=a_nat,
                root_moment=root_m,
            )
        summary.append({"blade_id": bid, "n_test_cases_extracted": len(case_names)})
        print(f"[CROSS-BLADE] {bid}: extracted native TV/TA for {len(case_names)} test cases", flush=True)

    # Also run ES20.12E3 high-precision check on representative IEA 10-MW and IEA 15-MW cases (Fig 4b, 4f)
    rep_checks = []
    for bid, cname in [
        ("iea10mw", "iea10mw_rand_02_burst"),
        ("iea15mw", "iea15mw_rand_02_burst"),
    ]:
        bd_dir = P3_DIR / bid / "beamdyn"
        dat_p = P3_DIR / bid / "cases" / f"{cname}.dat"
        if not dat_p.exists():
            # pick first available burst or rand case
            cands = sorted((P3_DIR / bid / "cases").glob(f"{bid}_rand_*.dat"))
            dat_p = cands[0]
            cname = dat_p.stem
        wdir = OUT_DIR / "_tmp_cross_blade" / f"{bid}__{cname}"
        if wdir.exists():
            shutil.rmtree(wdir)
        wdir.mkdir(parents=True, exist_ok=True)
        for fn in (f"bd_primary_{bid}.inp", f"{bid}_blade.inp", f"bd_driver_dynamic_{bid}.inp"):
            shutil.copy2(bd_dir / fn, wdir / fn)
        pri = wdir / f"bd_primary_{bid}.inp"
        ptxt = pri.read_text(encoding="utf-8")
        pri.write_text(ptxt.replace('"ES10.3E2"', '"ES20.12E3"'), encoding="utf-8")
        drv = wdir / "run_driver.inp"
        dtxt = (wdir / f"bd_driver_dynamic_{bid}.inp").read_text(encoding="utf-8")
        dlines = []
        for ln in dtxt.splitlines():
            if "t_final" in ln:
                dlines.append("10.0         t_final              - Ending time of simulation")
            elif ln.strip() and ln.strip().split(maxsplit=1)[-1].startswith("dt"):
                dlines.append("0.002        dt                   - Time increment size")
            elif "UseTimeSeriesLoad" in ln:
                dlines.append("True         UseTimeSeriesLoad    - Use time-series multi-point load?")
            elif "TimeSeriesLoadFile" in ln:
                dlines.append('"' + str(dat_p.resolve()).replace("\\", "/") + '"   TimeSeriesLoadFile')
            else:
                dlines.append(ln)
        drv.write_text("\n".join(dlines) + "\n", encoding="utf-8")
        res = subprocess.run([str(EXE), drv.name], cwd=wdir, capture_output=True, text=True)
        assert res.returncode == 0, f"Failed {bid}/{cname}: {res.stderr[-300:]}"
        t_raw, u_raw, v_raw, a_raw, root_m_raw = parse_beamdyn_full_kinematics(wdir / "run_driver.out")
        t_dst = np.linspace(0.0, 10.0, 1001)
        u_hp = resample_to_grid(t_raw, u_raw, t_dst)
        v_hp = resample_to_grid(t_raw, v_raw, t_dst)
        a_hp = resample_to_grid(t_raw, a_raw, t_dst)
        # Save BD.sum.yaml if not saved
        sum_dst = OUT_DIR / "sum_files" / f"{bid}.BD.sum.yaml"
        if not sum_dst.exists() and (wdir / "run_driver.BD.sum.yaml").exists():
            shutil.copy2(wdir / "run_driver.BD.sum.yaml", sum_dst)
        np.savez_compressed(
            OUT_DIR / "cross_blade" / bid / f"{cname}_hp_es20.npz",
            time=t_dst, u_hp=u_hp, v_native_hp=v_hp, a_native_hp=a_hp,
        )
        # Compare ES10.3E2 native TAxr vs ES20.12E3 native TAxr vs ES20.12E3 double-diff
        old_nat = np.load(OUT_DIR / "cross_blade" / bid / f"{cname}_native.npz")
        a_nat_old = old_nat["a_native"][:, -6]
        a_nat_hp = a_hp[:, -6]
        a_diff_hp = np.gradient(np.gradient(u_hp[:, -6], 0.01, edge_order=2), 0.01, edge_order=2)
        a_diff_old = np.gradient(np.gradient(old_nat["u_out"][:, -6], 0.01, edge_order=2), 0.01, edge_order=2)
        rep_checks.append({
            "blade_id": bid,
            "case_name": cname,
            "relL2_native_ES10_vs_ES20": float(np.linalg.norm(a_nat_old - a_nat_hp) / np.linalg.norm(a_nat_hp)),
            "relL2_hpDiff_vs_nativeES20": float(np.linalg.norm(a_diff_hp - a_nat_hp) / np.linalg.norm(a_nat_hp)),
            "relL2_oldDiff_vs_nativeES20": float(np.linalg.norm(a_diff_old - a_nat_hp) / np.linalg.norm(a_nat_hp)),
            "q2p5_oldDiff": float(np.mean(np.abs(a_diff_old - 2.5 * np.round(a_diff_old / 2.5)) < 0.03)),
            "q2p5_hpDiff": float(np.mean(np.abs(a_diff_hp - 2.5 * np.round(a_diff_hp / 2.5)) < 0.03)),
            "q2p5_nativeES20": float(np.mean(np.abs(a_nat_hp - 2.5 * np.round(a_nat_hp / 2.5)) < 0.03)),
        })
        shutil.rmtree(wdir, ignore_errors=True)
        print(f"[XB ES20 CHECK] {bid}/{cname}: {rep_checks[-1]}", flush=True)

    return summary, rep_checks


def main():
    import argparse
    ap = argparse.ArgumentParser(description="High-precision (ES20.12E3) BeamDyn reference runner and native acceleration extractor.")
    ap.add_argument("--only-xb", action="store_true", help="Skip NREL 5-MW cases and run cross-blade native extraction only.")
    args_cli = ap.parse_args()
    t_start = time.perf_counter()
    if not args_cli.only_xb:
        tasks = []
        for split in ("main31", "continuation20s", "engineering9_A"):
            sp_dir = DATA_PROTO / split
            if not sp_dir.exists():
                continue
            for npz_p in sorted(sp_dir.glob("*.npz")):
                tasks.append({"split": split, "case_name": npz_p.stem, "npz_path": str(npz_p)})
        if not tasks:
            raise FileNotFoundError(
                f"No NREL 5-MW trajectory .npz inputs found under {DATA_PROTO}. "
                "Download and extract the NREL 5-MW trajectory archive or pass --only-xb."
            )
        print(f"[START] Running {len(tasks)} NREL 5-MW BeamDyn ES20.12E3 cases in parallel (6 workers)...", flush=True)

        rows = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(run_one_5mw_case, t) for t in tasks]
            for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                r = fut.result()
                rows.append(r)
                if i % 10 == 0 or i == len(tasks):
                    print(f"  completed {i}/{len(tasks)} | last={r['split']}/{r['case_name']} ({r['load_source']}) rel_u_x={r['rel_u_x']:.4e}", flush=True)

        df_5mw = pd.DataFrame(rows).sort_values(["split", "case_name"])
        df_5mw.to_csv(OUT_DIR / "nrel5mw_highprec_qc.csv", index=False)
        print("\n=== NREL 5-MW HIGH-PRECISION QC SUMMARY ===")
        for (sp, src), g in df_5mw.groupby(["split", "load_source"]):
            print(f"  {sp:16s} | {src:20s} | n={len(g):2d} | max rel_u_x={g['rel_u_x'].max():.4e} | max rel_u_y={g['rel_u_y'].max():.4e}")

    xb_sum, rep_checks = extract_cross_blade_native()
    (OUT_DIR / "cross_blade_es20_check.json").write_text(json.dumps({"summary": xb_sum, "rep_checks": rep_checks}, indent=2), encoding="utf-8")
    shutil.rmtree(OUT_DIR / "_work_5mw", ignore_errors=True)
    shutil.rmtree(OUT_DIR / "_tmp_cross_blade", ignore_errors=True)
    print(f"\n[DONE] Total elapsed: {time.perf_counter() - t_start:.1f} s", flush=True)


if __name__ == "__main__":
    main()
