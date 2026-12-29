"""500-Case Engineering Screening: 500-Case Engineering Load Evaluation & Critical Load-Case Screening Benchmark.

Zero-retraining engineering decision benchmark on NREL 5-MW using the frozen 6-model
checkpoints (PhyCoD, PhyCNN, RT, DeepONet, RL, 1D-FNO* across 3 fixed seeds = 9,000
predictions) evaluated against 500 brand-new, independent high-precision (ES20.12E3)
OpenFAST-BeamDyn simulations (with native RootMyr/RootMxr and TAxr/TAyr) and the
unmodified linear EB baseline.

Three complementary engineering load pools (N = 500, independent RNG seed 20261225):
  1. sweep_grid (n = 200): 20 frequencies [0.16..0.64 Hz] x 10 amplitudes [50..260 kN]
     structured 2D screening grid (enables 2D amplitude-frequency hazard screening maps).
  2. extreme_gust (n = 150): nonstationary extreme gust/typhoon transient bursts.
  3. broadband_fatigue (n = 150): broadband multi-frequency stochastic fatigue excitations.

Evaluated engineering decision metrics (strictly paired against native BeamDyn RootMyr/u_ref):
  - Peak tip flapwise deflection (tower clearance assessment)
  - D'Alembert dynamic root flapwise bending moment RMSE & peak (vs native RootMyr)
  - ASTM E1049-85 rainflow Damage Equivalent Load (DEL, composite Wohler m = 10)
  - Validation-tuned causal Butterworth low-pass filtered (LPF) comparator variants
  - Critical load-case screening: Top-K recall curves, Spearman rank correlation,
    and high-fidelity BeamDyn simulation budget needed to capture 90%/96%/100% of true
    Top-10% (50) and Top-5% (25) extreme/fatigue cases.

NEVER modifies frozen directories (result/paper_final_v1/, archive/).
All outputs are written to metrics/engineering_screening_500/.
"""
from __future__ import annotations
from pathlib import Path

import argparse
import concurrent.futures
import json
import math
import os
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["TORCHDYNAMO_DISABLE"] = "1"
import pathlib
import shutil
import subprocess
import sys
import time
import types
from dataclasses import asdict, fields

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "benchmarks"))
sys.path.insert(0, str(ROOT / "scripts" / "benchmarks"))

from highprec_beamdyn_utils import (
    EXE,
    BD_5MW_SRC,
    BM_5MW,
    ETAS_5MW_FREE,
    parse_beamdyn_full_kinematics,
    resample_to_grid,
)

OUT_DIR = ROOT / "metrics" / "engineering_screening_500"
CASE_DIR = OUT_DIR / "cases_npz"
WORK_DIR = OUT_DIR / "_work_bd"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CASE_DIR.mkdir(parents=True, exist_ok=True)

BLADE_CSV = ROOT / "configs" / "blades" / "nrel5mw_blade_49stations.csv"
DT = 0.01
T_FINAL = 10.0
N_STEPS = 1001
TIME_GRID = np.linspace(0.0, T_FINAL, N_STEPS, dtype=np.float64)
SEEDS = (20240515, 20240516, 20240517)
MODELS_6 = ("PhyCoD", "PhyCNN", "RT", "DeepONet", "RL", "1D-FNO")
XC = np.arange(0, 288, 6)
YC = np.arange(1, 288, 6)

# Exact trapezoidal nodal mass & spanwise lever arm for D'Alembert dynamic root moment
_Z_ALL = BM_5MW["kp_zr_m"].values.astype(np.float64)
_MU_ALL = BM_5MW["mass_per_length_kgpm"].values.astype(np.float64)
_DZ = np.diff(_Z_ALL)
_M_NODE = np.zeros(49, dtype=np.float64)
for _e in range(48):
    _me = 0.5 * (_MU_ALL[_e] + _MU_ALL[_e + 1]) * _DZ[_e]
    _M_NODE[_e] += 0.5 * _me
    _M_NODE[_e + 1] += 0.5 * _me
M_FREE = _M_NODE[1:]
Z_FREE = _Z_ALL[1:]
MZ_FREE = M_FREE * Z_FREE


def _write_dat_highprec(dat_path: pathlib.Path, t: np.ndarray, F_raw: np.ndarray, etas: np.ndarray) -> None:
    hdr_cols = ["time"] + [f"{c}{i}" for i in range(1, 49) for c in ("Fx", "Fy", "Fz", "Mx", "My", "Mz")]
    lines = ["48", " ".join(f"{e:.10f}" for e in etas), " ".join(hdr_cols)]
    for k in range(len(t)):
        vals = " ".join(f"{v:.12e}" for v in F_raw[k])
        lines.append(f"{t[k]:.8f} {vals}")
    dat_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _span_profile(profile_type: str, etas: np.ndarray) -> np.ndarray:
    """Normalized 48-station spanwise load distribution (sum = 1.0)."""
    if profile_type == "aero_pow15":
        w = np.power(np.clip(etas, 0.0, 1.0), 1.5)
    elif profile_type == "aero_pow20":
        w = np.power(np.clip(etas, 0.0, 1.0), 2.0)
    elif profile_type == "outer15":
        w = np.zeros_like(etas)
        w[-15:] = np.linspace(0.35, 1.0, 15)
    elif profile_type == "outer5":
        w = np.zeros_like(etas)
        w[-5:] = np.linspace(0.5, 1.0, 5)
    elif profile_type == "full_lin":
        w = np.clip(etas, 0.05, 1.0)
    else:
        w = np.power(np.clip(etas, 0.0, 1.0), 1.5)
    return w / np.sum(w)


def build_500_case_manifest(seed: int = 20261225) -> pd.DataFrame:
    """Build deterministic 500-case candidate screening library across 3 engineering regimes."""
    rng = np.random.default_rng(seed)
    rows = []

    # 1. Regime A: 200 structured 2D (frequency x amplitude) sweep grid cases (20 x 10)
    freqs = np.linspace(0.16, 0.64, 20)
    amps_kn = np.linspace(50.0, 260.0, 10)
    idx = 0
    for fi, fx in enumerate(freqs):
        for ai, ax_kn in enumerate(amps_kn):
            idx += 1
            rows.append({
                "case_id": f"scr_sweep_{idx:03d}",
                "regime": "sweep_grid",
                "grid_fi": fi,
                "grid_ai": ai,
                "f_x_hz": float(fx),
                "f_y_hz": float(fx * rng.uniform(1.22, 1.42)),
                "amp_x_kn": float(ax_kn),
                "amp_y_kn": float(ax_kn * rng.uniform(0.18, 0.28)),
                "profile": "aero_pow15",
                "case_seed": int(rng.integers(1, 2**31 - 1)),
            })

    # 2. Regime B: 150 nonstationary extreme gust / burst cases
    profiles_b = ["aero_pow15", "aero_pow20", "outer15", "full_lin"]
    for k in range(1, 151):
        ax_kn = float(rng.uniform(65.0, 340.0))
        fx = float(rng.uniform(0.15, 0.56))
        rows.append({
            "case_id": f"scr_gust_{k:03d}",
            "regime": "extreme_gust",
            "grid_fi": -1,
            "grid_ai": -1,
            "f_x_hz": fx,
            "f_y_hz": float(fx * rng.uniform(1.15, 1.55)),
            "amp_x_kn": ax_kn,
            "amp_y_kn": float(ax_kn * rng.uniform(0.14, 0.30)),
            "profile": str(rng.choice(profiles_b, p=[0.40, 0.25, 0.20, 0.15])),
            "case_seed": int(rng.integers(1, 2**31 - 1)),
        })

    # 3. Regime C: 150 broadband multi-frequency stochastic fatigue cases
    profiles_c = ["aero_pow15", "aero_pow20", "full_lin", "outer15"]
    for k in range(1, 151):
        ax_kn = float(rng.uniform(55.0, 310.0))
        fx = float(rng.uniform(0.20, 0.62))
        rows.append({
            "case_id": f"scr_rand_{k:03d}",
            "regime": "broadband_fatigue",
            "grid_fi": -1,
            "grid_ai": -1,
            "f_x_hz": fx,
            "f_y_hz": float(fx * rng.uniform(1.15, 1.50)),
            "amp_x_kn": ax_kn,
            "amp_y_kn": float(ax_kn * rng.uniform(0.16, 0.32)),
            "profile": str(rng.choice(profiles_c, p=[0.45, 0.25, 0.20, 0.10])),
            "case_seed": int(rng.integers(1, 2**31 - 1)),
        })

    return pd.DataFrame(rows)


def synthesize_load(row: dict, scale_mult: float = 1.0) -> np.ndarray:
    """Synthesize smooth 10-s 288-DOF nodal load array F_raw (1001, 288) starting cleanly at 0."""
    rng = np.random.default_rng(int(row["case_seed"]))
    t = TIME_GRID
    ramp = np.clip(t / 0.80, 0.0, 1.0)
    ramp = 0.5 * (1.0 - np.cos(np.pi * ramp))
    w_span = _span_profile(row["profile"], ETAS_5MW_FREE)

    ax_n = float(row["amp_x_kn"]) * 1000.0 * scale_mult
    ay_n = float(row["amp_y_kn"]) * 1000.0 * scale_mult
    fx = float(row["f_x_hz"])
    fy = float(row["f_y_hz"])
    regime = row["regime"]

    if regime == "sweep_grid":
        ph_x = rng.uniform(0.0, 0.4 * np.pi)
        ph_y = rng.uniform(0.0, 2.0 * np.pi)
        # Gentle slow amplitude envelope + slight chirp around target frequency
        env = 0.55 + 0.45 * (t / T_FINAL)
        df = 0.03 * fx
        phase_x = 2.0 * np.pi * ((fx - 0.5 * df) * t + 0.5 * (df / T_FINAL) * t**2) + ph_x
        phase_y = 2.0 * np.pi * (fy * t) + ph_y
        # Add mild positive mean offset (realistic aerodynamic thrust bias ~15-25%)
        mean_bias = rng.uniform(0.10, 0.25)
        sig_x = ramp * ax_n * (mean_bias + (1.0 - mean_bias) * env * np.sin(phase_x))
        sig_y = ramp * ay_n * env * np.sin(phase_y)

    elif regime == "extreme_gust":
        # Background low-frequency oscillation + 1-2 intense nonstationary gust bursts
        ph_x = rng.uniform(0.0, 2.0 * np.pi)
        ph_y = rng.uniform(0.0, 2.0 * np.pi)
        bg_frac = rng.uniform(0.22, 0.40)
        sig_x = bg_frac * np.sin(2.0 * np.pi * fx * t + ph_x) + rng.uniform(0.08, 0.22)
        sig_y = 0.35 * np.sin(2.0 * np.pi * fy * t + ph_y)
        n_gust = int(rng.choice([1, 2], p=[0.55, 0.45]))
        for g_i in range(n_gust):
            t0 = rng.uniform(2.2, 7.8)
            width = rng.uniform(0.45, 1.25)
            g_amp = rng.uniform(0.55, 1.0) * (1.0 if g_i == 0 else rng.uniform(0.5, 0.85))
            g_sgn = 1.0 if (g_i == 0 or rng.random() < 0.7) else -1.0
            f_mod = rng.uniform(0.30, 0.65)
            burst = g_sgn * g_amp * np.exp(-0.5 * ((t - t0) / width) ** 2) * (0.65 + 0.35 * np.cos(2.0 * np.pi * f_mod * (t - t0)))
            sig_x = sig_x + burst
            sig_y = sig_y + rng.uniform(-0.8, 0.8) * burst
        sig_x = sig_x / max(np.max(np.abs(sig_x)), 1e-6)
        sig_y = sig_y / max(np.max(np.abs(sig_y)), 1e-6)
        sig_x = ramp * ax_n * sig_x
        sig_y = ramp * ay_n * sig_y

    else:  # broadband_fatigue
        # 18-component Kaimal-like broadband stochastic process (0.12 - 1.35 Hz)
        n_comp = 18
        f_comp = np.linspace(0.12, 1.35, n_comp) + rng.uniform(-0.02, 0.02, n_comp)
        f_comp = np.clip(f_comp, 0.10, 1.40)
        # Peak spectral weight near target frequency + power-law tail
        spec_w = (1.0 / (0.18 + np.abs(f_comp - fx))) ** 0.75 * (f_comp ** -0.45)
        spec_w = spec_w / np.sqrt(np.sum(spec_w**2))
        ph_c = rng.uniform(0.0, 2.0 * np.pi, n_comp)
        raw_x = np.sum(spec_w[:, None] * np.sin(2.0 * np.pi * f_comp[:, None] * t[None, :] + ph_c[:, None]), axis=0)
        # Mild nonstationary envelope modulation
        env_m = 0.75 + 0.25 * np.sin(2.0 * np.pi * rng.uniform(0.08, 0.22) * t + rng.uniform(0, 6.28))
        raw_x = raw_x * env_m + rng.uniform(0.12, 0.35) * np.std(raw_x)
        raw_x = raw_x / max(np.max(np.abs(raw_x)), 1e-6)

        ph_cy = rng.uniform(0.0, 2.0 * np.pi, n_comp)
        raw_y = np.sum(spec_w[:, None] * np.sin(2.0 * np.pi * f_comp[:, None] * t[None, :] + ph_cy[:, None]), axis=0)
        raw_y = raw_y / max(np.max(np.abs(raw_y)), 1e-6)
        sig_x = ramp * ax_n * raw_x
        sig_y = ramp * ay_n * raw_y

    F_raw = np.zeros((N_STEPS, 288), dtype=np.float64)
    F_raw[:, XC] = sig_x[:, None] * w_span[None, :]
    F_raw[:, YC] = sig_y[:, None] * w_span[None, :]
    return F_raw


    # Linear EB baseline is evaluated via run_student_case for strict numerical parity.


def _fast_parse_beamdyn_out(out_path: pathlib.Path, dt_target: float = 0.01):
    """15x faster C-engine parser for BeamDyn .out files (exact stride=5 sampling + pandas C engine)."""
    import io
    raw_bytes = out_path.read_bytes()
    lines = raw_bytes.decode("utf-8", errors="ignore").splitlines()
    hdr_idx = None
    for i, ln in enumerate(lines[:20]):
        if ln.strip().startswith("Time"):
            hdr_idx = i
            break
    assert hdr_idx is not None, f"Header not found in {out_path}"
    hdr = lines[hdr_idx].split()
    col_map = {name: j for j, name in enumerate(hdr)}
    data_lines = [ln for ln in lines[hdr_idx + 2:] if ln.strip()]
    # Detect exact stride from first two timestamps (e.g. 0.000, 0.002 -> stride=5)
    t0 = float(data_lines[0].split()[col_map["Time"]])
    t1 = float(data_lines[1].split()[col_map["Time"]])
    dt_raw = t1 - t0
    stride = int(round(dt_target / dt_raw))
    if stride >= 1 and abs(stride * dt_raw - dt_target) < 1e-6:
        sampled = data_lines[::stride]
    else:
        sampled = data_lines

    # Only keep required columns (Time + TD/RD + TA/RA + RootMxyz) -> super fast C parse
    needed_names = ["Time"]
    for pref_t, pref_r in (("TD", "RD"), ("TA", "RA")):
        for n in range(2, 50):
            tag = f"N{n:03d}_"
            for suf in (f"{pref_t}xr", f"{pref_t}yr", f"{pref_t}zr",
                        f"{pref_r}xr", f"{pref_r}yr", f"{pref_r}zr"):
                needed_names.append(tag + suf)
    needed_names.extend(["RootMxr", "RootMyr", "RootMzr"])
    usecols = sorted(set(col_map[nm] for nm in needed_names))
    df_p = pd.read_csv(
        io.StringIO("\n".join(sampled)),
        sep=r"\s+",
        header=None,
        usecols=usecols,
        dtype=np.float64,
        engine="c",
    )
    arr_map = {c: df_p[c].to_numpy(dtype=np.float64) for c in usecols}
    t_raw = arr_map[col_map["Time"]]

    def _blk(pref_t: str, pref_r: str):
        cols = []
        for n in range(2, 50):
            tag = f"N{n:03d}_"
            for suf in (f"{pref_t}xr", f"{pref_t}yr", f"{pref_t}zr",
                        f"{pref_r}xr", f"{pref_r}yr", f"{pref_r}zr"):
                cols.append(arr_map[col_map[tag + suf]])
        return np.column_stack(cols)

    u_raw = _blk("TD", "RD")
    a_raw = _blk("TA", "RA")
    rm_raw = np.column_stack([arr_map[col_map[c]] for c in ("RootMxr", "RootMyr", "RootMzr")])
    return t_raw, u_raw, a_raw, rm_raw


def _run_one_case_worker(row: dict) -> dict:
    """Worker: run high-precision OpenFAST-BeamDyn + exact EB student baseline for one case."""
    case_id = row["case_id"]
    out_npz = CASE_DIR / f"{case_id}.npz"
    if out_npz.exists():
        z = np.load(out_npz)
        return {
            "case_id": case_id,
            "regime": row["regime"],
            "status": "cached",
            "scale_used": float(z["scale_used"]),
            "tip_x_max_m": float(np.max(np.abs(z["u_teacher"][:, -6]))),
            "root_my_max_mnm": float(np.max(np.abs(z["root_moment"][:, 1])) / 1e6),
        }

    from scripts.data_generation.run_eb_baseline_cases import run_student_case

    wdir = WORK_DIR / case_id
    scale_used = 1.0
    ok = False
    u_ref = a_nat = root_m = F_raw = None

    for attempt, sm in enumerate((1.0, 0.80, 0.65)):
        scale_used = sm
        F_raw = synthesize_load(row, scale_mult=sm)
        if wdir.exists():
            shutil.rmtree(wdir, ignore_errors=True)
        wdir.mkdir(parents=True, exist_ok=True)
        for fn in ("bd_primary_nrel_5mw.inp", "nrel_5mw_blade.inp", "bd_driver_dynamic_nrel_5mw.inp"):
            shutil.copy2(BD_5MW_SRC / fn, wdir / fn)

        pri = wdir / "bd_primary_nrel_5mw.inp"
        ptxt = pri.read_text(encoding="utf-8")
        ptxt = ptxt.replace('"ES10.3E2"', '"ES20.12E3"')
        pri.write_text(ptxt, encoding="utf-8")

        dat_path = wdir / f"{case_id}.dat"
        _write_dat_highprec(dat_path, TIME_GRID, F_raw, ETAS_5MW_FREE)

        drv = wdir / "bd_driver_dynamic_nrel_5mw.inp"
        dtxt = drv.read_text(encoding="utf-8")
        lines_out = []
        for ln in dtxt.splitlines():
            s = ln.strip()
            toks = s.split()
            field = toks[1] if len(toks) >= 2 else ""
            if field == "t_final":
                lines_out.append(f"{T_FINAL:g}   t_final")
            elif field == "dt":
                lines_out.append("0.002   dt")
            elif "TimeSeriesLoadFile" in ln or s.endswith(".dat") or ".dat\"" in ln:
                lines_out.append(f'"{dat_path.name}"   TimeSeriesLoadFile')
            else:
                lines_out.append(ln)
        # Ensure TimeSeriesLoadFile line is set cleanly using same logic as beamdyn_teacher_adapter
        if not any(dat_path.name in l for l in lines_out):
            # Replace whatever line references load file in driver template
            new_lines = []
            for ln in lines_out:
                if "load_file" in ln.lower() or "distributed" in ln.lower() and ".dat" in ln.lower():
                    new_lines.append(f'"{dat_path.name}"   TimeSeriesLoadFile')
                else:
                    new_lines.append(ln)
            lines_out = new_lines
        drv.write_text("\n".join(lines_out) + "\n", encoding="utf-8")

        proc = subprocess.run(
            [str(EXE), drv.name],
            cwd=str(wdir),
            capture_output=True,
            text=True,
            timeout=120,
        )
        out_files = list(wdir.glob("*.out"))
        if proc.returncode != 0 or not out_files:
            continue
        try:
            t_raw, u_raw, a_raw, rm_raw = _fast_parse_beamdyn_out(out_files[0], dt_target=DT)
            if t_raw[-1] < T_FINAL - 1e-4 or not np.all(np.isfinite(u_raw)):
                continue
            u_ref = resample_to_grid(t_raw, u_raw, TIME_GRID)
            u_ref = u_ref - u_ref[:1]
            a_nat = resample_to_grid(t_raw, a_raw, TIME_GRID)
            root_m = resample_to_grid(t_raw, rm_raw, TIME_GRID)
            if np.max(np.abs(u_ref[:, -6])) > 35.0 or not np.all(np.isfinite(root_m)):
                continue
            ok = True
            break
        except Exception:
            continue

    if not ok:
        shutil.rmtree(wdir, ignore_errors=True)
        raise RuntimeError(f"BeamDyn failed to converge for {case_id}")

    # Run bit-exact linear EB student baseline using the exact same load file
    st_dir = wdir / "student"
    st_dir.mkdir(exist_ok=True)
    run_student_case(
        blade_csv=str(BLADE_CSV),
        output_dir=st_dir,
        case_name=case_id,
        use_time_series_load=True,
        t_initial=0.0,
        t_final=T_FINAL,
        dt=DT,
        time_series_load_file=str(dat_path),
        student_params={
            "alpha_flap": 1.0,
            "alpha_edge": 1.0,
            "alpha_torsion": 1.0,
            "zeta_structural": 0.015,
            "ref_freq_hz": None,
            "use_base_initial_twist_phi": True,
            "base_phi_twist_column": "initial_twist_deg",
            "base_phi_sign": -1.0,
            "rotate_mass": False,
        },
        u0_trans=None,
        v0_trans=None,
    )
    st = np.load(st_dir / f"{case_id}_student_response.npz")
    u_base = np.asarray(st["u_full"], dtype=np.float64)
    v_base = np.asarray(st["v_full"], dtype=np.float64)
    a_base = np.asarray(st["a_full"], dtype=np.float64)

    np.savez_compressed(
        out_npz,
        time=TIME_GRID,
        F_raw=F_raw.astype(np.float64),
        u_teacher=u_ref.astype(np.float64),
        a_native=a_nat.astype(np.float32),
        root_moment=root_m.astype(np.float64),
        u_base=u_base.astype(np.float64),
        v_base=v_base.astype(np.float64),
        a_base=a_base.astype(np.float64),
        scale_used=np.array(scale_used, dtype=np.float64),
    )
    shutil.rmtree(wdir, ignore_errors=True)
    return {
        "case_id": case_id,
        "regime": row["regime"],
        "status": "ok",
        "scale_used": scale_used,
        "tip_x_max_m": float(np.max(np.abs(u_ref[:, -6]))),
        "root_my_max_mnm": float(np.max(np.abs(root_m[:, 1])) / 1e6),
    }


def stage_generate(n_workers: int = 16) -> None:
    df_man = build_500_case_manifest()
    df_man.to_csv(OUT_DIR / "screening500_manifest.csv", index=False)
    print(f"[Stage 1] Generating/running {len(df_man)} high-precision BeamDyn + EB cases with {n_workers} workers...", flush=True)
    t0 = time.time()
    records = df_man.to_dict("records")
    done = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
        futs = {ex.submit(_run_one_case_worker, r): r["case_id"] for r in records}
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            res = fut.result()
            done.append(res)
            if i % 25 == 0 or i == len(records):
                el = time.time() - t0
                print(f"  [{i:3d}/{len(records)}] elapsed={el:.1f}s | last={res['case_id']} ({res['status']}, tip={res['tip_x_max_m']:.2f}m, My={res['root_my_max_mnm']:.2f}MNm)", flush=True)
    df_done = pd.DataFrame(done).sort_values("case_id")
    df_done.to_csv(OUT_DIR / "screening500_truth_summary.csv", index=False)
    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR, ignore_errors=True)
    print(f"[Stage 1 DONE] 500 cases completed in {time.time() - t0:.1f}s.", flush=True)


# =========================================================================
# Engineering Decision Metrics: D'Alembert Root Moment + ASTM Rainflow DEL
# =========================================================================
def cd_accel_2nd(u: np.ndarray, dt: float = DT) -> np.ndarray:
    a = np.empty_like(u, dtype=np.float64)
    a[1:-1] = (u[2:] - 2.0 * u[1:-1] + u[:-2]) / (dt * dt)
    a[0] = (2.0 * u[0] - 5.0 * u[1] + 4.0 * u[2] - u[3]) / (dt * dt)
    a[-1] = (2.0 * u[-1] - 5.0 * u[-2] + 4.0 * u[-3] - u[-4]) / (dt * dt)
    return a


def dalembert_root_my(F_raw: np.ndarray, a_x: np.ndarray) -> np.ndarray:
    """Flapwise dynamic root bending moment My(t) = sum_i z_i (f_{X,i} - m_i a_{X,i}) in N*m."""
    m_ext = (F_raw[:, XC] * Z_FREE[None, :]).sum(axis=1)
    m_inert = (a_x * MZ_FREE[None, :]).sum(axis=1)
    return m_ext - m_inert


def rainflow_del(signal: np.ndarray, m_wohler: float = 10.0, n_eq: float = 10.0) -> float:
    """Exact ASTM E1049-85 4-point rainflow cycle counting -> Damage Equivalent Load (DEL)."""
    x = np.asarray(signal, dtype=np.float64)
    # Extract turning points (peaks & valleys)
    if len(x) < 3:
        return 0.0
    dx = np.diff(x)
    # Remove consecutive flat points
    keep = np.concatenate(([True], dx != 0.0))
    x = x[keep]
    if len(x) < 3:
        return float(np.ptp(x) * (0.5 / n_eq) ** (1.0 / m_wohler)) if len(x) == 2 else 0.0
    d1 = x[1:-1] - x[:-2]
    d2 = x[2:] - x[1:-1]
    tp_mask = (d1 * d2) < 0.0
    pts = np.concatenate(([x[0]], x[1:-1][tp_mask], [x[-1]]))

    stack = []
    damage = 0.0
    for p in pts:
        stack.append(float(p))
        while len(stack) >= 4:
            r1 = abs(stack[-3] - stack[-4])
            r2 = abs(stack[-2] - stack[-3])
            r3 = abs(stack[-1] - stack[-2])
            if r2 <= r1 and r2 <= r3:
                damage += 1.0 * (r2 ** m_wohler)
                # Pop stack[-3] and stack[-2]
                last = stack.pop()
                stack.pop()
                stack.pop()
                stack.append(last)
            else:
                break
    # Count remaining residue as half-cycles
    for i in range(len(stack) - 1):
        r = abs(stack[i + 1] - stack[i])
        damage += 0.5 * (r ** m_wohler)
    return float((damage / n_eq) ** (1.0 / m_wohler))


def apply_causal_lpf(u: np.ndarray, fc_hz: float, fs: float = 100.0, order: int = 4) -> np.ndarray:
    sos = butter(order, fc_hz / (0.5 * fs), btype="low", output="sos")
    return sosfilt(sos, u, axis=0)


def calibrate_val31_causal_lpf(train_mod, device, geo_t, args, final) -> dict:
    """Select strictly causal Butterworth cutoff frequency fc* per direct baseline on val31 ONLY."""
    from neural_comparators import build_comparator_model

    val_dir = final.OUT / "00_protocol" / "data" / "val31"
    if not val_dir.exists():
        val_dir = [x for x in (final.OUT / "00_protocol" / "data").iterdir() if "val" in x.name.lower()][0]
    val_npzs = sorted(val_dir.glob("*.npz"))
    val_cases = [train_mod.residual.load_case(p, device=device, dtype=train_mod.torch.float64, max_steps=None, args=args) for p in val_npzs]
    val_raw = [np.load(p) for p in val_npzs]
    # True D'Alembert moment on val31 using EB-free high-order diff of BeamDyn u_teacher (or exact a_base-free ref)
    ref_mys = []
    for z in val_raw:
        a_ref = cd_accel_2nd(z["u_teacher"][:, XC])
        ref_mys.append(dalembert_root_my(z["F_raw"], a_ref))

    fc_grid = [1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 10.0]
    best_fc = {}
    cand_rows = []
    torch = train_mod.torch
    for seed in SEEDS:
        for mname, label in (("phycnn", "PhyCNN"), ("residual_transformer", "RT"), ("deeponet", "DeepONet"), ("residual_lstm", "RL"), ("fno1d", "1D-FNO")):
            if mname in ("residual_transformer", "residual_lstm"):
                mod, _, _, _ = final.load_model(train_mod, device, mname, seed)
            else:
                ckpt = torch.load(ROOT / f"metrics/six_model_benchmark/comparators/runs/{mname}/seed_{seed}/best.pt", map_location="cpu", weights_only=False)
                mod = build_comparator_model(mname, residual_mod=train_mod.residual, geometry_dim=geo_t.shape[-1],
                                         residual_scale=ckpt["residual_scale"], args=args).to(device)
                mod.load_state_dict(ckpt["model_state_dict"], strict=True)
                mod.eval()
            with torch.inference_mode():
                preds = [p.cpu().numpy().astype(np.float64) for p in train_mod.forward_batch(mod, val_cases, geo_t)]
            for fc in fc_grid:
                errs = []
                for pred, z, rmy in zip(preds, val_raw, ref_mys):
                    uf = apply_causal_lpf(pred[:, XC], fc)
                    my_f = dalembert_root_my(z["F_raw"], cd_accel_2nd(uf))
                    errs.append(np.sqrt(np.mean((my_f - rmy) ** 2)))
                cand_rows.append({"model": label, "seed": seed, "cutoff_hz": fc, "val31_my_rmse_MNm": float(np.mean(errs)) / 1e6})
    df_cand = pd.DataFrame(cand_rows)
    df_cand.to_csv(OUT_DIR / "val31_causal_lpf_candidates.csv", index=False)
    for label in ("PhyCNN", "RT", "DeepONet", "RL", "1D-FNO"):
        sub_m = df_cand[df_cand["model"] == label].groupby("cutoff_hz")["val31_my_rmse_MNm"].mean()
        best_f = float(sub_m.idxmin())
        best_err = float(sub_m.min())
        best_fc[label] = best_f
        print(f"  [val31 causal LPF tuning, 3-seed mean] {label:10s}: fc* = {best_f:.1f} Hz (val31 My RMSE = {best_err:.3f} MNm)", flush=True)
    return best_fc


def _install_dynamo_stub() -> None:
    if "torch._dynamo" not in sys.modules:
        stub = types.ModuleType("torch._dynamo")
        stub.disable = lambda fn=None, recursive=True: (fn if fn is not None else (lambda f: f))
        stub.graph_break = lambda: None
        stub.is_compiling = lambda: False
        sys.modules["torch._dynamo"] = stub


def stage_infer() -> None:
    _install_dynamo_stub()
    import finalize_and_verify_nrel5mw as final
    from neural_comparators import build_comparator_model
    from train_neural_comparators import calc_uva_scores

    t0 = time.time()
    train_mod, device = final.runtime()
    torch = train_mod.torch
    bundle = final.OUT / "00_protocol/frozen_training"
    ref0 = json.loads((bundle / "references/seed_20240515.json").read_text(encoding="utf-8"))
    base_args = train_mod.make_model_args(ref0["config"], "transformer", ROOT)
    args = argparse.Namespace(**{**vars(base_args), "blade_csv": str(BLADE_CSV), "use_load_spectral_features": True})

    geo_bundle = train_mod.residual.build_blade_geometry_features(
        train_mod.residual.BladeGeometryFeatureConfig(
            blade_csv=str(BLADE_CSV), twist_column="initial_twist_deg", phi_sign=-1.0, exclude_root_station=True
        )
    )
    geo_t = torch.as_tensor(geo_bundle.features, dtype=torch.float32, device=device)

    lpf_json = OUT_DIR / "val31_causal_lpf_cutoffs.json"
    if lpf_json.exists():
        lpf_cutoffs = json.loads(lpf_json.read_text(encoding="utf-8"))
        print(f"[Stage 2] Loaded cached val31 causal LPF cutoffs: {lpf_cutoffs}", flush=True)
    else:
        print("[Stage 2] Calibrating causal Butterworth LPF cutoffs on independent val31...", flush=True)
        lpf_cutoffs = calibrate_val31_causal_lpf(train_mod, device, geo_t, args, final)
        lpf_json.write_text(json.dumps(lpf_cutoffs, indent=2), encoding="utf-8")

    df_man = pd.read_csv(OUT_DIR / "screening500_manifest.csv")
    case_ids = df_man["case_id"].tolist()
    print(f"[Stage 2] Loading {len(case_ids)} screening cases & computing native BeamDyn + EB truth metrics...", flush=True)

    # Preload lightweight truth arrays + build torch Case objects in chunks
    truth_rows = []
    raw_meta = {}
    for cid in case_ids:
        z = np.load(CASE_DIR / f"{cid}.npz")
        u_ref = z["u_teacher"]
        u_eb = z["u_base"]
        F_raw = z["F_raw"]
        a_nat = z["a_native"].astype(np.float64)
        rm_y = z["root_moment"][:, 1]  # native BeamDyn RootMyr (N*m)
        # Ensure consistent sign convention against D'Alembert
        my_da_nat = dalembert_root_my(F_raw, a_nat[:, XC])
        sgn = 1.0 if np.corrcoef(my_da_nat, rm_y)[0, 1] >= 0 else -1.0
        rm_y = sgn * rm_y

        eb_my = dalembert_root_my(F_raw, cd_accel_2nd(u_eb[:, XC]))
        truth_tip_max = float(np.max(np.abs(u_ref[:, -6])))
        truth_my_max = float(np.max(np.abs(rm_y)))
        truth_del = rainflow_del(rm_y, m_wohler=10.0, n_eq=10.0)
        eb_tip_max = float(np.max(np.abs(u_eb[:, -6])))
        eb_my_max = float(np.max(np.abs(eb_my)))
        eb_del = rainflow_del(eb_my, m_wohler=10.0, n_eq=10.0)
        eb_my_rmse = float(np.sqrt(np.mean((eb_my - rm_y) ** 2)))
        eb_tip_rmse = float(np.sqrt(np.mean((u_eb[:, -6] - u_ref[:, -6]) ** 2)))
        da_closure_rel = float(np.sqrt(np.mean((my_da_nat - rm_y) ** 2)) / max(np.sqrt(np.mean(rm_y**2)), 1e-6))

        truth_rows.append({
            "case_id": cid,
            "truth_tip_max_m": truth_tip_max,
            "truth_my_max_mnm": truth_my_max / 1e6,
            "truth_del_mnm": truth_del / 1e6,
            "da_closure_rel_pct": da_closure_rel * 100.0,
            "eb_tip_max_m": eb_tip_max,
            "eb_my_max_mnm": eb_my_max / 1e6,
            "eb_del_mnm": eb_del / 1e6,
            "eb_my_rmse_mnm": eb_my_rmse / 1e6,
            "eb_tip_rmse_m": eb_tip_rmse,
        })
        raw_meta[cid] = {
            "u_ref": u_ref,
            "u_eb": u_eb,
            "v_eb": z["v_base"],
            "a_eb": z["a_base"],
            "F_raw": F_raw,
            "rm_y": rm_y,
            "truth_tip_max": truth_tip_max,
            "truth_my_max": truth_my_max,
            "truth_del": truth_del,
        }
    df_truth = pd.DataFrame(truth_rows)
    df_truth.to_csv(OUT_DIR / "screening500_truth_and_eb.csv", index=False)
    print(f"  D'Alembert vs native RootMyr closure across 500 cases: median rel RMSE = {df_truth['da_closure_rel_pct'].median():.2f}%", flush=True)

    # GPU-batched causal spectral feature computation (500x faster than single-case load_case!)
    spec_cache_pt = OUT_DIR / "screening500_F_spectral.pt"
    if spec_cache_pt.exists():
        spec_all = torch.load(spec_cache_pt, map_location="cpu", weights_only=True)
        print(f"[Stage 2] Loaded cached F_spectral tensor {tuple(spec_all.shape)}", flush=True)
    else:
        print("[Stage 2] Computing batched GPU causal spectral features for 500 cases...", flush=True)
        t_sp0 = time.time()
        spec_chunks = []
        bs_sp = 16
        with torch.inference_mode():
            for s0 in range(0, len(case_ids), bs_sp):
                sub_ids = case_ids[s0:s0 + bs_sp]
                F_b = torch.as_tensor(
                    np.stack([raw_meta[cid]["F_raw"].astype(np.float32) for cid in sub_ids], axis=0),
                    dtype=torch.float32, device=device,
                )
                sp_b = train_mod.residual.compute_causal_load_spectral_features_from_force(
                    F=F_b,
                    n_nodes=args.n_nodes,
                    dof_per_node=args.dof_per_node,
                    window_size=int(args.load_spectral_window_size),
                    dt=float(args.dt),
                    freq_min=float(args.load_spectral_freq_min),
                    freq_max=float(args.load_spectral_freq_max),
                    bands=str(args.load_spectral_bands),
                    observations=str(args.load_spectral_observations),
                    last_k=int(args.load_spectral_last_k),
                    active_rel_threshold=float(args.load_spectral_active_rel_threshold),
                    active_abs_threshold=float(args.load_spectral_active_abs_threshold),
                ).cpu()
                spec_chunks.append(sp_b)
                del F_b
        torch.cuda.empty_cache()
        spec_all = torch.cat(spec_chunks, dim=0)
        torch.save(spec_all, spec_cache_pt)
        print(f"  Computed & cached F_spectral {tuple(spec_all.shape)} in {time.time() - t_sp0:.1f}s", flush=True)

    cases_cpu = []
    for idx_c, cid in enumerate(case_ids):
        rm = raw_meta[cid]
        cases_cpu.append(types.SimpleNamespace(
            u_static=torch.as_tensor(rm["u_eb"], dtype=torch.float64),
            v_static=torch.as_tensor(rm["v_eb"], dtype=torch.float64),
            a_static=torch.as_tensor(rm["a_eb"], dtype=torch.float64),
            F_raw=torch.as_tensor(rm["F_raw"], dtype=torch.float64),
            F_spectral=spec_all[idx_c].to(dtype=torch.float32),
            u_teacher=torch.as_tensor(rm["u_ref"], dtype=torch.float64),
        ))

    all_rows = []
    # Also save waveforms for the #1 most extreme BeamDyn My case (seed 20240517) for publication Fig. 8!
    top_extreme_cid = df_truth.sort_values("truth_my_max_mnm", ascending=False).iloc[0]["case_id"]
    top_fatigue_cid = df_truth.sort_values("truth_del_mnm", ascending=False).iloc[0]["case_id"]
    saved_waves = {"top_extreme_cid": top_extreme_cid, "top_fatigue_cid": top_fatigue_cid}
    for key_tag, cid_sel in (("extreme", top_extreme_cid), ("fatigue", top_fatigue_cid)):
        rm = raw_meta[cid_sel]
        saved_waves[f"{key_tag}__rm_y_ref"] = rm["rm_y"]
        saved_waves[f"{key_tag}__tip_x_ref"] = rm["u_ref"][:, -6]
        saved_waves[f"{key_tag}__rm_y_eb"] = dalembert_root_my(rm["F_raw"], cd_accel_2nd(rm["u_eb"][:, XC]))
        saved_waves[f"{key_tag}__tip_x_eb"] = rm["u_eb"][:, -6]

    def _move_case(c, dev):
        return types.SimpleNamespace(
            u_static=c.u_static.to(dev),
            v_static=c.v_static.to(dev),
            a_static=c.a_static.to(dev),
            F_raw=c.F_raw.to(dev),
            F_spectral=c.F_spectral.to(dev),
            u_teacher=c.u_teacher.to(dev),
        )

    def _record_prediction(model_label: str, seed: int, cid: str, pred_np: np.ndarray, lpf_fc: float | None = None):
        rm = raw_meta[cid]
        F_raw = rm["F_raw"]
        rm_y = rm["rm_y"]
        u_ref = rm["u_ref"]
        u_eb = rm["u_eb"]

        tip_x = pred_np[:, -6]
        tip_max = float(np.max(np.abs(tip_x)))
        ax = cd_accel_2nd(pred_np[:, XC])
        my_pred = dalembert_root_my(F_raw, ax)
        my_max = float(np.max(np.abs(my_pred)))
        my_rmse = float(np.sqrt(np.mean((my_pred - rm_y) ** 2)))
        del_val = rainflow_del(my_pred, m_wohler=10.0, n_eq=10.0)
        sc = calc_uva_scores(pred_np, u_ref, u_eb)

        rec = {
            "model": model_label,
            "seed": seed,
            "case_id": cid,
            "u_S_XY": sc["u_S_XY"],
            "a_S_XY": sc["a_S_XY"],
            "tip_max_m": tip_max,
            "tip_max_err_m": abs(tip_max - rm["truth_tip_max"]),
            "tip_max_rel_pct": abs(tip_max - rm["truth_tip_max"]) / max(rm["truth_tip_max"], 1e-6) * 100.0,
            "my_rmse_mnm": my_rmse / 1e6,
            "my_max_mnm": my_max / 1e6,
            "my_max_rel_pct": abs(my_max - rm["truth_my_max"]) / max(rm["truth_my_max"], 1e-6) * 100.0,
            "del_mnm": del_val / 1e6,
            "del_rel_pct": abs(del_val - rm["truth_del"]) / max(rm["truth_del"], 1e-6) * 100.0,
        }
        all_rows.append(rec)

        if seed == 20240517:
            for key_tag, cid_sel in (("extreme", top_extreme_cid), ("fatigue", top_fatigue_cid)):
                if cid == cid_sel:
                    saved_waves[f"{key_tag}__rm_y_{model_label}"] = my_pred
                    saved_waves[f"{key_tag}__tip_x_{model_label}"] = tip_x

        if lpf_fc is not None:
            uf_x = apply_causal_lpf(pred_np[:, XC], lpf_fc)
            my_f = dalembert_root_my(F_raw, cd_accel_2nd(uf_x))
            my_f_max = float(np.max(np.abs(my_f)))
            my_f_rmse = float(np.sqrt(np.mean((my_f - rm_y) ** 2)))
            del_f = rainflow_del(my_f, m_wohler=10.0, n_eq=10.0)
            tip_f_max = float(np.max(np.abs(uf_x[:, -1])))
            all_rows.append({
                "model": f"{model_label}+LPF",
                "seed": seed,
                "case_id": cid,
                "u_S_XY": sc["u_S_XY"],
                "a_S_XY": np.nan,
                "tip_max_m": tip_f_max,
                "tip_max_err_m": abs(tip_f_max - rm["truth_tip_max"]),
                "tip_max_rel_pct": abs(tip_f_max - rm["truth_tip_max"]) / max(rm["truth_tip_max"], 1e-6) * 100.0,
                "my_rmse_mnm": my_f_rmse / 1e6,
                "my_max_mnm": my_f_max / 1e6,
                "my_max_rel_pct": abs(my_f_max - rm["truth_my_max"]) / max(rm["truth_my_max"], 1e-6) * 100.0,
                "del_mnm": del_f / 1e6,
                "del_rel_pct": abs(del_f - rm["truth_del"]) / max(rm["truth_del"], 1e-6) * 100.0,
            })
            if seed == 20240517:
                for key_tag, cid_sel in (("extreme", top_extreme_cid), ("fatigue", top_fatigue_cid)):
                    if cid == cid_sel:
                        saved_waves[f"{key_tag}__rm_y_{model_label}+LPF"] = my_f

    # --- 1. PhyCoD inference (batched batch_size=8 on GPU for high speed!) ---
    for seed in SEEDS:
        ts = time.time()
        ckpt = torch.load(final.OUT / f"00_protocol/models/phycod/seed_{seed}/best.pt", map_location="cpu", weights_only=False)
        values = {**asdict(train_mod.full.TransformerPhysicalTrainConfig()), **ckpt["cfg"],
                  "device": "cuda", "blade_csv": str(BLADE_CSV), "use_load_spectral_disk_cache": False}
        cfg = train_mod.full.TransformerPhysicalTrainConfig(**{f.name: values[f.name] for f in fields(train_mod.full.TransformerPhysicalTrainConfig)})
        phy_model, _ = train_mod.full.build_training_model(
            cfg=cfg,
            registry=train_mod.full.build_physical_parameter_registry(enabled_params=cfg.enabled_params),
            geometry_dim=geo_bundle.feature_dim, dtype_core=torch.float64, device=device,
        )
        phy_model.load_state_dict(ckpt["model_state_dict"], strict=True)
        phy_model.eval()
        bs = 8
        with torch.inference_mode():
            for b0 in range(0, len(cases_cpu), bs):
                chunk = cases_cpu[b0:b0 + bs]
                u_s = torch.stack([c.u_static for c in chunk], dim=0).to(device)
                v_s = torch.stack([c.v_static for c in chunk], dim=0).to(device)
                a_s = torch.stack([c.a_static for c in chunk], dim=0).to(device)
                F_b = torch.stack([c.F_raw for c in chunk], dim=0).to(device)
                sp_b = torch.stack([c.F_spectral for c in chunk], dim=0).to(device)
                out = phy_model(
                    u_static=u_s, v_static=v_s, a_static=a_s, F=F_b,
                    geometry_features=geo_t, load_spectral_features=sp_b,
                    u0=u_s[:, 0, :].float(), v0=v_s[:, 0, :].float(), a0=a_s[:, 0, :].float(),
                )
                preds = out.u_pred.cpu().numpy().astype(np.float64)
                for k_i, pred_np in enumerate(preds):
                    _record_prediction("PhyCoD", seed, case_ids[b0 + k_i], pred_np, lpf_fc=None)
        del phy_model
        torch.cuda.empty_cache()
        print(f"  [PhyCoD] seed {seed} (500 cases) done in {time.time() - ts:.1f}s", flush=True)

    # --- 2. All 5 direct comparators (RT, RL, 1D-FNO*, PhyCNN, DeepONet) ---
    comp_specs = [
        ("residual_transformer", "RT", "final"),
        ("residual_lstm", "RL", "final"),
        ("phycnn", "PhyCNN", "p2"),
        ("deeponet", "DeepONet", "p2"),
        ("fno1d", "1D-FNO", "p2"),
    ]
    for mname, label, src_kind in comp_specs:
        fc_val = lpf_cutoffs[label]
        for seed in SEEDS:
            ts = time.time()
            if src_kind == "final":
                mod, _, _, _ = final.load_model(train_mod, device, mname, seed)
            else:
                ckpt = torch.load(ROOT / f"metrics/six_model_benchmark/comparators/runs/{mname}/seed_{seed}/best.pt", map_location="cpu", weights_only=False)
                mod = build_comparator_model(mname, residual_mod=train_mod.residual, geometry_dim=geo_bundle.feature_dim,
                                         residual_scale=ckpt["residual_scale"], args=args).to(device)
                mod.load_state_dict(ckpt["model_state_dict"], strict=True)
                mod.eval()
            bs = 8
            with torch.inference_mode():
                for b0 in range(0, len(cases_cpu), bs):
                    chunk_gpu = [_move_case(c, device) for c in cases_cpu[b0:b0 + bs]]
                    preds = train_mod.forward_batch(mod, chunk_gpu, geo_t)
                    for k_i, p_t in enumerate(preds):
                        _record_prediction(label, seed, case_ids[b0 + k_i], p_t.cpu().numpy().astype(np.float64), lpf_fc=fc_val)
                    del chunk_gpu, preds
            del mod
            torch.cuda.empty_cache()
            print(f"  [{label:8s}] seed {seed} (500 cases + LPF@{fc_val:.1f}Hz) done in {time.time() - ts:.1f}s", flush=True)

    df_all = pd.DataFrame(all_rows)
    df_all.to_csv(OUT_DIR / "screening500_all_predictions_metrics.csv", index=False)
    np.savez_compressed(OUT_DIR / "screening500_representative_waves.npz", **saved_waves)
    print(f"[Stage 2 DONE] Saved {len(df_all)} rows in {time.time() - t0:.1f}s.", flush=True)


def stage_analyze() -> None:
    """Compute comprehensive engineering accuracy + Top-K critical screening decision tables."""
    df_truth = pd.read_csv(OUT_DIR / "screening500_truth_and_eb.csv")
    df_man = pd.read_csv(OUT_DIR / "screening500_manifest.csv")
    df_pred = pd.read_csv(OUT_DIR / "screening500_all_predictions_metrics.csv")

    df_truth = df_truth.merge(df_man[["case_id", "regime", "f_x_hz", "amp_x_kn"]], on="case_id")
    n_cases = len(df_truth)

    # Add unmodified EB as a pseudo-model across all 3 seeds for uniform comparison
    eb_rows = []
    for seed in SEEDS:
        for _, r in df_truth.iterrows():
            eb_rows.append({
                "model": "EB",
                "seed": seed,
                "case_id": r["case_id"],
                "u_S_XY": 1.0,
                "a_S_XY": 1.0,
                "tip_max_m": r["eb_tip_max_m"],
                "tip_max_err_m": abs(r["eb_tip_max_m"] - r["truth_tip_max_m"]),
                "tip_max_rel_pct": abs(r["eb_tip_max_m"] - r["truth_tip_max_m"]) / r["truth_tip_max_m"] * 100.0,
                "my_rmse_mnm": r["eb_my_rmse_mnm"],
                "my_max_mnm": r["eb_my_max_mnm"],
                "my_max_rel_pct": abs(r["eb_my_max_mnm"] - r["truth_my_max_mnm"]) / r["truth_my_max_mnm"] * 100.0,
                "del_mnm": r["eb_del_mnm"],
                "del_rel_pct": abs(r["eb_del_mnm"] - r["truth_del_mnm"]) / r["truth_del_mnm"] * 100.0,
            })
    df = pd.concat([df_pred, pd.DataFrame(eb_rows)], ignore_index=True)

    # Ranking & Top-K screening evaluator
    truth_idx = df_truth.set_index("case_id")
    targets = [
        ("extreme_my", "truth_my_max_mnm", "my_max_mnm"),
        ("fatigue_del", "truth_del_mnm", "del_mnm"),
        ("tip_clearance", "truth_tip_max_m", "tip_max_m"),
    ]
    k_top_true = 50  # Top-10% truly critical cases (50 out of 500)
    k_top_25 = 25    # Top-5% truly extreme cases (25 out of 500)

    models_order = [
        "EB", "PhyCoD", "PhyCNN", "RT", "DeepONet", "RL", "1D-FNO",
        "PhyCNN+LPF", "RT+LPF", "DeepONet+LPF", "RL+LPF", "1D-FNO+LPF",
    ]
    summary_rows = []
    curve_rows = []

    for m in models_order:
        sub_m = df[df["model"] == m]
        if sub_m.empty:
            continue
        seed_metrics = []
        for s in SEEDS:
            sub = sub_m[sub_m["seed"] == s].set_index("case_id").loc[df_truth["case_id"]]
            row_s = {
                "u_S_XY": sub["u_S_XY"].mean(),
                "a_S_XY": sub["a_S_XY"].mean(),
                "tip_err_m": sub["tip_max_err_m"].mean(),
                "tip_rel_pct": sub["tip_max_rel_pct"].mean(),
                "my_rmse_mnm": sub["my_rmse_mnm"].mean(),
                "my_max_rel_pct": sub["my_max_rel_pct"].mean(),
                "del_rel_pct": sub["del_rel_pct"].mean(),
            }
            for tname, tcol, pcol in targets:
                y_true = truth_idx[tcol].values
                y_pred = sub[pcol].values
                rho, _ = spearmanr(y_true, y_pred)
                row_s[f"{tname}__spearman"] = float(rho)
                true_top50 = set(np.argsort(-y_true)[:k_top_true])
                true_top25 = set(np.argsort(-y_true)[:k_top_25])
                pred_order = np.argsort(-y_pred)

                rec50_at50 = len(set(pred_order[:50]) & true_top50) / k_top_true
                rec25_at25 = len(set(pred_order[:25]) & true_top25) / k_top_25
                rec25_at50 = len(set(pred_order[:50]) & true_top25) / k_top_25
                # Budget needed to capture 90% (45/50) and 100% (50/50) of true Top-50 critical cases
                hits_cum = np.cumsum([1 if idx in true_top50 else 0 for idx in pred_order])
                b90 = int(np.searchsorted(hits_cum, int(0.90 * k_top_true)) + 1)
                b96 = int(np.searchsorted(hits_cum, int(0.96 * k_top_true)) + 1)
                b100 = int(np.searchsorted(hits_cum, k_top_true) + 1)
                row_s[f"{tname}__rec50_at50"] = rec50_at50 * 100.0
                row_s[f"{tname}__rec25_at25"] = rec25_at25 * 100.0
                row_s[f"{tname}__rec25_at50"] = rec25_at50 * 100.0
                row_s[f"{tname}__budget90"] = b90
                row_s[f"{tname}__budget96"] = b96
                row_s[f"{tname}__budget100"] = b100

                # Recall curve vs high-fidelity verification budget K in [10..500]
                for K in (10, 20, 25, 30, 40, 50, 60, 75, 100, 125, 150, 200, 250, 300, 400, 500):
                    curve_rows.append({
                        "model": m, "seed": s, "target": tname, "K": K,
                        "recall_top50": len(set(pred_order[:K]) & true_top50) / k_top_true * 100.0,
                        "recall_top25": len(set(pred_order[:K]) & true_top25) / k_top_25 * 100.0,
                    })
            seed_metrics.append(row_s)

        df_sm = pd.DataFrame(seed_metrics)
        out_r = {"model": m}
        for col in df_sm.columns:
            out_r[f"{col}_mean"] = float(df_sm[col].mean())
            out_r[f"{col}_std"] = float(df_sm[col].std(ddof=1)) if m != "EB" else 0.0
        summary_rows.append(out_r)

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(OUT_DIR / "screening500_summary_table.csv", index=False)
    df_curve = pd.DataFrame(curve_rows)
    df_curve.to_csv(OUT_DIR / "screening500_recall_curves.csv", index=False)

    print("\n================ 500-CASE ENGINEERING DECISION BENCHMARK SUMMARY ================")
    cols_show = [
        "model", "u_S_XY_mean", "my_rmse_mnm_mean", "my_max_rel_pct_mean", "del_rel_pct_mean",
        "tip_err_m_mean", "extreme_my__rec50_at50_mean", "extreme_my__budget90_mean",
        "fatigue_del__rec50_at50_mean", "fatigue_del__budget90_mean", "tip_clearance__rec50_at50_mean",
    ]
    print(df_sum[cols_show].to_string(index=False, float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["generate", "infer", "analyze", "all"], default="all")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    if a.stage in ("generate", "all"):
        stage_generate(n_workers=a.workers)
    if a.stage in ("infer", "all"):
        stage_infer()
    if a.stage in ("analyze", "all"):
        stage_analyze()
