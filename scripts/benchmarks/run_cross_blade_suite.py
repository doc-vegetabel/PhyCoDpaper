"""Cross-Blade Benchmark Full Cross-Blade Zero-Shot Generalization Suite: IEA 10-MW, IEA 15-MW, IEA 22-MW.

Evaluates all 6 models trained SOLELY on NREL 5-MW (61.5 m straight blade) without any
retraining or fine-tuning on three progressively larger, prebent reference offshore blades:
  - IEA 10-MW (96.76 m, -6.21 m prebend) : 20 nonlinear cases (10 sweep + 10 random)
  - IEA 15-MW (117.00 m, -4.00 m prebend): 20 nonlinear cases (10 sweep + 10 random)
  - IEA 22-MW (137.80 m, -7.00 m prebend): 20 nonlinear cases (10 sweep + 10 random)

All 60 BeamDyn cases and 1,080 zero-shot predictions are saved cleanly under
`metrics/cross_blade_iea10_15_22mw/` without touching `result/paper_final_v1/`.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, fields
import json
import os
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["TORCHDYNAMO_DISABLE"] = "1"
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "benchmarks"))
sys.path.insert(0, str(ROOT / "scripts" / "benchmarks"))

from src.student.base_full_order_builder import build_base_student_full_order_mk
from src.teacher.beamdyn_teacher_adapter import (
    BeamDynTeacherCaseConfig, run_teacher_case_beamdyn, load_teacher_6dof_response, resample_response_to_time_grid
)
from scripts.data_generation.run_eb_baseline_cases import run_student_case

BD_EXE = Path(os.environ.get("BEAMDYN_EXE", "beamdyn_driver"))
OUT_P3 = ROOT / "metrics" / "cross_blade_iea10_15_22mw"
OUT_P3.mkdir(parents=True, exist_ok=True)
DT = 0.01

BLADE_SPECS = [
    {
        "blade_id": "iea10mw",
        "label": "IEA 10-MW",
        "primary_dat": Path(os.environ.get("OPENFAST_BLADES_DIR", "beamdyn_inputs")) / "IEA-10.0-198-RWT_BeamDyn.dat",
        "blade_dat": Path(os.environ.get("OPENFAST_BLADES_DIR", "beamdyn_inputs")) / "IEA-10.0-198-RWT_BeamDyn_blade.dat",
        "rng_seed": 20261010,
    },
    {
        "blade_id": "iea15mw",
        "label": "IEA 15-MW",
        "primary_dat": OUT_P3 / "raw_inputs/iea15mw/IEA-15-240-RWT_BeamDyn.dat",
        "blade_dat": OUT_P3 / "raw_inputs/iea15mw/IEA-15-240-RWT_BeamDyn_blade.dat",
        "rng_seed": 20261515,
    },
    {
        "blade_id": "iea22mw",
        "label": "IEA 22-MW",
        "primary_dat": Path(os.environ.get("OPENFAST_BLADES_DIR", "beamdyn_inputs")) / "IEA-22-280-RWT_BeamDyn.dat",
        "blade_dat": Path(os.environ.get("OPENFAST_BLADES_DIR", "beamdyn_inputs")) / "IEA-22-280-RWT_BeamDyn_Blade.dat",
        "rng_seed": 20262222,
    },
]


def parse_beamdyn_primary(path: Path) -> pd.DataFrame:
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    start = None
    for i, ln in enumerate(lines):
        if "kp_xr" in ln and "initial_twist" in ln:
            start = i + 2
            break
    assert start is not None, f"Could not find key points in {path}"
    rows = []
    for ln in lines[start:]:
        s = ln.strip()
        if not s or s.startswith("---") or "order_elem" in s:
            break
        parts = s.split()
        if len(parts) >= 4:
            try:
                rows.append([float(p) for p in parts[:4]])
            except ValueError:
                break
    df = pd.DataFrame(rows, columns=["kp_xr_m", "kp_yr_m", "kp_zr_m", "initial_twist_deg"])
    df["kp_zr_m"] = df["kp_zr_m"] - float(df["kp_zr_m"].iloc[0])
    df["eta"] = df["kp_zr_m"] / float(df["kp_zr_m"].iloc[-1])
    return df


def parse_beamdyn_blade(path: Path):
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    mu = None
    for i, ln in enumerate(lines):
        if "mu1" in ln and "mu6" in ln:
            mu = [float(x) for x in lines[i + 2].split()[:6]]
            break
    assert mu is not None, f"Could not find mu1..mu6 in {path}"
    start = None
    for i, ln in enumerate(lines):
        if "DISTRIBUTED PROPERTIES" in ln.upper():
            start = i + 1
            break
    assert start is not None, f"Could not find DISTRIBUTED PROPERTIES in {path}"

    stations = []
    idx = start
    while idx < len(lines):
        s = lines[idx].strip()
        if not s:
            idx += 1
            continue
        parts = s.split()
        if len(parts) == 1:
            try:
                eta = float(parts[0])
            except ValueError:
                idx += 1
                continue
            K_rows, M_rows = [], []
            idx += 1
            while len(K_rows) < 6 and idx < len(lines):
                p = lines[idx].strip().split()
                if len(p) >= 6:
                    K_rows.append([float(x) for x in p[:6]])
                idx += 1
            while len(M_rows) < 6 and idx < len(lines):
                p = lines[idx].strip().split()
                if len(p) >= 6:
                    M_rows.append([float(x) for x in p[:6]])
                idx += 1
            if len(K_rows) == 6 and len(M_rows) == 6:
                stations.append((eta, np.array(K_rows, float), np.array(M_rows, float)))
        else:
            idx += 1
    return mu, stations


def build_49_station_blade(spec: dict):
    bid = spec["blade_id"]
    bdir = OUT_P3 / bid
    bd_dir = bdir / "beamdyn"
    bd_dir.mkdir(parents=True, exist_ok=True)

    kp_df = parse_beamdyn_primary(spec["primary_dat"])
    mu, st_list = parse_beamdyn_blade(spec["blade_dat"])

    etas_49 = np.linspace(0.0, 1.0, 49)
    kp_xr = np.interp(etas_49, kp_df["eta"], kp_df["kp_xr_m"])
    kp_yr = np.interp(etas_49, kp_df["eta"], kp_df["kp_yr_m"])
    kp_zr = np.interp(etas_49, kp_df["eta"], kp_df["kp_zr_m"])
    twist = np.interp(etas_49, kp_df["eta"], kp_df["initial_twist_deg"])
    L_blade = float(kp_zr[-1])

    st_etas = np.array([s[0] for s in st_list], float)
    Ks_raw = np.stack([s[1] for s in st_list], axis=0)
    Ms_raw = np.stack([s[2] for s in st_list], axis=0)
    Ks_49 = np.zeros((49, 6, 6), float)
    Ms_49 = np.zeros((49, 6, 6), float)
    for r in range(6):
        for c in range(6):
            Ks_49[:, r, c] = np.interp(etas_49, st_etas, Ks_raw[:, r, c])
            Ms_49[:, r, c] = np.interp(etas_49, st_etas, Ms_raw[:, r, c])
    Ks_49 = 0.5 * (Ks_49 + np.swapaxes(Ks_49, 1, 2))
    Ms_49 = 0.5 * (Ms_49 + np.swapaxes(Ms_49, 1, 2))
    # Enforce exact BeamDyn mass-matrix identity: M66 = M44 + M55 (polar inertia = edge + flap)
    Ms_49[:, 5, 5] = Ms_49[:, 3, 3] + Ms_49[:, 4, 4]

    # 1. Write blade_master CSV
    csv_rows = []
    for i in range(49):
        K, M = Ks_49[i], Ms_49[i]
        row = {
            "station_id": i + 1, "station_eta": etas_49[i], "r_m": kp_zr[i], "r_over_R": etas_49[i],
            "kp_xr_m": kp_xr[i], "kp_yr_m": kp_yr[i], "kp_zr_m": kp_zr[i], "initial_twist_deg": twist[i],
            "mass_per_length_kgpm": M[0, 0],
            "shear_stiffness_k11_n": K[0, 0], "shear_stiffness_k22_n": K[1, 1], "axial_stiffness_k33_n": K[2, 2],
            "bending_stiffness_k44_nm2": K[3, 3], "bending_stiffness_k55_nm2": K[4, 4], "torsional_stiffness_k66_nm2": K[5, 5],
            "inertia_m44_kgm": M[3, 3], "inertia_m55_kgm": M[4, 4], "polar_inertia_m66_kgm": M[5, 5],
        }
        for r in range(6):
            for c in range(6):
                row[f"K{r+1}{c+1}"] = K[r, c]
        for r in range(6):
            for c in range(6):
                row[f"M{r+1}{c+1}"] = M[r, c]
        csv_rows.append(row)
    blade_csv = bdir / f"blade_master_{bid}.csv"
    pd.DataFrame(csv_rows).to_csv(blade_csv, index=False)

    # 2. Write OpenFAST v5 BeamDyn blade.inp (49 stations, damp_type=1 stiffness-proportional)
    bld_lines = [
        " ------- BEAMDYN V1.00.* INDIVIDUAL BLADE INPUT FILE --------------------------",
        f" {spec['label']} 49-station blade file",
        "------ Blade Parameters --------------------------------------------------------",
        "49                      station_total    - Number of blade input stations (-)",
        "1                       damp_type        - Damping type (switch) {0: none, 1: stiffness-proportional, 2: modal}",
        "------ Stiffness-Proportional Damping [used only if damp_type=1] ---------------",
        "   mu1        mu2        mu3        mu4        mu5        mu6",
        "   (-)        (-)        (-)        (-)        (-)        (-)",
        " " + " ".join(f"{x:.6e}" for x in mu),
        "------ Modal Damping [used only if damp_type=2] --------------------------------",
        "4                        n_modes    - Number of modal damping coefficients (-)",
        "0.01 0.02 0.03 0.04      zeta       - Damping coefficients for mode 1 through n_modes",
        "------ Distributed Properties --------------------------------------------------",
    ]
    for i in range(49):
        bld_lines.append(f"{etas_49[i]:.8f}")
        for r in range(6):
            bld_lines.append("  " + " ".join(f"{Ks_49[i, r, c]:.10e}" for c in range(6)))
        bld_lines.append("")
        for r in range(6):
            bld_lines.append("  " + " ".join(f"{Ms_49[i, r, c]:.10e}" for c in range(6)))
        bld_lines.append("")
    (bd_dir / f"{bid}_blade.inp").write_text("\n".join(bld_lines) + "\n", encoding="utf-8")

    # 3. Write bd_primary.inp
    pri_lines = [
        "--------- BEAMDYN with OpenFAST INPUT FILE -------------------------------------------",
        f"{spec['label']} blade primary input file",
        "---------------------- SIMULATION CONTROL --------------------------------------",
        'FALSE         Echo             - Echo input data to "<RootName>.ech"? (flag)',
        "False         QuasiStaticInit  - Use quasi-static pre-conditioning? (flag)",
        "          0   rhoinf           - Numerical damping parameter for generalized-alpha integrator",
        "          2   quadrature       - Quadrature method: 1=Gaussian; 2=Trapezoidal (switch)",
        '"DEFAULT"     refine           - Refinement factor for trapezoidal quadrature (-)',
        '"DEFAULT"     n_fact           - Factorization frequency for the Jacobian in N-R iteration(-)',
        '"DEFAULT"     DTBeam           - Time step size (s)',
        '"DEFAULT"     load_retries     - Number of factored load retries before quitting',
        '"DEFAULT"     NRMax            - Max number of iterations in Newton-Raphson algorithm (-)',
        '"DEFAULT"     stop_tol         - Tolerance for stopping criterion (-)',
        "FALSE         tngt_stf_fd      - Use finite differenced tangent stiffness matrix? (flag)",
        "FALSE         tngt_stf_comp    - Compare analytical finite differenced tangent stiffness matrix? (flag)",
        '"DEFAULT"     tngt_stf_pert    - Perturbation size for finite differencing (-)',
        '"DEFAULT"     tngt_stf_difftol - Maximum allowable relative difference (-)',
        "True          RotStates        - Orient states in the rotating frame during linearization?",
        "---------------------- GEOMETRY PARAMETER --------------------------------------",
        "          1   member_total    - Total number of members (-)",
        "         49   kp_total        - Total number of key points (-)",
        "     1     49                 - Member number; Number of key points in this member",
        "   kp_xr         kp_yr         kp_zr        initial_twist",
        "   (m)            (m)          (m)            (deg)",
    ]
    for i in range(49):
        pri_lines.append(f"{kp_xr[i]:14.7e} {kp_yr[i]:14.7e} {kp_zr[i]:14.7e} {twist[i]:14.7e}")
    pri_lines.extend([
        "---------------------- MESH PARAMETER ------------------------------------------",
        "          5   order_elem     - Order of interpolation (basis) function (-)",
        "---------------------- MATERIAL PARAMETER --------------------------------------",
        f'"{bid}_blade.inp"    BldFile - Name of file containing properties for blade',
        "---------------------- OUTPUTS -------------------------------------------------",
        'True          SumPrint       - Print summary data to "<RootName>.sum" (flag)',
        '"ES10.3E2"    OutFmt          - Format used for text tabular output',
        "          2   NNodeOuts      - Number of nodes to output to file [0 - 9] (-)",
        "          1,          3    OutNd          - Nodes whose values will be output  (-)",
        "          OutList        - The next line(s) contains a list of output parameters",
        '"RootFxr, RootFyr, RootFzr"',
        '"RootMxr, RootMyr, RootMzr"',
        '"TipTDxr, TipTDyr, TipTDzr"',
        '"TipRDxr, TipRDyr, TipRDzr"',
        'END of OutList section (the word "END" must appear in the first 3 columns of the last OutList line)',
        "====== Outputs for all blade stations (same ending as above for B1N1.... =========================== (optional section)",
        '"All"         BldNd_BlOutNd       - Future feature will allow selecting a portion of the nodes to output.  Not implemented yet. (-)',
        "                  OutList             - The next line(s) contains a list of output parameters.",
        '"TDxr, TDyr, TDzr"',
        '"TVxr, TVyr, TVzr"',
        '"TAxr, TAyr, TAzr"',
        '"RDxr, RDyr, RDzr"',
        '"RVxr, RVyr, RVzr"',
        '"RAxr, RAyr, RAzr"',
        '"Fxr, Fyr, Fzr"',
        'END (the word "END" must appear in the first 3 columns of this last OutList line in the optional nodal output section)',
        "--------------------------------------------------------------------------------",
    ])
    (bd_dir / f"bd_primary_{bid}.inp").write_text("\n".join(pri_lines) + "\n", encoding="utf-8")

    # 4. Driver template
    drv_src = ROOT / "beamdyn_inputs/nrel5mw/bd_driver_dynamic_nrel_5mw.inp"
    drv_txt = drv_src.read_text(encoding="utf-8", errors="ignore")
    drv_txt = drv_txt.replace('"bd_primary_nrel_5mw.inp"', f'"bd_primary_{bid}.inp"')
    drv_txt = drv_txt.replace("30   t_final", "10   t_final")
    (bd_dir / f"bd_driver_dynamic_{bid}.inp").write_text(drv_txt, encoding="utf-8")

    # 5. Compute static tip compliance and 1st natural frequency for physical dimensionless load scaling
    mk = build_base_student_full_order_mk(
        blade_csv=str(blade_csv), twist_column="initial_twist_deg", phi_sign=-1.0, kappa_y_global_scale=0.952
    )
    M_mat = np.asarray(mk["M"], float) if isinstance(mk, dict) else np.asarray(mk.M, float)
    K_mat = np.asarray(mk["K"], float) if isinstance(mk, dict) else np.asarray(mk.K, float)
    # Unit outer-weighted flapwise load -> static tip deflection -> force needed for 10% L tip deflection
    w_outer = etas_49[1:] ** 1.5
    w_outer /= w_outer.sum()
    f_unit = np.zeros(288, float)
    f_unit[0::6] = w_outer
    u_unit = np.linalg.solve(K_mat, f_unit)
    tip_u_per_N = abs(float(u_unit[-6]))
    F_10pct_L = (0.10 * L_blade) / max(tip_u_per_N, 1e-12)

    # First two natural frequencies via generalized eigenvalues of K, M
    from scipy.linalg import eigvalsh
    eigvals = eigvalsh(K_mat, M_mat, subset_by_index=[0, 4])
    freqs_hz = np.sqrt(np.maximum(eigvals, 0.0)) / (2.0 * np.pi)

    meta = {
        "blade_id": bid, "label": spec["label"], "length_m": L_blade,
        "tip_prebend_m": float(kp_xr[-1]), "twist_range_deg": [float(twist.min()), float(twist.max())],
        "f1_hz": float(freqs_hz[0]), "f2_hz": float(freqs_hz[1]),
        "F_10pct_L_N": float(F_10pct_L), "blade_csv": str(blade_csv),
    }
    (bdir / "blade_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"[BLADE] {spec['label']:10s} | L={L_blade:6.2f} m | prebend={kp_xr[-1]:5.2f} m | "
        f"twist=[{twist.min():5.2f}, {twist.max():5.2f}] deg | f1={freqs_hz[0]:.3f} Hz, f2={freqs_hz[1]:.3f} Hz | "
        f"F_10%L={F_10pct_L/1e3:.1f} kN",
        flush=True,
    )
    return bdir, bd_dir, blade_csv, etas_49, meta


def write_load_dat(
    load_path: Path,
    etas_48: np.ndarray,
    t: np.ndarray,
    F_raw: np.ndarray,
    tip_eta: float = 0.999,
):
    header1 = "48"
    # Match archived BeamDyn driver projections: IEA 10-MW and IEA 15-MW test20 use tip_eta=1.0;
    # IEA 15-MW few-shot dev splits and all IEA 22-MW splits clamp tip_eta=0.999 for Line2 safety.
    etas_safe = np.minimum(etas_48, float(tip_eta))
    header2 = " ".join(f"{e:.12g}" for e in etas_safe)
    cols = ["time"] + [f"{c}{i}" for i in range(1, 49) for c in ("Fx", "Fy", "Fz", "Mx", "My", "Mz")]
    header3 = " ".join(cols)
    with load_path.open("w", encoding="utf-8") as f:
        f.write(header1 + "\n" + header2 + "\n" + header3 + "\n")
        for k in range(len(t)):
            f.write(f"{t[k]:.9f} " + " ".join(f"{v:.12e}" for v in F_raw[k]) + "\n")


def make_20_cases(bid: str, etas_48: np.ndarray, meta: dict, rng_seed: int):
    """Generate 20 diverse nonlinear cases (10 sweeps + 10 random nonstationary) scaled to blade physics."""
    t = np.linspace(0.0, 10.0, 1001)
    ramp = np.clip(t / 1.0, 0.0, 1.0)
    ramp = 0.5 * (1.0 - np.cos(np.pi * ramp))

    w_outer = etas_48 ** 1.5; w_outer /= w_outer.sum()
    w_quad = etas_48 ** 2.0; w_quad /= w_quad.sum()
    w_lin = etas_48 / etas_48.sum()
    w_last10 = np.zeros_like(etas_48); w_last10[-10:] = 1.0 / 10.0
    w_tip5 = np.zeros_like(etas_48); w_tip5[-5:] = 1.0 / 5.0

    f1 = meta["f1_hz"]
    F0 = meta["F_10pct_L_N"]  # Static force producing ~10% L tip deflection

    cases = []
    # 10 frequency sweeps covering sub-resonant, resonant, and super-resonant bands & varied spatial profiles
    sweep_defs = [
        ("sweep_01_sub_outer",   0.22*f1, 0.72*f1, 0.30*f1, 0.95*f1, 0.65, 0.30, 0.4, w_outer),
        ("sweep_02_sub_lin",     0.25*f1, 0.80*f1, 0.35*f1, 1.05*f1, 0.80, 0.38, 1.1, w_lin),
        ("sweep_03_res_outer",   0.40*f1, 1.15*f1, 0.55*f1, 1.55*f1, 0.45, 0.25, 0.6, w_outer),
        ("sweep_04_res_quad",    0.45*f1, 1.25*f1, 0.60*f1, 1.65*f1, 0.42, 0.22, 1.8, w_quad),
        ("sweep_05_res_lin",     0.38*f1, 1.10*f1, 0.50*f1, 1.45*f1, 0.55, 0.30, 2.5, w_lin),
        ("sweep_06_mid_last10",  0.55*f1, 1.45*f1, 0.70*f1, 1.80*f1, 0.36, 0.20, 0.9, w_last10),
        ("sweep_07_high_outer",  0.65*f1, 1.80*f1, 0.85*f1, 2.15*f1, 0.58, 0.32, 1.4, w_outer),
        ("sweep_08_high_lin",    0.70*f1, 1.90*f1, 0.90*f1, 2.25*f1, 0.68, 0.36, 2.2, w_lin),
        ("sweep_09_tip5_res",    0.35*f1, 1.05*f1, 0.48*f1, 1.35*f1, 0.32, 0.18, 0.5, w_tip5),
        ("sweep_10_broad_quad",  0.20*f1, 1.65*f1, 0.30*f1, 1.95*f1, 0.50, 0.28, 1.7, w_quad),
    ]
    for suf, f0x, f1x, f0y, f1y, ax_r, ay_r, ph_y, w_sp in sweep_defs:
        px = 2.0 * np.pi * (f0x * t + 0.5 * (f1x - f0x) / 10.0 * t**2)
        py = 2.0 * np.pi * (f0y * t + 0.5 * (f1y - f0y) / 10.0 * t**2) + ph_y
        F = np.zeros((len(t), 288), float)
        F[:, 0::6] = (ax_r * F0 * ramp * np.sin(px))[:, None] * w_sp[None, :]
        F[:, 1::6] = (ay_r * F0 * ramp * np.sin(py))[:, None] * w_sp[None, :]
        cases.append((f"{bid}_{suf}", "frequency_sweep", t, F))

    # 10 random nonstationary multi-harmonic / burst / chirp-mix cases
    rng = np.random.default_rng(rng_seed)
    profiles = [w_outer, w_lin, w_quad, w_last10, w_tip5]
    for i in range(1, 11):
        w_sp = profiles[(i - 1) % len(profiles)]
        amp_scale = 0.55 if w_sp is w_tip5 else (0.65 if w_sp is w_last10 else 0.85)
        ax = amp_scale * rng.uniform(0.75, 1.15) * F0
        ay = amp_scale * rng.uniform(0.35, 0.60) * F0
        sx = np.zeros_like(t)
        sy = np.zeros_like(t)
        for _ in range(9):
            fx = rng.uniform(0.25 * f1, 2.2 * f1)
            fy = rng.uniform(0.35 * f1, 2.6 * f1)
            sx += rng.uniform(0.4, 1.2) * np.sin(2.0 * np.pi * fx * t + rng.uniform(0, 2.0 * np.pi))
            sy += rng.uniform(0.4, 1.2) * np.sin(2.0 * np.pi * fy * t + rng.uniform(0, 2.0 * np.pi))
        sx /= max(np.abs(sx).max(), 1e-6)
        sy /= max(np.abs(sy).max(), 1e-6)
        if i % 2 == 0:
            # Localized burst envelope
            tc = rng.uniform(3.0, 7.5)
            sig = rng.uniform(1.4, 2.4)
            env = ramp * (0.30 + 0.70 * np.exp(-0.5 * ((t - tc) / sig) ** 2))
            kind = "burst"
        else:
            # Two-lobe nonstationary modulation
            env = ramp * (0.55 + 0.45 * np.sin(2.0 * np.pi * rng.uniform(0.08, 0.18) * t + rng.uniform(0, np.pi)))
            kind = "multi"
        F = np.zeros((len(t), 288), float)
        F[:, 0::6] = (ax * env * sx)[:, None] * w_sp[None, :]
        F[:, 1::6] = (ay * env * sy)[:, None] * w_sp[None, :]
        cases.append((f"{bid}_rand_{i:02d}_{kind}", "random_nonstationary", t, F))

    return cases


def calc_full_metrics(pred: np.ndarray, ref: np.ndarray, base: np.ndarray) -> dict[str, float]:
    out = {}
    for q, (p, r, b) in (
        ("u", (pred, ref, base)),
        ("v", (np.gradient(pred, DT, axis=0, edge_order=2),
               np.gradient(ref, DT, axis=0, edge_order=2),
               np.gradient(base, DT, axis=0, edge_order=2))),
        ("a", (np.gradient(np.gradient(pred, DT, axis=0, edge_order=2), DT, axis=0, edge_order=2),
               np.gradient(np.gradient(ref, DT, axis=0, edge_order=2), DT, axis=0, edge_order=2),
               np.gradient(np.gradient(base, DT, axis=0, edge_order=2), DT, axis=0, edge_order=2))),
    ):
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


def main():
    t_all0 = time.perf_counter()

    # Stage 1: Build blades and run all 60 BeamDyn + Linear EB cases
    blade_bundles = []
    for spec in BLADE_SPECS:
        bdir, bd_dir, blade_csv, etas_49, meta = build_49_station_blade(spec)
        cases_spec = make_20_cases(spec["blade_id"], etas_49[1:], meta, spec["rng_seed"])
        case_dir = bdir / "cases"
        case_dir.mkdir(exist_ok=True)

        npz_list = []
        tip_max_list = []
        corr_list = []
        for idx_c, (cname, family, t_grid, F_raw) in enumerate(cases_spec, 1):
            npz_p = case_dir / f"{cname}.npz"
            if not npz_p.exists():
                load_p = case_dir / f"{cname}.dat"
                tip_eta = 1.0 if spec["blade_id"] in {"iea10mw", "iea15mw"} else 0.999
                write_load_dat(load_p, etas_49[1:], t_grid, F_raw, tip_eta=tip_eta)
                bd_out = case_dir / f"bd_{cname}"
                bd_out.mkdir(exist_ok=True)
                t_cfg = BeamDynTeacherCaseConfig(
                    case_name=cname, teacher_exe=str(BD_EXE),
                    template_inp=str(bd_dir / f"bd_driver_dynamic_{spec['blade_id']}.inp"),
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
                    blade_csv=str(blade_csv), output_dir=case_dir / f"st_{cname}", case_name=cname,
                    use_time_series_load=True, t_initial=0.0, t_final=10.0, dt=0.01,
                    time_series_load_file=str(load_p),
                    student_params={
                        "alpha_flap": 1.0, "alpha_edge": 1.0, "alpha_torsion": 1.0,
                        "zeta_structural": 0.015, "ref_freq_hz": None,
                        "use_base_initial_twist_phi": True, "base_phi_twist_column": "initial_twist_deg",
                        "base_phi_sign": -1.0, "rotate_mass": False,
                    },
                )
                st_npz = np.load(case_dir / f"st_{cname}" / f"{cname}_student_response.npz")
                np.savez_compressed(
                    npz_p, time=t_grid, u_teacher=u_teacher,
                    u_base=np.asarray(st_npz["u_full"], float),
                    v_base=np.asarray(st_npz["v_full"], float),
                    a_base=np.asarray(st_npz["a_full"], float),
                    F_raw=np.asarray(st_npz["F_time"], float),
                )
            d = np.load(npz_p)
            tx_r, tx_b = d["u_teacher"][:, -6], d["u_base"][:, -6]
            tip_max_list.append(float(np.abs(tx_r).max()))
            corr_list.append(float(np.corrcoef(tx_r, tx_b)[0, 1]))
            npz_list.append((cname, family, npz_p))
        print(
            f"  ==> [{spec['label']}] 20 cases ready | TipX_ref range=[{min(tip_max_list):.2f}, {max(tip_max_list):.2f}] m "
            f"({100*min(tip_max_list)/meta['length_m']:.1f}%-{100*max(tip_max_list)/meta['length_m']:.1f}% L) | "
            f"EB-Ref corr median={np.median(corr_list):.3f}",
            flush=True,
        )
        blade_bundles.append((spec, bdir, blade_csv, meta, npz_list))

    # Stage 2: Load runtime + evaluate all 6 models x 3 seeds zero-shot on all 3 blades!
    import finalize_and_verify_nrel5mw as final
    train_mod, device = final.runtime()
    torch = train_mod.torch
    from neural_comparators import build_comparator_model

    bundle = final.OUT / "00_protocol/frozen_training"
    ref0 = json.loads((bundle / "references/seed_20240515.json").read_text(encoding="utf-8"))
    base_args = train_mod.make_model_args(ref0["config"], "transformer", ROOT)

    # Preload non-blade-specific models (RT, RL, 1D-FNO, PhyCNN, DeepONet) once per seed
    shared_models = {}
    for mname, label in (("residual_transformer", "RT"), ("residual_lstm", "RL")):
        for seed in final.SEEDS:
            mod, _, _, _ = final.load_model(train_mod, device, mname, seed)
            shared_models[(label, seed)] = mod
    for mname, label in (("fno1d", "1D-FNO"), ("phycnn", "PhyCNN"), ("deeponet", "DeepONet")):
        for seed in final.SEEDS:
            ckpt = torch.load(ROOT / f"metrics/six_model_benchmark/comparators/runs/{mname}/seed_{seed}/best.pt", map_location="cpu", weights_only=False)
            mod = build_comparator_model(
                mname, residual_mod=train_mod.residual, geometry_dim=11,
                residual_scale=ckpt["residual_scale"], args=base_args,
            ).to(device)
            mod.load_state_dict(ckpt["model_state_dict"], strict=True)
            mod.eval()
            shared_models[(label, seed)] = mod

    all_rows = []
    for spec, bdir, blade_csv, meta, npz_list in blade_bundles:
        bid = spec["blade_id"]
        print(f"\n--- Evaluating 6 models x 3 seeds zero-shot on {spec['label']} (20 cases) ---", flush=True)
        loading_args = argparse.Namespace(**{**vars(base_args), "blade_csv": str(blade_csv), "use_load_spectral_features": False})
        cases = []
        F_list = []
        for cname, family, npz_p in npz_list:
            c = train_mod.residual.load_case(npz_p, device=device, dtype=torch.float64, max_steps=None, args=loading_args)
            c.name = cname
            c.family = family
            cases.append(c)
            F_list.append(c.F_raw.float())

        # Compute or load case-keyed, SHA-256-verified spectral features for this blade
        from spectral_cache_utils import load_or_build_spectral_by_case
        load_or_build_spectral_by_case(
            cases=cases,
            cache_path=bdir / "spectral_features_20cases_by_case.pt",
            compute_fn=train_mod.residual.compute_causal_load_spectral_features_from_force,
            base_args=base_args,
            device=device,
            torch_mod=torch,
            blade_id=bid,
            split="test20",
            batch_size=10,
        )

        geo_bundle = train_mod.residual.build_blade_geometry_features(train_mod.residual.BladeGeometryFeatureConfig(
            blade_csv=str(blade_csv), twist_column="initial_twist_deg", phi_sign=-1.0, exclude_root_station=True
        ))
        geo_t = torch.as_tensor(geo_bundle.features, dtype=torch.float32, device=device)

        # 1. PhyCoD (swapped physical core for target blade; frozen NREL 5-MW neural weights)
        for seed in final.SEEDS:
            ckpt = torch.load(final.OUT / f"00_protocol/models/phycod/seed_{seed}/best.pt", map_location="cpu", weights_only=False)
            values = {**asdict(train_mod.full.TransformerPhysicalTrainConfig()), **ckpt["cfg"],
                      "device": "cuda", "blade_csv": str(blade_csv), "use_load_spectral_disk_cache": False}
            cfg = train_mod.full.TransformerPhysicalTrainConfig(**{f.name: values[f.name] for f in fields(train_mod.full.TransformerPhysicalTrainConfig)})
            phy_model, _ = train_mod.full.build_training_model(
                cfg=cfg, registry=train_mod.full.build_physical_parameter_registry(enabled_params=cfg.enabled_params),
                geometry_dim=geo_bundle.feature_dim, dtype_core=torch.float64, device=device,
            )
            sd = {k: v for k, v in ckpt["model_state_dict"].items() if not k.startswith("physical_core.")}
            phy_model.load_state_dict(sd, strict=False)
            phy_model.eval()
            # Save predictions for seed 20240517 for later plotting
            pred_dir = bdir / "predictions_seed20240517" / "PhyCoD"
            if seed == 20240517:
                pred_dir.mkdir(parents=True, exist_ok=True)
            with torch.inference_mode():
                for c in cases:
                    out = phy_model(
                        u_static=c.u_static.unsqueeze(0), v_static=c.v_static.unsqueeze(0),
                        a_static=c.a_static.unsqueeze(0), F=c.F_raw.unsqueeze(0),
                        geometry_features=geo_t, load_spectral_features=c.F_spectral.unsqueeze(0),
                        u0=c.u_static[:1].float(), v0=c.v_static[:1].float(), a0=c.a_static[:1].float(),
                    )
                    pred_np = out.u_pred.squeeze(0).cpu().numpy().astype(np.float64)
                    ref_np = c.u_teacher.cpu().numpy().astype(np.float64)
                    base_np = c.u_static.cpu().numpy().astype(np.float64)
                    if seed == 20240517:
                        np.savez_compressed(pred_dir / f"{c.name}_prediction.npz",
                                            time=c.time.cpu().numpy(), u_pred=pred_np, u_teacher=ref_np, u_base_static=base_np)
                    m = calc_full_metrics(pred_np, ref_np, base_np)
                    all_rows.append({"blade_id": bid, "blade": spec["label"], "model": "PhyCoD", "seed": seed, "case": c.name, "family": c.family, **m})
            del phy_model
            torch.cuda.empty_cache()

        # 2. All 5 comparator baselines
        for label in ("1D-FNO", "PhyCNN", "RT", "DeepONet", "RL"):
            pred_dir = bdir / "predictions_seed20240517" / label
            pred_dir.mkdir(parents=True, exist_ok=True)
            for seed in final.SEEDS:
                mod = shared_models[(label, seed)]
                with torch.inference_mode():
                    for c in cases:
                        pred_np = train_mod.forward_batch(mod, [c], geo_t)[0].cpu().numpy().astype(np.float64)
                        ref_np = c.u_teacher.cpu().numpy().astype(np.float64)
                        base_np = c.u_static.cpu().numpy().astype(np.float64)
                        if seed == 20240517:
                            np.savez_compressed(pred_dir / f"{c.name}_prediction.npz",
                                                time=c.time.cpu().numpy(), u_pred=pred_np, u_teacher=ref_np, u_base_static=base_np)
                        m = calc_full_metrics(pred_np, ref_np, base_np)
                        all_rows.append({"blade_id": bid, "blade": spec["label"], "model": label, "seed": seed, "case": c.name, "family": c.family, **m})

    df = pd.DataFrame(all_rows)
    df.to_csv(OUT_P3 / "cross_blade_by_case.csv", index=False)

    # Aggregate 3-seed means & s.d., plus paired Wilcoxon (case-level seed-averaged) with Holm correction
    metrics_cols = ["u_S_X", "u_S_Y", "u_S_XY", "v_S_XY", "a_S_XY", "root_rmse_X_mm", "roughness_ratio_Y"]
    by_seed = df.groupby(["blade_id", "blade", "model", "seed"], sort=False)[metrics_cols].mean().reset_index()
    by_seed.to_csv(OUT_P3 / "cross_blade_by_seed.csv", index=False)

    master_rows = []
    stat_rows = []
    print("\n" + "=" * 96, flush=True)
    print("Cross-Blade Benchmark ZERO-SHOT CROSS-BLADE MASTER RESULTS (Trained ONLY on NREL 5-MW; 20 cases/blade, 3 seeds)", flush=True)
    print("=" * 96, flush=True)

    for bid in ("iea10mw", "iea15mw", "iea22mw"):
        sub_s = by_seed[by_seed["blade_id"] == bid]
        blabel = sub_s["blade"].iloc[0]
        print(f"\n[{blabel}] (20 nonlinear cases: 10 sweep + 10 random)", flush=True)
        for m in ("PhyCoD", "1D-FNO", "PhyCNN", "RT", "DeepONet", "RL"):
            g = sub_s[sub_s["model"] == m]
            row = {"blade_id": bid, "blade": blabel, "model": m}
            for col in metrics_cols:
                row[f"{col}_mean"] = float(g[col].mean())
                row[f"{col}_sd"] = float(g[col].std(ddof=1))
            master_rows.append(row)
            print(
                f"  {m:10s} | u={row['u_S_XY_mean']:.3f}+/-{row['u_S_XY_sd']:.3f} "
                f"(X={row['u_S_X_mean']:.3f}, Y={row['u_S_Y_mean']:.3f}) | "
                f"v={row['v_S_XY_mean']:.3f}+/-{row['v_S_XY_sd']:.3f} | "
                f"a={row['a_S_XY_mean']:6.2f}+/-{row['a_S_XY_sd']:5.2f} | "
                f"rootX={row['root_rmse_X_mm_mean']:5.2f}mm, roughY={row['roughness_ratio_Y_mean']:.2f}x",
                flush=True,
            )

        # Paired two-sided Wilcoxon (PhyCoD vs each of 5 comparators across 20 cases, seed-averaged)
        sub_c = df[df["blade_id"] == bid].groupby(["case", "model"])[["u_S_X", "u_S_XY", "v_S_XY", "a_S_XY"]].mean().unstack("model")
        for metric in ("u_S_X", "u_S_XY", "v_S_XY", "a_S_XY"):
            comps = ["1D-FNO", "PhyCNN", "RT", "DeepONet", "RL"]
            p_raw = []
            wins = []
            for comp in comps:
                diff = sub_c[(metric, "PhyCoD")] - sub_c[(metric, comp)]
                w = int((diff < 0).sum())
                _, pv = wilcoxon(diff.values, alternative="two-sided")
                p_raw.append(float(pv))
                wins.append(w)
            p_holm = holm_adjust(p_raw)
            for comp, w, pr, ph in zip(comps, wins, p_raw, p_holm):
                stat_rows.append({"blade_id": bid, "blade": blabel, "metric": metric, "comparator": comp,
                                  "phycod_wins_of_20": w, "p_raw": pr, "p_holm": ph})

    master_df = pd.DataFrame(master_rows)
    stat_df = pd.DataFrame(stat_rows)
    master_df.to_csv(OUT_P3 / "cross_blade_master_table.csv", index=False)
    stat_df.to_csv(OUT_P3 / "cross_blade_wilcoxon_stats.csv", index=False)

    print("\n--- Paired Wilcoxon + Holm Stats (PhyCoD vs 5 Comparators, n=20 cases/blade) ---", flush=True)
    for bid in ("iea10mw", "iea15mw", "iea22mw"):
        sub = stat_df[(stat_df["blade_id"] == bid) & (stat_df["metric"].isin(["u_S_XY", "v_S_XY", "a_S_XY"]))]
        print(f"  [{bid}] u_S_XY max p_holm={sub[sub['metric']=='u_S_XY']['p_holm'].max():.4g}, "
              f"v_S_XY max p_holm={sub[sub['metric']=='v_S_XY']['p_holm'].max():.4g}, "
              f"a_S_XY max p_holm={sub[sub['metric']=='a_S_XY']['p_holm'].max():.4g}", flush=True)

    print(f"\nCROSS_BLADE_ALL_3_COMPLETE in {(time.perf_counter()-t_all0)/60:.2f} min -> {OUT_P3}", flush=True)


if __name__ == "__main__":
    main()
