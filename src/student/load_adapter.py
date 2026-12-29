from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np


def read_multi_timeseries_load_file(load_file: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """teacher (BeamDyn stand-alone driver

        NPoints
        eta_1 eta_2 ... eta_N
        time Fx1 Fy1 Fz1 Mx1 My1 Mz1 Fx2 Fy2 Fz2 Mx2 My2 Mz2 ... FxN FyN FzN MxN MyN MzN
        t1   ...
        t2   ...
        ...

        load_time   : shape = (n_steps,)
        eta_points  : shape = (n_points,)
        load_series : shape = (n_steps, n_points, 6)

        load_series[it, ip, :] = [Fx, Fy, Fz, Mx, My, Mz]"""
    load_file = Path(load_file).resolve()
    if not load_file.exists():
        raise FileNotFoundError(f": {load_file}")

    with open(load_file, "r", encoding="utf-8") as f:
        raw_lines = [line.strip() for line in f if line.strip()]

    if len(raw_lines) < 4:
        raise ValueError(
            f"4 NPoints, eta , header, : {load_file}"
        )

    # 1 : NPoints
    try:
        n_points = int(raw_lines[0].split()[0])
    except Exception as e:
        raise ValueError(f"NPoints: {raw_lines[0]}") from e

    if n_points <= 0:
        raise ValueError(f"NPoints : {n_points}")

    # 2 : eta
    eta_points = np.fromstring(raw_lines[1], sep=" ", dtype=np.float64)
    if eta_points.size != n_points:
        raise ValueError(
            f"eta NPoints : NPoints={n_points}, eta_count={eta_points.size}"
        )

    if np.any(eta_points < 0.0) or np.any(eta_points > 1.0):
        raise ValueError(f"eta [0,1] eta={eta_points}")

    if np.any(np.diff(eta_points) < 0.0):
        raise ValueError(f"eta eta={eta_points}")

    # 3 header 4
    data = np.loadtxt(load_file, skiprows=3)
    if data.ndim == 1:
        data = data[None, :]

    expected_cols = 1 + 6 * n_points
    if data.shape[1] != expected_cols:
        raise ValueError(
            f": {expected_cols}, {data.shape[1]}"
        )

    load_time = data[:, 0].astype(np.float64)

    if load_time.size == 0:
        raise ValueError("See module documentation.")

    if np.any(np.diff(load_time) < 0.0):
        raise ValueError("load_time")

    # reshape (n_steps, n_points, 6
    load_series = data[:, 1:].reshape(data.shape[0], n_points, 6).astype(np.float64)

    return load_time, eta_points, load_series


def interp_multi_timeseries_load(
    t: float,
    load_time: np.ndarray,
    load_series: np.ndarray,
) -> np.ndarray:
    """load_time  : shape = (n_steps,)
        load_series: shape = (n_steps, n_points, 6)

        cur_loads  : shape = (n_points, 6)"""
    if load_time.ndim != 1:
        raise ValueError("load_time")
    if load_series.ndim != 3:
        raise ValueError("load_series (n_steps, n_points, 6)")
    if load_series.shape[0] != load_time.shape[0]:
        raise ValueError("load_series load_time")
    if load_series.shape[2] != 6:
        raise ValueError("load_series 6 [Fx,Fy,Fz,Mx,My,Mz]")

    if t <= load_time[0]:
        return load_series[0].copy()

    if t >= load_time[-1]:
        return load_series[-1].copy()

    hi = int(np.searchsorted(load_time, t, side="right"))
    lo = hi - 1

    t0 = load_time[lo]
    t1 = load_time[hi]

    if abs(t1 - t0) < 1e-14:
        return load_series[lo].copy()

    alpha = (t - t0) / (t1 - t0)
    return (1.0 - alpha) * load_series[lo] + alpha * load_series[hi]


def get_student_free_node_eta(student_model) -> np.ndarray:
    """student_model eta

student_model.eta , root(0.0) tip(1.0
student FEM build_fem_matrices_6dof() 6
          M_free = M_global[6:, 6:]
          K_free = K_global[6:, 6:]
model.eta[1

        free_node_eta : shape = (n_free_nodes,)"""
    if not hasattr(student_model, "eta"):
        raise AttributeError("student_model eta")

    eta_all = np.asarray(student_model.eta, dtype=np.float64).reshape(-1)
    if eta_all.size < 2:
        raise ValueError("student_model.eta root")

    if abs(eta_all[0] - 0.0) > 1e-9:
        raise ValueError(f"student_model.eta[0] 0.0 {eta_all[0]}")
    if abs(eta_all[-1] - 1.0) > 1e-9:
        raise ValueError(f"student_model.eta[-1] 1.0 {eta_all[-1]}")

    if np.any(np.diff(eta_all) <= 0.0):
        raise ValueError("student_model.eta")

    free_node_eta = eta_all[1:].copy()
    return free_node_eta


def distribute_point_load_by_eta(
    F_row: np.ndarray,
    point_load_6: np.ndarray,
    eta: float,
    free_node_eta: np.ndarray,
) -> None:
    """6 eta student DOF

teacher-student

DOF student/fem_builder.py
        [ux, uy, uz, theta_x, theta_y, theta_z]
point_load_6
        [Fx, Fy, Fz, Mx, My, Mz]

        F_row         : shape = (n_dofs_full,)
        point_load_6  : shape = (6,)
        free_node_eta : shape = (n_free_nodes,)"""
    if F_row.ndim != 1:
        raise ValueError("F_row")

    point_load_6 = np.asarray(point_load_6, dtype=np.float64).reshape(-1)
    if point_load_6.size != 6:
        raise ValueError(f"point_load_6 6 {point_load_6.size}")

    free_node_eta = np.asarray(free_node_eta, dtype=np.float64).reshape(-1)
    n_free_nodes = free_node_eta.size
    if n_free_nodes < 1:
        raise ValueError("free_node_eta")

    expected_dofs = n_free_nodes * 6
    if F_row.size != expected_dofs:
        raise ValueError(
            f"F_row free_node_eta :"
            f"{expected_dofs}, {F_row.size}"
        )

    if eta <= free_node_eta[0]:
        idx0 = idx1 = 0
        w0, w1 = 1.0, 0.0
    elif eta >= free_node_eta[-1]:
        idx0 = idx1 = n_free_nodes - 1
        w0, w1 = 1.0, 0.0
    else:
        idx1 = int(np.searchsorted(free_node_eta, eta, side="right"))
        idx0 = idx1 - 1

        e0 = free_node_eta[idx0]
        e1 = free_node_eta[idx1]

        if abs(e1 - e0) < 1e-14:
            w0, w1 = 1.0, 0.0
        else:
            w1 = (eta - e0) / (e1 - e0)
            w0 = 1.0 - w1

    s0 = idx0 * 6
    F_row[s0:s0 + 6] += w0 * point_load_6

    if idx1 != idx0:
        s1 = idx1 * 6
        F_row[s1:s1 + 6] += w1 * point_load_6


def build_student_force_history_from_multits(
    time_array: np.ndarray,
    n_dofs_full: int,
    free_node_eta: np.ndarray,
    load_file: str | Path,
) -> tuple[np.ndarray, np.ndarray]:
    """teacher / student student F_time

time_array : student , shape = (n_steps
n_dofs_full : student DOF
free_node_eta : student eta, shape = (n_free_nodes
load_file : teacher .dat

        F_time         : shape = (n_steps, n_dofs_full)
        eta_points     : shape = (n_points,)

t teacher
eta student DOF"""
    time_array = np.asarray(time_array, dtype=np.float64).reshape(-1)
    if time_array.size < 1:
        raise ValueError("time_array")

    free_node_eta = np.asarray(free_node_eta, dtype=np.float64).reshape(-1)
    if free_node_eta.size < 1:
        raise ValueError("free_node_eta")

    expected_dofs = free_node_eta.size * 6
    if n_dofs_full != expected_dofs:
        raise ValueError(
            f"n_dofs_full free_node_eta :"
            f"{expected_dofs}, {n_dofs_full}"
        )

    load_time, eta_points, load_series = read_multi_timeseries_load_file(load_file)

    F_time = np.zeros((time_array.size, n_dofs_full), dtype=np.float64)

    for it, t in enumerate(time_array):
        cur_loads = interp_multi_timeseries_load(
            t=float(t),
            load_time=load_time,
            load_series=load_series,
        )  # shape = (n_points, 6)

        row = np.zeros(n_dofs_full, dtype=np.float64)

        for ip, eta in enumerate(eta_points):
            distribute_point_load_by_eta(
                F_row=row,
                point_load_6=cur_loads[ip],
                eta=float(eta),
                free_node_eta=free_node_eta,
            )

        F_time[it, :] = row

    return F_time, eta_points


def build_student_force_history_from_case(
    case: Dict[str, Any],
    student_model,
    n_dofs_full: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """teacher case student time_array F_time

        - t_initial
        - t_final
        - dt
        - use_time_series_load
time_series_load_file ( use_time_series_load=True

        time_array  : shape = (n_steps,)
        F_time      : shape = (n_steps, n_dofs_full)
eta_points : shape = (n_points"""
    if "t_initial" not in case:
        raise KeyError("case t_initial")
    if "t_final" not in case:
        raise KeyError("case t_final")
    if "dt" not in case:
        raise KeyError("case dt")

    t_initial = float(case["t_initial"])
    t_final = float(case["t_final"])
    dt = float(case["dt"])

    if dt <= 0.0:
        raise ValueError("dt 0")
    if t_final < t_initial:
        raise ValueError("t_final t_initial")

    n_steps = int(round((t_final - t_initial) / dt)) + 1
    time_array = t_initial + np.arange(n_steps, dtype=np.float64) * dt

    free_node_eta = get_student_free_node_eta(student_model)

    if n_dofs_full != free_node_eta.size * 6:
        raise ValueError(
            f"n_dofs_full student :"
            f"n_dofs_full={n_dofs_full}, n_free_nodes={free_node_eta.size}"
        )

    use_ts = bool(case.get("use_time_series_load", False))
    if not use_ts:
        F_time = np.zeros((n_steps, n_dofs_full), dtype=np.float64)
        return time_array, F_time, np.array([], dtype=np.float64)

    ts_file = case.get("time_series_load_file", None)
    if ts_file is None:
        raise ValueError("use_time_series_load=True time_series_load_file")

    F_time, eta_points = build_student_force_history_from_multits(
        time_array=time_array,
        n_dofs_full=n_dofs_full,
        free_node_eta=free_node_eta,
        load_file=ts_file,
    )

    return time_array, F_time, eta_points
