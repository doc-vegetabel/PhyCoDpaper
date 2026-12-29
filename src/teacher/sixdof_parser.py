from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd


def _find_header_line(lines: List[str]) -> int:
    """Physics-embedded structural dynamics module component."""
    for i, line in enumerate(lines):
        if line.strip().startswith("Time"):
            return i
    raise ValueError(".out 'Time'")


def _build_6dof_columns(node_start: int, node_end: int) -> List[str]:
    """[ux, uy, uz, rx, ry, rz] * n_nodes
      TDxr, TDyr, TDzr, RDxr, RDyr, RDzr"""
    cols = []
    for node in range(node_start, node_end + 1):
        prefix = f"N{node:03d}_"
        cols.extend(
            [
                prefix + "TDxr",
                prefix + "TDyr",
                prefix + "TDzr",
                prefix + "RDxr",
                prefix + "RDyr",
                prefix + "RDzr",
            ]
        )
    return cols


def load_teacher_fullfield_6dof_from_out(
    out_path: str | Path,
    node_start: int = 2,
    node_end: int = 49,
    demean: bool = False,
    return_time: bool = False,
) -> np.ndarray | Tuple[np.ndarray, np.ndarray]:
    """BeamDyn .out 6DOF teacher shape
      (T, n_nodes * 6)

      [ux, uy, uz, rx, ry, rz]

      (s) (m) (m) (m) (rad) ..."""
    out_path = Path(out_path)
    if not out_path.exists():
        raise FileNotFoundError(f".out : {out_path}")

    with open(out_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    header_idx = _find_header_line(lines)

    header_cols = lines[header_idx].strip().split()
    if "Time" not in header_cols:
        raise ValueError(f"header_cols={header_cols[:10]}")
    if len(header_cols) != len(set(header_cols)):
        raise ValueError(f"teacher .out : {out_path}")

    # skiprows:
    # header_idx ->
    # header_idx + 1 ->
    df = pd.read_csv(
        out_path,
        sep=r"\s+",
        engine="python",
        skiprows=header_idx + 2,
        names=header_cols,
    )

    # Support both N002_TDxr, B1N002_TDxr, and B1N002TDxr BeamDyn header conventions
    col_set = set(df.columns)
    required_cols = []
    missing = []
    for node in range(node_start, node_end + 1):
        for ch in ("TDxr", "TDyr", "TDzr", "RDxr", "RDyr", "RDzr"):
            cands = (
                f"N{node:03d}_{ch}",
                f"B1N{node:03d}_{ch}",
                f"B1N{node:03d}{ch}",
                f"N{node:03d}{ch}",
            )
            hit = next((k for k in cands if k in col_set), None)
            if hit is None:
                missing.append(cands[0])
            else:
                required_cols.append(hit)
    if missing:
        raise KeyError(
            f"teacher .out 6DOF ={len(missing)} 10 ={missing[:10]}"
        )

    data_df = df[required_cols].apply(pd.to_numeric, errors="coerce")
    time_df = pd.to_numeric(df["Time"], errors="coerce")

    time_valid = (~time_df.isna()).to_numpy(copy=True)
    data_valid = (~data_df.isna().any(axis=1)).to_numpy(copy=True)
    valid_mask = np.logical_and(time_valid, data_valid)

    time = time_df.to_numpy(dtype=np.float64, copy=True)[valid_mask]
    data = data_df.to_numpy(dtype=np.float64, copy=True)[valid_mask]
    if demean:
        data = data - data.mean(axis=0, keepdims=True)

    if return_time:
        return time, data

    return data


def get_teacher_6dof_column_names(
    node_start: int = 2,
    node_end: int = 49,
) -> List[str]:
    return _build_6dof_columns(node_start=node_start, node_end=node_end)
