"""Conservative AeroDyn force-density to existing point-force file conversion."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np


def read_openfast_ascii(path: Path) -> tuple[list[str], list[str], np.ndarray]:
    with path.open(encoding="utf-8-sig", errors="strict") as f:
        for line_number, line in enumerate(f):
            names = line.split()
            if names and names[0] == "Time":
                units = next(f).split()
                break
        else:
            raise ValueError(f"No Time header: {path}")
    data = np.loadtxt(path, skiprows=line_number + 2, ndmin=2)
    if len(set(names)) != len(names) or len(units) != len(names) or data.shape[1] != len(names):
        raise ValueError("Invalid/duplicate output columns")
    if not np.isfinite(data).all() or np.any(np.diff(data[:, 0]) <= 0):
        raise ValueError("Non-finite output or non-increasing time")
    return names, units, data


def blade_density(names: list[str], units: list[str], data: np.ndarray,
                  quantities: tuple[str, ...], n_nodes: int) -> np.ndarray:
    result = np.empty((len(data), n_nodes, len(quantities)), dtype=np.float64)
    for c, quantity in enumerate(quantities):
        found = {}
        pattern = re.compile(r"^(?:A)?B1N(\d+)" + re.escape(quantity) + "$", re.I)
        for i, name in enumerate(names):
            match = pattern.fullmatch(name)
            if match:
                found[int(match[1])] = i
        if set(found) != set(range(1, n_nodes + 1)):
            raise ValueError(f"Missing/duplicate blade-1 channels for {quantity}: {sorted(found)}")
        indices = [found[i] for i in range(1, n_nodes + 1)]
        if any(units[i].strip("()") != "N/m" for i in indices):
            raise ValueError(f"Expected force density in N/m, not point forces: {quantity}")
        result[:, :, c] = data[:, indices]
    return result


def linear_hats(nodes: np.ndarray, x: float) -> np.ndarray:
    if not nodes[0] <= x <= nodes[-1]:
        raise ValueError("Quadrature point outside interpolation support")
    right = min(max(int(np.searchsorted(nodes, x, side="right")), 1), len(nodes) - 1)
    left = right - 1
    fraction = (x - nodes[left]) / (nodes[right] - nodes[left])
    weights = np.zeros(len(nodes))
    weights[left], weights[right] = 1 - fraction, fraction
    return weights


def projection_matrix(source_r: np.ndarray, target_r: np.ndarray) -> np.ndarray:
    """Integrate source linear density against target linear nodal shapes.

    Keep the clamped node in this matrix for force/moment conservation. Its
    equivalent force is recorded separately and omitted from the free system.
    """
    source_r, target_r = np.asarray(source_r), np.asarray(target_r)
    for nodes in (source_r, target_r):
        if nodes.ndim != 1 or len(nodes) < 2 or np.any(np.diff(nodes) <= 0):
            raise ValueError("Stations must be strictly increasing")
    if not np.allclose(source_r[[0, -1]], target_r[[0, -1]], rtol=0, atol=1e-10):
        raise ValueError("Source and target span endpoints differ")
    knots = np.unique(np.concatenate([source_r, target_r]))
    matrix = np.zeros((len(target_r), len(source_r)))
    for a, b in zip(knots[:-1], knots[1:]):
        for point in (-1 / np.sqrt(3), 1 / np.sqrt(3)):
            x = (a + b) / 2 + (b - a) / 2 * point
            matrix += (b - a) / 2 * np.outer(linear_hats(target_r, x), linear_hats(source_r, x))
    return matrix


def density_resultants(q: np.ndarray, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h = np.diff(r)[None, :, None]
    total = np.sum(h / 2 * (q[:, :-1] + q[:, 1:]), axis=1)
    first_moment = np.sum(h / 6 * ((2 * r[:-1] + r[1:])[None, :, None] * q[:, :-1]
                                  + (r[:-1] + 2 * r[1:])[None, :, None] * q[:, 1:]), axis=1)
    return total, first_moment


def relative_l2(error: np.ndarray, reference: np.ndarray) -> float:
    denominator = float(np.linalg.norm(reference))
    numerator = float(np.linalg.norm(error))
    if denominator == 0:
        if numerator == 0:
            return 0.
        raise ValueError("Nonzero error for a zero reference")
    return numerator / denominator


def project_density(q: np.ndarray, source_r: np.ndarray, target_r: np.ndarray) -> tuple[np.ndarray, dict]:
    if q.ndim != 3 or q.shape[1] != len(source_r) or not np.isfinite(q).all():
        raise ValueError("Expected finite [time, source station, component] density")
    nodal = np.einsum("ij,tjc->tic", projection_matrix(source_r, target_r), q)
    force, moment = density_resultants(q, source_r)
    force_error = relative_l2(nodal.sum(axis=1) - force, force)
    moment_error = relative_l2(np.einsum("i,tic->tc", target_r, nodal) - moment, moment)
    if max(force_error, moment_error) > 1e-10:
        raise ValueError("Conservative projection failed")
    return nodal, {"force_relative_l2": force_error, "span_first_moment_relative_l2": moment_error,
                   "clamped_node_treatment": "Record root equivalent force separately; Dirichlet root forces do not enter either free response solve"}


def interpolate_time(source_time: np.ndarray, values: np.ndarray, query: np.ndarray) -> np.ndarray:
    if np.any(np.diff(source_time) <= 0) or query[0] < source_time[0] - 1e-9 or query[-1] > source_time[-1] + 1e-9:
        raise ValueError("Invalid source time or query outside source support")
    flat = values.reshape(len(source_time), -1)
    result = np.stack([np.interp(query, source_time, flat[:, i]) for i in range(flat.shape[1])], axis=1)
    return result.reshape((len(query),) + values.shape[1:])


def onset_ramp(time: np.ndarray, seconds: float = .30) -> np.ndarray:
    if seconds <= 0:
        raise ValueError("Ramp duration must be positive")
    fraction = np.clip(time / seconds, 0, 1)
    return .5 * (1 - np.cos(np.pi * fraction))


def polar_from_inertial(force: np.ndarray, azimuth_deg: np.ndarray) -> np.ndarray:
    """Inverse right-handed x-axis rotation for zero-yaw/tilt/cone source rotor."""
    angle = np.deg2rad(azimuth_deg)[:, None]
    result = force.copy()
    result[:, :, 1] = np.cos(angle) * force[:, :, 1] + np.sin(angle) * force[:, :, 2]
    result[:, :, 2] = -np.sin(angle) * force[:, :, 1] + np.cos(angle) * force[:, :, 2]
    return result


def write_point_force_file(path: Path, time: np.ndarray, eta: np.ndarray, forces: np.ndarray) -> None:
    if forces.shape != (len(time), len(eta), 6) or not np.isfinite(forces).all():
        raise ValueError("Expected finite [time, point, Fx/Fy/Fz/Mx/My/Mz]")
    if np.any(np.diff(eta) <= 0) or eta[0] <= 0 or eta[-1] > 1:
        raise ValueError("Expected increasing free-point eta in (0,1]")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="ascii", newline="\n") as f:
        f.write(f"{len(eta)}\n")
        f.write(" ".join(format(x, ".17g") for x in eta) + "\n")
        f.write("time " + " ".join(f"{c}{i}" for i in range(1, len(eta) + 1) for c in ("Fx", "Fy", "Fz", "Mx", "My", "Mz")) + "\n")
        np.savetxt(f, np.column_stack([time, forces.reshape(len(time), -1)]), fmt=["%.9f"] + ["%.12e"] * (6 * len(eta)))
