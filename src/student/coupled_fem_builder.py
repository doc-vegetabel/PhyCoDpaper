from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from src.student.model import StudentBeamModel
from src.student.section_parameterization import (
    StudentSectionParameters,
    build_baseline_section_parameters,
    build_element_section_table,
)
from src.student.corrected_fem_builder import (
    build_6dof_euler_bernoulli_element_matrices,
    apply_cantilever_root_boundary_6dof,
)


def _as_phi_element_array(
    phi_rad: float | np.ndarray,
    *,
    n_stations: int,
    n_elements: int,
) -> np.ndarray:
    """phi_rad element-level array

scalar: phi
shape=(n_stations,): station element phi
shape=(n_elements,): element phi"""
    arr = np.asarray(phi_rad, dtype=np.float64)

    if arr.ndim == 0:
        return np.full(n_elements, float(arr), dtype=np.float64)

    arr = arr.reshape(-1)

    if arr.size == n_elements:
        out = arr.astype(np.float64, copy=True)
    elif arr.size == n_stations:
        out = 0.5 * (arr[:-1] + arr[1:])
    else:
        raise ValueError(
            f"phi_rad must be scalar, shape=({n_stations},), "
            f"or shape=({n_elements},), got shape={arr.shape}."
        )

    if not np.all(np.isfinite(out)):
        raise ValueError("phi_rad contains non-finite values.")

    return out


def make_principal_axis_rotation_transform_6dof(phi_rad: float) -> np.ndarray:
    """12x12 DOF T

        q_local = T @ q_global
        K_global = T.T @ K_local @ T

        [ux, uy, uz, theta_x, theta_y, theta_z]

x/y theta_x/theta_y
uz theta_z

phi = 0 T"""
    phi = float(phi_rad)
    c = float(np.cos(phi))
    s = float(np.sin(phi))

    T = np.eye(12, dtype=np.float64)

    for base in (0, 6):
        # translations: [ux_local, uy_local]^T = R^T [ux_global, uy_global]^T
        T[base + 0, base + 0] = c
        T[base + 0, base + 1] = s
        T[base + 1, base + 0] = -s
        T[base + 1, base + 1] = c

        # rotations: [theta_x_local, theta_y_local]^T = R^T [theta_x_global, theta_y_global]^T
        T[base + 3, base + 3] = c
        T[base + 3, base + 4] = s
        T[base + 4, base + 3] = -s
        T[base + 4, base + 4] = c

    return T


def rotate_element_stiffness_by_principal_axis(
    Ke_local: np.ndarray,
    *,
    phi_rad: float,
) -> np.ndarray:
    """phi = 0 Ke_local"""
    Ke_local = np.asarray(Ke_local, dtype=np.float64)
    if Ke_local.shape != (12, 12):
        raise ValueError(f"Ke_local must have shape (12,12), got {Ke_local.shape}.")

    T = make_principal_axis_rotation_transform_6dof(phi_rad)
    Ke_global = T.T @ Ke_local @ T

    Ke_global = 0.5 * (Ke_global + Ke_global.T)
    return Ke_global


def build_coupled_fem_matrices_6dof(
    model: StudentBeamModel,
    section_params: Optional[StudentSectionParameters] = None,
    *,
    phi_rad: float | np.ndarray = 0.0,
    alpha_flap: float = 1.0,
    alpha_edge: float = 1.0,
    alpha_torsion: float = 1.0,
    rotate_mass: bool = False,
    return_full: bool = False,
) -> Tuple[np.ndarray, np.ndarray] | Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """flap-edge bending coupling 6DOF FEM M/K

baseline EI_flap / EI_edge
student x/y phi x-y
phi=0 corrected_fem_builder baseline

        phi_rad:
scalar / station-level / element-level principal-axis rotation angle rad

        rotate_mass:
False K M
bending stiffness coupling"""
    model.validate()

    if section_params is None:
        section_params = build_baseline_section_parameters(model)

    element_table = build_element_section_table(model, section_params)

    n_nodes = int(model.n_stations)
    n_elements = n_nodes - 1
    n_dofs = 6 * n_nodes

    phi_elem = _as_phi_element_array(
        phi_rad,
        n_stations=n_nodes,
        n_elements=n_elements,
    )

    M_global = np.zeros((n_dofs, n_dofs), dtype=np.float64)
    K_global = np.zeros((n_dofs, n_dofs), dtype=np.float64)

    for i in range(n_elements):
        L = float(element_table["L_m"][i])
        if L <= 0.0:
            continue

        m_avg = float(element_table["m_avg_kgpm"][i])
        EA = float(element_table["EA_avg_N"][i])
        EI_flap = float(element_table["EI_flap_avg_Nm2"][i]) * float(alpha_flap)
        EI_edge = float(element_table["EI_edge_avg_Nm2"][i]) * float(alpha_edge)
        GJ = float(element_table["GJ_avg_Nm2"][i]) * float(alpha_torsion)
        J_rho = float(element_table["J_rho_avg_kgm"][i])
        phi_i = float(phi_elem[i])

        Me_local, Ke_local = build_6dof_euler_bernoulli_element_matrices(
            L=L,
            m_avg=m_avg,
            EA=EA,
            EI_flap=EI_flap,
            EI_edge=EI_edge,
            GJ=GJ,
            J_rho=J_rho,
        )

        Ke = rotate_element_stiffness_by_principal_axis(
            Ke_local,
            phi_rad=phi_i,
        )

        if rotate_mass:
            T = make_principal_axis_rotation_transform_6dof(phi_i)
            Me = T.T @ Me_local @ T
            Me = 0.5 * (Me + Me.T)
        else:
            Me = Me_local

        idx = 6 * i
        M_global[idx : idx + 12, idx : idx + 12] += Me
        K_global[idx : idx + 12, idx : idx + 12] += Ke

    M_free, K_free = apply_cantilever_root_boundary_6dof(M_global, K_global)

    if not return_full:
        return M_free, K_free

    debug_info: Dict[str, Any] = {
        "builder": "build_coupled_fem_matrices_6dof",
        "n_nodes": n_nodes,
        "n_free_nodes": n_nodes - 1,
        "n_dofs_global": int(M_global.shape[0]),
        "n_dofs_free": int(M_free.shape[0]),
        "alpha_flap": float(alpha_flap),
        "alpha_edge": float(alpha_edge),
        "alpha_torsion": float(alpha_torsion),
        "rotate_mass": bool(rotate_mass),
        "section_params_source": section_params.source,
        "phi_element_rad": phi_elem,
        "phi_element_deg": np.rad2deg(phi_elem),
        "element_table": element_table,
        "M_global": M_global,
        "K_global": K_global,
    }

    return M_free, K_free, debug_info


def build_coupled_fem_matrices_6dof_degrees(
    model: StudentBeamModel,
    section_params: Optional[StudentSectionParameters] = None,
    *,
    phi_deg: float | np.ndarray = 0.0,
    alpha_flap: float = 1.0,
    alpha_edge: float = 1.0,
    alpha_torsion: float = 1.0,
    rotate_mass: bool = False,
    return_full: bool = False,
) -> Tuple[np.ndarray, np.ndarray] | Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Physics-embedded structural dynamics module component."""
    phi_rad = np.deg2rad(np.asarray(phi_deg, dtype=np.float64))
    return build_coupled_fem_matrices_6dof(
        model,
        section_params=section_params,
        phi_rad=phi_rad,
        alpha_flap=alpha_flap,
        alpha_edge=alpha_edge,
        alpha_torsion=alpha_torsion,
        rotate_mass=rotate_mass,
        return_full=return_full,
    )


def bending_xy_coupling_norms_6dof(K_free: np.ndarray) -> Dict[str, float]:
    """free-DOF x/y bending coupling

    free node DOF:
        [ux, uy, uz, theta_x, theta_y, theta_z]

x bending channel
        ux, theta_y

y bending channel
        uy, theta_x"""
    K = np.asarray(K_free, dtype=np.float64)
    if K.ndim != 2 or K.shape[0] != K.shape[1]:
        raise ValueError(f"K_free must be square, got {K.shape}.")
    if K.shape[0] % 6 != 0:
        raise ValueError(f"K_free dimension must be divisible by 6, got {K.shape[0]}.")

    n_free_nodes = K.shape[0] // 6

    x_ids = []
    y_ids = []
    for i in range(n_free_nodes):
        base = 6 * i
        x_ids.extend([base + 0, base + 4])  # ux, theta_y
        y_ids.extend([base + 1, base + 3])  # uy, theta_x

    K_xy = K[np.ix_(x_ids, y_ids)]
    K_xx = K[np.ix_(x_ids, x_ids)]
    K_yy = K[np.ix_(y_ids, y_ids)]

    xy_fro = float(np.linalg.norm(K_xy, ord="fro"))
    xx_fro = float(np.linalg.norm(K_xx, ord="fro"))
    yy_fro = float(np.linalg.norm(K_yy, ord="fro"))

    return {
        "K_xy_fro": xy_fro,
        "K_xx_fro": xx_fro,
        "K_yy_fro": yy_fro,
        "K_xy_over_K_xx": xy_fro / max(xx_fro, 1e-30),
        "K_xy_over_K_yy": xy_fro / max(yy_fro, 1e-30),
        "K_symmetry_max_abs": float(np.max(np.abs(K - K.T))),
    }
