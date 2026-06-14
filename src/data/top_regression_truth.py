from __future__ import annotations

import math
from typing import Sequence

import h5py
import numpy as np
import torch

TARGET_FIELDS = (
    "top_pt",
    "top_eta",
    "top_phi",
    "top_m",
    "antitop_pt",
    "antitop_eta",
    "antitop_phi",
    "antitop_m",
)

TRUTH_DATASET_CANDIDATES = (
    "/TARGETS/TRUTH",
    "/TARGETS/TRUTH_EXTRAS",
    "/TRUTH",
)


def _as_float_edges(edges: Sequence[float]) -> list[float]:
    out = []
    for value in edges:
        text = str(value).strip().lower()
        if text in {".inf", "inf", "+inf", "infinity", "+infinity"}:
            out.append(float("inf"))
        elif text in {"-.inf", "-inf", "-infinity"}:
            out.append(float("-inf"))
        else:
            out.append(float(value))
    return out


def safe_log_positive(values, eps: float = 1.0e-6):
    if torch.is_tensor(values):
        return torch.log(torch.clamp(values, min=float(eps)))
    return np.log(np.maximum(np.asarray(values), float(eps)))


def fourvector_mass(E, px, py, pz):
    mass2 = E * E - px * px - py * py - pz * pz
    if torch.is_tensor(mass2):
        return torch.sqrt(torch.clamp(mass2, min=0.0))
    return np.sqrt(np.maximum(mass2, 0.0))


def fourvector_pt(px, py):
    if torch.is_tensor(px) or torch.is_tensor(py):
        return torch.sqrt(torch.clamp(px * px + py * py, min=0.0))
    return np.sqrt(np.maximum(px * px + py * py, 0.0))


def fourvector_phi(px, py):
    if torch.is_tensor(px) or torch.is_tensor(py):
        return torch.atan2(py, px)
    return np.arctan2(py, px)


def fourvector_rapidity(E, pz, eps: float = 1.0e-6):
    if torch.is_tensor(E) or torch.is_tensor(pz):
        denom = torch.clamp(E - pz, min=float(eps))
        numer = torch.clamp(E + pz, min=float(eps))
        return 0.5 * torch.log(numer / denom)
    denom = np.maximum(np.asarray(E) - np.asarray(pz), float(eps))
    numer = np.maximum(np.asarray(E) + np.asarray(pz), float(eps))
    return 0.5 * np.log(numer / denom)


def physical_to_fourvectors_np(physical, eps: float = 1.0e-6) -> dict[str, np.ndarray]:
    arr = np.asarray(physical, dtype=np.float64)
    if arr.shape[-1] != 8:
        raise ValueError(f"Expected physical shape [..., 8], got {arr.shape}.")

    top_pt, top_eta, top_phi, top_m = arr[..., 0], arr[..., 1], arr[..., 2], arr[..., 3]
    at_pt, at_eta, at_phi, at_m = arr[..., 4], arr[..., 5], arr[..., 6], arr[..., 7]
    top_px = top_pt * np.cos(top_phi)
    top_py = top_pt * np.sin(top_phi)
    top_pz = top_pt * np.sinh(top_eta)
    top_E = np.sqrt(np.maximum(top_px**2 + top_py**2 + top_pz**2 + np.maximum(top_m, eps) ** 2, 0.0))
    at_px = at_pt * np.cos(at_phi)
    at_py = at_pt * np.sin(at_phi)
    at_pz = at_pt * np.sinh(at_eta)
    at_E = np.sqrt(np.maximum(at_px**2 + at_py**2 + at_pz**2 + np.maximum(at_m, eps) ** 2, 0.0))
    return {
        "top_px": top_px,
        "top_py": top_py,
        "top_pz": top_pz,
        "top_E": top_E,
        "top_m": top_m,
        "antitop_px": at_px,
        "antitop_py": at_py,
        "antitop_pz": at_pz,
        "antitop_E": at_E,
        "antitop_m": at_m,
    }


def physical_to_fourvectors_torch(physical: torch.Tensor, eps: float = 1.0e-6) -> dict[str, torch.Tensor]:
    if physical.shape[-1] != 8:
        raise ValueError(f"Expected physical shape [..., 8], got {tuple(physical.shape)}.")
    top_pt, top_eta, top_phi, top_m = physical[..., 0], physical[..., 1], physical[..., 2], physical[..., 3]
    at_pt, at_eta, at_phi, at_m = physical[..., 4], physical[..., 5], physical[..., 6], physical[..., 7]
    top_px = top_pt * torch.cos(top_phi)
    top_py = top_pt * torch.sin(top_phi)
    top_pz = top_pt * torch.sinh(top_eta)
    top_E = torch.sqrt(torch.clamp(top_px**2 + top_py**2 + top_pz**2 + torch.clamp(top_m, min=eps) ** 2, min=0.0))
    at_px = at_pt * torch.cos(at_phi)
    at_py = at_pt * torch.sin(at_phi)
    at_pz = at_pt * torch.sinh(at_eta)
    at_E = torch.sqrt(torch.clamp(at_px**2 + at_py**2 + at_pz**2 + torch.clamp(at_m, min=eps) ** 2, min=0.0))
    return {
        "top_px": top_px,
        "top_py": top_py,
        "top_pz": top_pz,
        "top_E": top_E,
        "top_m": top_m,
        "antitop_px": at_px,
        "antitop_py": at_py,
        "antitop_pz": at_pz,
        "antitop_E": at_E,
        "antitop_m": at_m,
    }


def compute_ttbar_system_from_fourvectors(top_E, top_px, top_py, top_pz, antitop_E, antitop_px, antitop_py, antitop_pz, eps: float = 1.0e-6):
    tt_E = top_E + antitop_E
    tt_px = top_px + antitop_px
    tt_py = top_py + antitop_py
    tt_pz = top_pz + antitop_pz
    tt_m = fourvector_mass(tt_E, tt_px, tt_py, tt_pz)
    tt_pt = fourvector_pt(tt_px, tt_py)
    tt_y = fourvector_rapidity(tt_E, tt_pz, eps=eps)
    tt_phi = fourvector_phi(tt_px, tt_py)
    return {
        "ttbar_E": tt_E,
        "ttbar_px": tt_px,
        "ttbar_py": tt_py,
        "ttbar_pz": tt_pz,
        "ttbar_m": tt_m,
        "ttbar_pt": tt_pt,
        "ttbar_y": tt_y,
        "ttbar_phi": tt_phi,
    }


def mttbar_from_physical_np(physical, eps: float = 1.0e-6) -> np.ndarray:
    vec = physical_to_fourvectors_np(physical, eps=eps)
    return compute_ttbar_system_from_fourvectors(
        vec["top_E"],
        vec["top_px"],
        vec["top_py"],
        vec["top_pz"],
        vec["antitop_E"],
        vec["antitop_px"],
        vec["antitop_py"],
        vec["antitop_pz"],
        eps=eps,
    )["ttbar_m"].astype(np.float32)


def mttbar_from_physical_torch(physical: torch.Tensor, eps: float = 1.0e-6) -> torch.Tensor:
    vec = physical_to_fourvectors_torch(physical, eps=eps)
    return compute_ttbar_system_from_fourvectors(
        vec["top_E"],
        vec["top_px"],
        vec["top_py"],
        vec["top_pz"],
        vec["antitop_E"],
        vec["antitop_px"],
        vec["antitop_py"],
        vec["antitop_pz"],
        eps=eps,
    )["ttbar_m"]


def compute_mttbar_from_cartesian_targets(targets, parameterisation: str = "cartesian_logm", fixed_top_mass: float | None = None, eps: float = 1.0e-6):
    parameterisation = str(parameterisation).lower()
    if parameterisation != "cartesian_logm":
        raise ValueError("compute_mttbar_from_cartesian_targets currently supports cartesian_logm only.")
    if torch.is_tensor(targets):
        arr = targets
        if arr.shape[-1] == 8:
            top_px, top_py, top_pz, top_m = arr[..., 0], arr[..., 1], arr[..., 2], torch.exp(arr[..., 3])
            at_px, at_py, at_pz, at_m = arr[..., 4], arr[..., 5], arr[..., 6], torch.exp(arr[..., 7])
        elif arr.shape[-1] == 6 and fixed_top_mass is not None:
            top_px, top_py, top_pz = arr[..., 0], arr[..., 1], arr[..., 2]
            at_px, at_py, at_pz = arr[..., 3], arr[..., 4], arr[..., 5]
            top_m = torch.full_like(top_px, float(fixed_top_mass))
            at_m = torch.full_like(at_px, float(fixed_top_mass))
        else:
            raise ValueError(f"Expected cartesian_logm last dim 8, or fixed-mass dim 6; got {tuple(arr.shape)}.")
        top_E = torch.sqrt(torch.clamp(top_px**2 + top_py**2 + top_pz**2 + torch.clamp(top_m, min=eps) ** 2, min=0.0))
        at_E = torch.sqrt(torch.clamp(at_px**2 + at_py**2 + at_pz**2 + torch.clamp(at_m, min=eps) ** 2, min=0.0))
        return compute_ttbar_system_from_fourvectors(top_E, top_px, top_py, top_pz, at_E, at_px, at_py, at_pz, eps=eps)["ttbar_m"]

    arr = np.asarray(targets, dtype=np.float64)
    if arr.shape[-1] == 8:
        top_px, top_py, top_pz, top_m = arr[..., 0], arr[..., 1], arr[..., 2], np.exp(arr[..., 3])
        at_px, at_py, at_pz, at_m = arr[..., 4], arr[..., 5], arr[..., 6], np.exp(arr[..., 7])
    elif arr.shape[-1] == 6 and fixed_top_mass is not None:
        top_px, top_py, top_pz = arr[..., 0], arr[..., 1], arr[..., 2]
        at_px, at_py, at_pz = arr[..., 3], arr[..., 4], arr[..., 5]
        top_m = np.full_like(top_px, float(fixed_top_mass))
        at_m = np.full_like(at_px, float(fixed_top_mass))
    else:
        raise ValueError(f"Expected cartesian_logm last dim 8, or fixed-mass dim 6; got {arr.shape}.")
    top_E = np.sqrt(np.maximum(top_px**2 + top_py**2 + top_pz**2 + np.maximum(top_m, eps) ** 2, 0.0))
    at_E = np.sqrt(np.maximum(at_px**2 + at_py**2 + at_pz**2 + np.maximum(at_m, eps) ** 2, 0.0))
    return compute_ttbar_system_from_fourvectors(top_E, top_px, top_py, top_pz, at_E, at_px, at_py, at_pz, eps=eps)["ttbar_m"].astype(np.float32)


def mttbar_bins(values, edges: Sequence[float]):
    edges_f = _as_float_edges(edges)
    if len(edges_f) < 2:
        raise ValueError("At least two bin edges are required.")
    inner = edges_f[1:-1]
    if torch.is_tensor(values):
        boundaries = torch.tensor(inner, dtype=values.dtype, device=values.device)
        return torch.bucketize(values, boundaries, right=False)
    return np.digitize(np.asarray(values), np.asarray(inner, dtype=np.float64), right=False).astype(np.int64)


def _read_structured_field_for_indices(ds, field: str, sorted_indices: np.ndarray, restore: np.ndarray, chunk_size: int) -> np.ndarray:
    out = np.empty(sorted_indices.shape[0], dtype=np.float32)
    for start in range(0, sorted_indices.shape[0], chunk_size):
        stop = min(start + int(chunk_size), sorted_indices.shape[0])
        out[start:stop] = np.asarray(ds[field][sorted_indices[start:stop]], dtype=np.float32)
    return out[restore]


def read_truth_mttbar_for_indices(
    h5_file: h5py.File,
    indices: Sequence[int],
    *,
    target_path: str = "/TARGETS/TOP",
    chunk_size: int = 100000,
    eps: float = 1.0e-6,
) -> np.ndarray:
    """Read truth mttbar for event indices without requiring a full H5 read."""
    indices = np.asarray(indices, dtype=np.int64)
    if indices.ndim != 1:
        raise ValueError(f"indices must be one-dimensional, got {indices.shape}.")
    if indices.size == 0:
        return np.empty(0, dtype=np.float32)

    order = np.argsort(indices, kind="stable")
    sorted_indices = indices[order]
    restore = np.argsort(order, kind="stable")
    chunk_size = max(1, int(chunk_size))

    for path in TRUTH_DATASET_CANDIDATES:
        if path in h5_file:
            ds = h5_file[path]
            if ds.dtype.names and "truth_mttbar" in ds.dtype.names:
                return _read_structured_field_for_indices(ds, "truth_mttbar", sorted_indices, restore, chunk_size)

    for path in ("/TARGETS/truth_mttbar", "/truth_mttbar"):
        if path in h5_file:
            ds = h5_file[path]
            out = np.empty(sorted_indices.shape[0], dtype=np.float32)
            for start in range(0, sorted_indices.shape[0], chunk_size):
                stop = min(start + chunk_size, sorted_indices.shape[0])
                out[start:stop] = np.asarray(ds[sorted_indices[start:stop]], dtype=np.float32)
            return out[restore]

    if target_path not in h5_file:
        raise ValueError(f"Cannot compute truth_mttbar: {target_path} is missing.")
    ds = h5_file[target_path]
    names = ds.dtype.names or ()
    missing = [field for field in TARGET_FIELDS if field not in names]
    if missing:
        raise ValueError(f"Cannot compute truth_mttbar from {target_path}; missing fields: {missing}.")

    out = np.empty(sorted_indices.shape[0], dtype=np.float32)
    for start in range(0, sorted_indices.shape[0], chunk_size):
        stop = min(start + chunk_size, sorted_indices.shape[0])
        chunk_idx = sorted_indices[start:stop]
        physical = np.stack([np.asarray(ds[field][chunk_idx], dtype=np.float32) for field in TARGET_FIELDS], axis=1)
        out[start:stop] = mttbar_from_physical_np(physical, eps=eps)
    return out[restore]


def helicity_angles_np(top_E, top_px, top_py, top_pz, antitop_E, antitop_px, antitop_py, antitop_pz, eps: float = 1.0e-9):
    """
    Return cos(theta*) and phi* for the top direction in the ttbar centre-of-mass frame.

    Convention:
    - Boost the top four-vector into the ttbar centre-of-mass frame.
    - The polar axis is the ttbar lab-frame flight direction (helicity axis).
    - If the ttbar transverse/longitudinal momentum is numerically zero, use the
      lab +z beam axis as the polar axis.
    - phi* is measured around that polar axis from the lab +z axis projected
      perpendicular to it; if that projection is degenerate, lab +x is used.
    """
    top_E = np.asarray(top_E, dtype=np.float64)
    top_p = np.stack([top_px, top_py, top_pz], axis=-1).astype(np.float64)
    tt_E = np.asarray(top_E + antitop_E, dtype=np.float64)
    tt_p = np.stack([top_px + antitop_px, top_py + antitop_py, top_pz + antitop_pz], axis=-1).astype(np.float64)
    beta = tt_p / np.maximum(tt_E[..., None], eps)
    beta2 = np.sum(beta * beta, axis=-1)
    gamma = 1.0 / np.sqrt(np.maximum(1.0 - beta2, eps))
    bp = np.sum(beta * top_p, axis=-1)
    factor = np.where(beta2 > eps, ((gamma - 1.0) * bp / np.maximum(beta2, eps) - gamma * top_E), 0.0)
    top_star = top_p + factor[..., None] * beta
    top_star_norm = np.linalg.norm(top_star, axis=-1)

    axis = tt_p.copy()
    axis_norm = np.linalg.norm(axis, axis=-1)
    axis = np.where(axis_norm[..., None] > eps, axis / np.maximum(axis_norm[..., None], eps), np.array([0.0, 0.0, 1.0]))
    qhat = top_star / np.maximum(top_star_norm[..., None], eps)
    cos_theta = np.clip(np.sum(qhat * axis, axis=-1), -1.0, 1.0)

    beam = np.broadcast_to(np.array([0.0, 0.0, 1.0]), axis.shape).copy()
    x_ref = beam - np.sum(beam * axis, axis=-1)[..., None] * axis
    x_norm = np.linalg.norm(x_ref, axis=-1)
    fallback_x = np.broadcast_to(np.array([1.0, 0.0, 0.0]), axis.shape)
    x_ref = np.where(x_norm[..., None] > eps, x_ref / np.maximum(x_norm[..., None], eps), fallback_x)
    y_ref = np.cross(axis, x_ref)
    phi = np.arctan2(np.sum(qhat * y_ref, axis=-1), np.sum(qhat * x_ref, axis=-1))
    return cos_theta.astype(np.float32), phi.astype(np.float32)


def ttbar_system_from_physical_np(physical, eps: float = 1.0e-6) -> np.ndarray:
    vec = physical_to_fourvectors_np(physical, eps=eps)
    system = compute_ttbar_system_from_fourvectors(
        vec["top_E"],
        vec["top_px"],
        vec["top_py"],
        vec["top_pz"],
        vec["antitop_E"],
        vec["antitop_px"],
        vec["antitop_py"],
        vec["antitop_pz"],
        eps=eps,
    )
    cos_theta, phi_star = helicity_angles_np(
        vec["top_E"],
        vec["top_px"],
        vec["top_py"],
        vec["top_pz"],
        vec["antitop_E"],
        vec["antitop_px"],
        vec["antitop_py"],
        vec["antitop_pz"],
    )
    out = np.empty(np.asarray(physical).shape[:-1] + (8,), dtype=np.float32)
    out[..., 0] = np.log(np.maximum(system["ttbar_m"], eps))
    out[..., 1] = np.log(np.maximum(system["ttbar_pt"], eps))
    out[..., 2] = system["ttbar_y"]
    out[..., 3] = np.sin(system["ttbar_phi"])
    out[..., 4] = np.cos(system["ttbar_phi"])
    out[..., 5] = cos_theta
    out[..., 6] = np.sin(phi_star)
    out[..., 7] = np.cos(phi_star)
    return out


def _basis_from_axis_np(axis: np.ndarray, eps: float = 1.0e-9) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    axis_norm = np.linalg.norm(axis, axis=-1)
    h = np.where(axis_norm[..., None] > eps, axis / np.maximum(axis_norm[..., None], eps), np.array([0.0, 0.0, 1.0]))
    beam = np.broadcast_to(np.array([0.0, 0.0, 1.0]), h.shape).copy()
    e1 = beam - np.sum(beam * h, axis=-1)[..., None] * h
    e1_norm = np.linalg.norm(e1, axis=-1)
    fallback = np.broadcast_to(np.array([1.0, 0.0, 0.0]), h.shape)
    e1 = np.where(e1_norm[..., None] > eps, e1 / np.maximum(e1_norm[..., None], eps), fallback)
    e2 = np.cross(h, e1)
    return h, e1, e2


def ttbar_system_to_physical_np(values, fixed_top_mass: float = 172.5, eps: float = 1.0e-6) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape[-1] != 8:
        raise ValueError(f"Expected ttbar_system values with last dimension 8, got {arr.shape}.")
    M = np.exp(arr[..., 0])
    pt = np.exp(arr[..., 1])
    y = arr[..., 2]
    phi = np.arctan2(arr[..., 3], arr[..., 4])
    cos_theta = np.clip(arr[..., 5], -1.0, 1.0)
    phi_star = np.arctan2(arr[..., 6], arr[..., 7])

    mt = np.sqrt(np.maximum(M * M + pt * pt, 0.0))
    tt_px = pt * np.cos(phi)
    tt_py = pt * np.sin(phi)
    tt_pz = mt * np.sinh(y)
    tt_E = mt * np.cosh(y)
    tt_p = np.stack([tt_px, tt_py, tt_pz], axis=-1)

    h, e1, e2 = _basis_from_axis_np(tt_p)
    sin_theta = np.sqrt(np.maximum(1.0 - cos_theta * cos_theta, 0.0))
    qhat = (
        sin_theta[..., None] * np.cos(phi_star)[..., None] * e1
        + sin_theta[..., None] * np.sin(phi_star)[..., None] * e2
        + cos_theta[..., None] * h
    )
    m_top = float(fixed_top_mass)
    top_E_star = 0.5 * M
    p_star = np.sqrt(np.maximum(top_E_star * top_E_star - m_top * m_top, 0.0))
    top_p_star = p_star[..., None] * qhat
    at_p_star = -top_p_star

    beta = tt_p / np.maximum(tt_E[..., None], eps)
    beta2 = np.sum(beta * beta, axis=-1)
    gamma = 1.0 / np.sqrt(np.maximum(1.0 - beta2, eps))

    def boost_from_cm(p_star_vec):
        bp = np.sum(beta * p_star_vec, axis=-1)
        E = gamma * (top_E_star + bp)
        factor = np.where(beta2 > eps, ((gamma - 1.0) * bp / np.maximum(beta2, eps) + gamma * top_E_star), 0.0)
        p = p_star_vec + factor[..., None] * beta
        return E, p

    top_E, top_p = boost_from_cm(top_p_star)
    at_E, at_p = boost_from_cm(at_p_star)
    out = np.empty(arr.shape[:-1] + (8,), dtype=np.float32)
    for offset, E, p in ((0, top_E, top_p), (4, at_E, at_p)):
        px, py, pz = p[..., 0], p[..., 1], p[..., 2]
        p_t = np.sqrt(np.maximum(px * px + py * py, 0.0))
        out[..., offset + 0] = p_t
        out[..., offset + 1] = np.arcsinh(pz / np.maximum(p_t, eps))
        out[..., offset + 2] = np.arctan2(py, px)
        out[..., offset + 3] = fourvector_mass(E, px, py, pz)
    return out

