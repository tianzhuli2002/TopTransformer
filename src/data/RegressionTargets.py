"""
Lightweight helper utilities for future ttbar 2L top/antitop regression.
This module is intentionally small, import-safe, and pure-Python (numpy).
"""
from typing import Sequence, List
import math
import numpy as np

from src.data.top_regression_truth import ttbar_system_from_physical_np, ttbar_system_to_physical_np
from src.physics.ttbar_system_basis import (
    physical_to_ttbar_system_cms_zmf_np,
    physical_to_ttbar_system_logdelta_s2_np,
    ttbar_system_cms_zmf_to_physical_np,
    ttbar_system_logdelta_s2_to_physical_np,
)

TARGET_COMPONENTS_TTBAR2L_TOP_ANTITOP: List[str] = [
    "top_log_pt",
    "top_eta",
    "top_sin_phi",
    "top_cos_phi",
    "top_log_m",
    "antitop_log_pt",
    "antitop_eta",
    "antitop_sin_phi",
    "antitop_cos_phi",
    "antitop_log_m",
]

TARGET_COMPONENTS_TTBAR2L_TOP_ANTITOP_CARTESIAN_LOGM: List[str] = [
    "top_px",
    "top_py",
    "top_pz",
    "top_log_m",
    "antitop_px",
    "antitop_py",
    "antitop_pz",
    "antitop_log_m",
]

TARGET_COMPONENTS_TTBAR2L_TOP_ANTITOP_CARTESIAN_FIXED_M: List[str] = [
    "top_px",
    "top_py",
    "top_pz",
    "antitop_px",
    "antitop_py",
    "antitop_pz",
]

TARGET_COMPONENTS_TTBAR_SYSTEM: List[str] = [
    "ttbar_log_m",
    "ttbar_log_pt",
    "ttbar_y",
    "ttbar_phi_sin",
    "ttbar_phi_cos",
    "cos_theta_star",
    "phi_star_sin",
    "phi_star_cos",
]

TARGET_COMPONENTS_TTBAR_SYSTEM_LOGDELTA_S2: List[str] = [
    "log_delta_mttbar",
    "y_ttbar",
    "px_ttbar",
    "py_ttbar",
    "log_mtop",
    "log_mantitop",
    "topstar_u",
    "topstar_v",
]

TARGET_COMPONENTS_TTBAR_SYSTEM_CMS_ZMF: List[str] = [
    "px_ttbar",
    "py_ttbar",
    "pz_ttbar",
    "px_topstar",
    "py_topstar",
    "pz_topstar",
    "E_topstar",
    "E_antitopstar",
]

PHYSICAL_COMPONENTS_TTBAR2L_TOP_ANTITOP: List[str] = [
    "top_pt",
    "top_eta",
    "top_phi",
    "top_m",
    "antitop_pt",
    "antitop_eta",
    "antitop_phi",
    "antitop_m",
]

SUPPORTED_TARGET_SOURCES = {
    "partonic_after_fsr",
    "truth_composed_decay_products",
    "reco_truth",
}

SUPPORTED_TARGET_PARAMETERISATIONS = {
    "logpt_eta_sincos_logm": TARGET_COMPONENTS_TTBAR2L_TOP_ANTITOP,
    "cartesian_logm": TARGET_COMPONENTS_TTBAR2L_TOP_ANTITOP_CARTESIAN_LOGM,
    "ttbar_system": TARGET_COMPONENTS_TTBAR_SYSTEM,
    "ttbar_system_logdelta_s2": TARGET_COMPONENTS_TTBAR_SYSTEM_LOGDELTA_S2,
    "ttbar_system_cms_zmf": TARGET_COMPONENTS_TTBAR_SYSTEM_CMS_ZMF,
}


def _normalise_parameterisation(parameterisation: str | None) -> str:
    return str(parameterisation or "logpt_eta_sincos_logm").strip().lower()


def target_components_for_parameterisation(parameterisation) -> List[str]:
    key = _normalise_parameterisation(parameterisation)
    if key not in SUPPORTED_TARGET_PARAMETERISATIONS:
        raise ValueError(
            f"Unsupported target.training_parameterisation: {parameterisation}; "
            f"supported: {sorted(SUPPORTED_TARGET_PARAMETERISATIONS)}"
        )
    return list(SUPPORTED_TARGET_PARAMETERISATIONS[key])


def fixed_top_mass_enabled(target_cfg: dict | None) -> bool:
    if target_cfg is None:
        return False
    fixed_cfg = target_cfg.get("fixed_top_mass", {}) or {}
    return bool(fixed_cfg.get("enabled", False))


def fixed_top_mass_value(target_cfg: dict | None, default: float = 172.5) -> float | None:
    if not fixed_top_mass_enabled(target_cfg):
        return None
    fixed_cfg = target_cfg.get("fixed_top_mass", {}) or {}
    return float(fixed_cfg.get("mass", default))


def target_components_from_config(target_cfg: dict) -> List[str]:
    parameterisation = _normalise_parameterisation(target_cfg.get("training_parameterisation", None))
    if parameterisation == "cartesian_logm" and fixed_top_mass_enabled(target_cfg):
        return list(TARGET_COMPONENTS_TTBAR2L_TOP_ANTITOP_CARTESIAN_FIXED_M)
    return target_components_for_parameterisation(parameterisation)


def validate_target_config(target_cfg: dict) -> None:
    if target_cfg is None:
        raise ValueError("target_cfg must be provided")
    src = target_cfg.get("source", None)
    if src not in SUPPORTED_TARGET_SOURCES:
        raise ValueError(f"Unsupported target.source: {src}; supported: {sorted(SUPPORTED_TARGET_SOURCES)}")
    parameterisation = _normalise_parameterisation(target_cfg.get("training_parameterisation", None))
    components = target_components_from_config(target_cfg)
    if fixed_top_mass_enabled(target_cfg) and parameterisation not in {"cartesian_logm", "ttbar_system"}:
        raise ValueError("dataset.target.fixed_top_mass is currently supported only for cartesian_logm and ttbar_system.")
    scaler = str(target_cfg.get("scaler", "standard")).strip().lower()
    if scaler not in {"standard", "robust_iqr"}:
        raise ValueError("dataset.target.scaler must be one of: standard, robust_iqr.")
    output_dim = target_cfg.get("output_dim", len(components))
    if int(output_dim) != len(components):
        raise ValueError(
            f"dataset.target.output_dim={output_dim} does not match "
            f"target.training_parameterisation={parameterisation!r} dimension {len(components)}."
        )
    if parameterisation == "ttbar_system" and not fixed_top_mass_enabled(target_cfg):
        raise ValueError("dataset.target.training_parameterisation=ttbar_system requires dataset.target.fixed_top_mass.enabled=true.")


def physical_pt_eta_phi_m_to_logpt_eta_sincos_logm(values: Sequence[float], eps: float = 1e-6) -> np.ndarray:
    """Convert physical (pt, eta, phi, m) for top and antitop into training parameterisation.

    Input order expected: [top_pt, top_eta, top_phi, top_m, antitop_pt, antitop_eta, antitop_phi, antitop_m]
    Output order matches TARGET_COMPONENTS_TTBAR2L_TOP_ANTITOP.
    """
    arr = np.asarray(values, dtype=float).reshape(-1)
    if arr.size != 8:
        raise ValueError("Expected 8-element input: top and antitop (pt,eta,phi,m)")
    out = np.empty(10, dtype=float)
    # top
    top_pt, top_eta, top_phi, top_m = arr[0:4]
    out[0] = math.log(max(top_pt, eps))
    out[1] = top_eta
    out[2] = math.sin(top_phi)
    out[3] = math.cos(top_phi)
    out[4] = math.log(max(top_m, eps))
    # antitop
    at_pt, at_eta, at_phi, at_m = arr[4:8]
    out[5] = math.log(max(at_pt, eps))
    out[6] = at_eta
    out[7] = math.sin(at_phi)
    out[8] = math.cos(at_phi)
    out[9] = math.log(max(at_m, eps))
    return out


def physical_pt_eta_phi_m_array_to_logpt_eta_sincos_logm(values, eps: float = 1e-6) -> np.ndarray:
    """Vectorized conversion for arrays shaped (N, 8)."""
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 8:
        raise ValueError("Expected array shaped (N, 8): top and antitop (pt,eta,phi,m)")
    out = np.empty((arr.shape[0], 10), dtype=np.float32)
    out[:, 0] = np.log(np.maximum(arr[:, 0], eps))
    out[:, 1] = arr[:, 1]
    out[:, 2] = np.sin(arr[:, 2])
    out[:, 3] = np.cos(arr[:, 2])
    out[:, 4] = np.log(np.maximum(arr[:, 3], eps))
    out[:, 5] = np.log(np.maximum(arr[:, 4], eps))
    out[:, 6] = arr[:, 5]
    out[:, 7] = np.sin(arr[:, 6])
    out[:, 8] = np.cos(arr[:, 6])
    out[:, 9] = np.log(np.maximum(arr[:, 7], eps))
    return out


def physical_pt_eta_phi_m_to_cartesian_logm(values: Sequence[float], eps: float = 1e-6) -> np.ndarray:
    """Convert physical pt/eta/phi/m top targets to Cartesian momenta plus log mass."""
    arr = np.asarray(values, dtype=float).reshape(-1)
    if arr.size != 8:
        raise ValueError("Expected 8-element input: top and antitop (pt,eta,phi,m)")
    out = np.empty(8, dtype=float)
    top_pt, top_eta, top_phi, top_m = arr[0:4]
    out[0] = top_pt * math.cos(top_phi)
    out[1] = top_pt * math.sin(top_phi)
    out[2] = top_pt * math.sinh(top_eta)
    out[3] = math.log(max(top_m, eps))
    at_pt, at_eta, at_phi, at_m = arr[4:8]
    out[4] = at_pt * math.cos(at_phi)
    out[5] = at_pt * math.sin(at_phi)
    out[6] = at_pt * math.sinh(at_eta)
    out[7] = math.log(max(at_m, eps))
    return out


def physical_pt_eta_phi_m_array_to_cartesian_logm(values, eps: float = 1e-6) -> np.ndarray:
    """Vectorized conversion for arrays shaped (N, 8)."""
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 8:
        raise ValueError("Expected array shaped (N, 8): top and antitop (pt,eta,phi,m)")
    out = np.empty((arr.shape[0], 8), dtype=np.float32)
    out[:, 0] = arr[:, 0] * np.cos(arr[:, 2])
    out[:, 1] = arr[:, 0] * np.sin(arr[:, 2])
    out[:, 2] = arr[:, 0] * np.sinh(arr[:, 1])
    out[:, 3] = np.log(np.maximum(arr[:, 3], eps))
    out[:, 4] = arr[:, 4] * np.cos(arr[:, 6])
    out[:, 5] = arr[:, 4] * np.sin(arr[:, 6])
    out[:, 6] = arr[:, 4] * np.sinh(arr[:, 5])
    out[:, 7] = np.log(np.maximum(arr[:, 7], eps))
    return out


def physical_pt_eta_phi_m_to_cartesian_fixed_m(values: Sequence[float], eps: float = 1e-6) -> np.ndarray:
    """Convert physical pt/eta/phi/m top targets to Cartesian momenta only.

    The mass components are intentionally dropped. Inverse transforms use the
    configured fixed top mass, not the event-level mass stored in the input H5.
    """
    arr = np.asarray(values, dtype=float).reshape(-1)
    if arr.size != 8:
        raise ValueError("Expected 8-element input: top and antitop (pt,eta,phi,m)")
    out = np.empty(6, dtype=float)
    top_pt, top_eta, top_phi = arr[0:3]
    out[0] = top_pt * math.cos(top_phi)
    out[1] = top_pt * math.sin(top_phi)
    out[2] = top_pt * math.sinh(top_eta)
    at_pt, at_eta, at_phi = arr[4:7]
    out[3] = at_pt * math.cos(at_phi)
    out[4] = at_pt * math.sin(at_phi)
    out[5] = at_pt * math.sinh(at_eta)
    return out


def physical_pt_eta_phi_m_array_to_cartesian_fixed_m(values, eps: float = 1e-6) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 8:
        raise ValueError("Expected array shaped (N, 8): top and antitop (pt,eta,phi,m)")
    out = np.empty((arr.shape[0], 6), dtype=np.float32)
    out[:, 0] = arr[:, 0] * np.cos(arr[:, 2])
    out[:, 1] = arr[:, 0] * np.sin(arr[:, 2])
    out[:, 2] = arr[:, 0] * np.sinh(arr[:, 1])
    out[:, 3] = arr[:, 4] * np.cos(arr[:, 6])
    out[:, 4] = arr[:, 4] * np.sin(arr[:, 6])
    out[:, 5] = arr[:, 4] * np.sinh(arr[:, 5])
    return out


def logpt_eta_sincos_logm_to_physical(values: Sequence[float], eps: float = 1e-6) -> np.ndarray:
    """Inverse of the above. Returns physical (pt,eta,phi,m) for top and antitop in same order.
    Input expected length: 10 (training parametrization).
    """
    arr = np.asarray(values, dtype=float).reshape(-1)
    if arr.size != 10:
        raise ValueError("Expected 10-element input in training parametrization")
    out = np.empty(8, dtype=float)
    top_logpt = arr[0]
    out[0] = math.exp(top_logpt) if np.isfinite(top_logpt) else eps
    out[1] = arr[1]
    sin_phi = arr[2]
    cos_phi = arr[3]
    out[2] = math.atan2(sin_phi, cos_phi)
    out[3] = math.exp(arr[4]) if np.isfinite(arr[4]) else eps
    out[4] = math.exp(arr[5]) if np.isfinite(arr[5]) else eps
    out[5] = arr[6]
    sin_phi2 = arr[7]
    cos_phi2 = arr[8]
    out[6] = math.atan2(sin_phi2, cos_phi2)
    out[7] = math.exp(arr[9]) if np.isfinite(arr[9]) else eps
    return out


def logpt_eta_sincos_logm_array_to_physical(values, eps: float = 1e-6) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if arr.shape[-1] != 10:
        raise ValueError(f"Expected last dimension 10 for logpt_eta_sincos_logm values, got shape {arr.shape}.")
    out = np.empty(arr.shape[:-1] + (8,), dtype=np.float32)
    out[..., 0] = np.exp(arr[..., 0])
    out[..., 1] = arr[..., 1]
    out[..., 2] = np.arctan2(arr[..., 2], arr[..., 3])
    out[..., 3] = np.exp(arr[..., 4])
    out[..., 4] = np.exp(arr[..., 5])
    out[..., 5] = arr[..., 6]
    out[..., 6] = np.arctan2(arr[..., 7], arr[..., 8])
    out[..., 7] = np.exp(arr[..., 9])
    return out


def cartesian_logm_to_physical(values: Sequence[float], eps: float = 1e-6) -> np.ndarray:
    """Convert Cartesian momenta plus log mass to physical pt/eta/phi/m order."""
    arr = np.asarray(values, dtype=float).reshape(-1)
    if arr.size != 8:
        raise ValueError("Expected 8-element input in cartesian_logm target basis")
    out = np.empty(8, dtype=float)
    px, py, pz, log_m = arr[0:4]
    pt = math.sqrt(px * px + py * py)
    out[0] = pt
    out[1] = math.asinh(pz / max(pt, eps))
    out[2] = math.atan2(py, px)
    out[3] = math.exp(log_m) if np.isfinite(log_m) else eps
    px, py, pz, log_m = arr[4:8]
    pt = math.sqrt(px * px + py * py)
    out[4] = pt
    out[5] = math.asinh(pz / max(pt, eps))
    out[6] = math.atan2(py, px)
    out[7] = math.exp(log_m) if np.isfinite(log_m) else eps
    return out


def cartesian_logm_array_to_physical(values, eps: float = 1e-6) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if arr.shape[-1] != 8:
        raise ValueError(f"Expected last dimension 8 for cartesian_logm values, got shape {arr.shape}.")
    out = np.empty(arr.shape[:-1] + (8,), dtype=np.float32)
    top_pt = np.sqrt(arr[..., 0] ** 2 + arr[..., 1] ** 2)
    out[..., 0] = top_pt
    out[..., 1] = np.arcsinh(arr[..., 2] / np.maximum(top_pt, eps))
    out[..., 2] = np.arctan2(arr[..., 1], arr[..., 0])
    out[..., 3] = np.exp(arr[..., 3])
    at_pt = np.sqrt(arr[..., 4] ** 2 + arr[..., 5] ** 2)
    out[..., 4] = at_pt
    out[..., 5] = np.arcsinh(arr[..., 6] / np.maximum(at_pt, eps))
    out[..., 6] = np.arctan2(arr[..., 5], arr[..., 4])
    out[..., 7] = np.exp(arr[..., 7])
    return out


def cartesian_fixed_m_to_physical(values: Sequence[float], fixed_top_mass: float = 172.5, eps: float = 1e-6) -> np.ndarray:
    """Convert Cartesian momenta plus a configured fixed mass to physical pt/eta/phi/m order."""
    arr = np.asarray(values, dtype=float).reshape(-1)
    if arr.size != 6:
        raise ValueError("Expected 6-element input in fixed-mass cartesian target basis")
    out = np.empty(8, dtype=float)
    px, py, pz = arr[0:3]
    pt = math.sqrt(px * px + py * py)
    out[0] = pt
    out[1] = math.asinh(pz / max(pt, eps))
    out[2] = math.atan2(py, px)
    out[3] = float(fixed_top_mass)
    px, py, pz = arr[3:6]
    pt = math.sqrt(px * px + py * py)
    out[4] = pt
    out[5] = math.asinh(pz / max(pt, eps))
    out[6] = math.atan2(py, px)
    out[7] = float(fixed_top_mass)
    return out


def cartesian_fixed_m_array_to_physical(values, fixed_top_mass: float = 172.5, eps: float = 1e-6) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if arr.shape[-1] != 6:
        raise ValueError(f"Expected last dimension 6 for fixed-mass cartesian values, got shape {arr.shape}.")
    out = np.empty(arr.shape[:-1] + (8,), dtype=np.float32)
    top_pt = np.sqrt(arr[..., 0] ** 2 + arr[..., 1] ** 2)
    out[..., 0] = top_pt
    out[..., 1] = np.arcsinh(arr[..., 2] / np.maximum(top_pt, eps))
    out[..., 2] = np.arctan2(arr[..., 1], arr[..., 0])
    out[..., 3] = float(fixed_top_mass)
    at_pt = np.sqrt(arr[..., 3] ** 2 + arr[..., 4] ** 2)
    out[..., 4] = at_pt
    out[..., 5] = np.arcsinh(arr[..., 5] / np.maximum(at_pt, eps))
    out[..., 6] = np.arctan2(arr[..., 4], arr[..., 3])
    out[..., 7] = float(fixed_top_mass)
    return out


def physical_to_training(values, parameterisation, eps: float = 1e-6, fixed_top_mass: float | None = None) -> np.ndarray:
    key = _normalise_parameterisation(parameterisation)
    if key == "logpt_eta_sincos_logm":
        return physical_pt_eta_phi_m_to_logpt_eta_sincos_logm(values, eps=eps)
    if key == "cartesian_logm":
        if fixed_top_mass is not None:
            return physical_pt_eta_phi_m_to_cartesian_fixed_m(values, eps=eps)
        return physical_pt_eta_phi_m_to_cartesian_logm(values, eps=eps)
    if key == "ttbar_system":
        return ttbar_system_from_physical_np(np.asarray(values, dtype=np.float32).reshape(1, 8), eps=eps)[0]
    if key == "ttbar_system_logdelta_s2":
        return physical_to_ttbar_system_logdelta_s2_np(np.asarray(values, dtype=np.float32).reshape(1, 8), eps=eps)[0]
    if key == "ttbar_system_cms_zmf":
        return physical_to_ttbar_system_cms_zmf_np(np.asarray(values, dtype=np.float32).reshape(1, 8), eps=eps)[0]
    target_components_for_parameterisation(key)
    raise AssertionError("unreachable")


def physical_array_to_training(values, parameterisation, eps: float = 1e-6, fixed_top_mass: float | None = None) -> np.ndarray:
    key = _normalise_parameterisation(parameterisation)
    if key == "logpt_eta_sincos_logm":
        return physical_pt_eta_phi_m_array_to_logpt_eta_sincos_logm(values, eps=eps)
    if key == "cartesian_logm":
        if fixed_top_mass is not None:
            return physical_pt_eta_phi_m_array_to_cartesian_fixed_m(values, eps=eps)
        return physical_pt_eta_phi_m_array_to_cartesian_logm(values, eps=eps)
    if key == "ttbar_system":
        return ttbar_system_from_physical_np(values, eps=eps)
    if key == "ttbar_system_logdelta_s2":
        return physical_to_ttbar_system_logdelta_s2_np(values, eps=eps)
    if key == "ttbar_system_cms_zmf":
        return physical_to_ttbar_system_cms_zmf_np(values, eps=eps)
    target_components_for_parameterisation(key)
    raise AssertionError("unreachable")


def training_to_physical(values, parameterisation, eps: float = 1e-6, fixed_top_mass: float | None = None) -> np.ndarray:
    key = _normalise_parameterisation(parameterisation)
    if key == "logpt_eta_sincos_logm":
        return logpt_eta_sincos_logm_to_physical(values, eps=eps)
    if key == "cartesian_logm":
        arr = np.asarray(values, dtype=float).reshape(-1)
        if arr.size == 6 or fixed_top_mass is not None:
            return cartesian_fixed_m_to_physical(values, fixed_top_mass=float(fixed_top_mass or 172.5), eps=eps)
        return cartesian_logm_to_physical(values, eps=eps)
    if key == "ttbar_system":
        return ttbar_system_to_physical_np(np.asarray(values, dtype=np.float32).reshape(1, 8), fixed_top_mass=float(fixed_top_mass or 172.5), eps=eps)[0]
    if key == "ttbar_system_logdelta_s2":
        return ttbar_system_logdelta_s2_to_physical_np(np.asarray(values, dtype=np.float32).reshape(1, 8), eps=eps)[0]
    if key == "ttbar_system_cms_zmf":
        return ttbar_system_cms_zmf_to_physical_np(np.asarray(values, dtype=np.float32).reshape(1, 8), eps=eps)[0]
    target_components_for_parameterisation(key)
    raise AssertionError("unreachable")


def training_array_to_physical(values, parameterisation, eps: float = 1e-6, fixed_top_mass: float | None = None) -> np.ndarray:
    key = _normalise_parameterisation(parameterisation)
    if key == "logpt_eta_sincos_logm":
        return logpt_eta_sincos_logm_array_to_physical(values, eps=eps)
    if key == "cartesian_logm":
        arr = np.asarray(values)
        if arr.shape[-1] == 6 or fixed_top_mass is not None:
            return cartesian_fixed_m_array_to_physical(values, fixed_top_mass=float(fixed_top_mass or 172.5), eps=eps)
        return cartesian_logm_array_to_physical(values, eps=eps)
    if key == "ttbar_system":
        return ttbar_system_to_physical_np(values, fixed_top_mass=float(fixed_top_mass or 172.5), eps=eps)
    if key == "ttbar_system_logdelta_s2":
        return ttbar_system_logdelta_s2_to_physical_np(values, eps=eps)
    if key == "ttbar_system_cms_zmf":
        return ttbar_system_cms_zmf_to_physical_np(values, eps=eps)
    target_components_for_parameterisation(key)
    raise AssertionError("unreachable")


def mttbar_from_physical(physical, eps: float = 0.0) -> np.ndarray:
    """Compute m(ttbar) from physical top/antitop pt/eta/phi/m arrays.

    Supports shape (..., 8) and returns shape (...). Units follow the input
    physical four-vector components, normally GeV.
    """
    arr = np.asarray(physical, dtype=np.float64)
    if arr.shape[-1] != 8:
        raise ValueError(f"Expected last dimension 8 for physical ttbar values, got shape {arr.shape}.")

    top_pt, top_eta, top_phi, top_m = arr[..., 0], arr[..., 1], arr[..., 2], arr[..., 3]
    at_pt, at_eta, at_phi, at_m = arr[..., 4], arr[..., 5], arr[..., 6], arr[..., 7]

    top_px = top_pt * np.cos(top_phi)
    top_py = top_pt * np.sin(top_phi)
    top_pz = top_pt * np.sinh(top_eta)
    top_e = np.sqrt(np.maximum(top_px**2 + top_py**2 + top_pz**2 + np.maximum(top_m, eps) ** 2, 0.0))

    at_px = at_pt * np.cos(at_phi)
    at_py = at_pt * np.sin(at_phi)
    at_pz = at_pt * np.sinh(at_eta)
    at_e = np.sqrt(np.maximum(at_px**2 + at_py**2 + at_pz**2 + np.maximum(at_m, eps) ** 2, 0.0))

    mass2 = (top_e + at_e) ** 2 - (top_px + at_px) ** 2 - (top_py + at_py) ** 2 - (top_pz + at_pz) ** 2
    return np.sqrt(np.maximum(mass2, 0.0)).astype(np.float32)


def mttbar_from_training(values, parameterisation, eps: float = 1e-6, fixed_top_mass: float | None = None) -> np.ndarray:
    """Convert training-basis targets to physical four-vectors and compute m(ttbar)."""
    return mttbar_from_physical(training_array_to_physical(values, parameterisation, eps=eps, fixed_top_mass=fixed_top_mass), eps=eps)


if __name__ == "__main__":
    # quick smoke test
    phys = [50.0, 0.3, 1.2, 172.5, 45.0, -0.5, -2.0, 170.0]
    for parameterisation in sorted(SUPPORTED_TARGET_PARAMETERISATIONS):
        tr = physical_to_training(phys, parameterisation)
        back = training_to_physical(tr, parameterisation)
        print("OK", parameterisation, len(tr), len(back))
