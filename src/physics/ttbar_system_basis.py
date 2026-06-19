from __future__ import annotations

import math

import numpy as np
import torch


def _is_torch(value) -> bool:
    return torch.is_tensor(value)


def _stack(values, dim: int = -1):
    if any(_is_torch(v) for v in values):
        return torch.stack(values, dim=dim)
    return np.stack(values, axis=dim)


def _where(mask, a, b):
    if _is_torch(mask) or _is_torch(a) or _is_torch(b):
        return torch.where(mask, a, b)
    return np.where(mask, a, b)


def _sqrt(x):
    return torch.sqrt(x) if _is_torch(x) else np.sqrt(x)


def _sin(x):
    return torch.sin(x) if _is_torch(x) else np.sin(x)


def _cos(x):
    return torch.cos(x) if _is_torch(x) else np.cos(x)


def _exp(x):
    return torch.exp(x) if _is_torch(x) else np.exp(x)


def _log(x):
    return torch.log(x) if _is_torch(x) else np.log(x)


def _atan2(y, x):
    return torch.atan2(y, x) if _is_torch(y) or _is_torch(x) else np.arctan2(y, x)


def _sinh(x):
    return torch.sinh(x) if _is_torch(x) else np.sinh(x)


def _cosh(x):
    return torch.cosh(x) if _is_torch(x) else np.cosh(x)


def _asinh(x):
    return torch.asinh(x) if _is_torch(x) else np.arcsinh(x)


def _clamp_min(x, minimum: float):
    return torch.clamp(x, min=float(minimum)) if _is_torch(x) else np.maximum(x, float(minimum))


def _clamp(x, minimum: float | None = None, maximum: float | None = None):
    if _is_torch(x):
        return torch.clamp(x, min=minimum, max=maximum)
    if minimum is None:
        return np.minimum(x, maximum)
    if maximum is None:
        return np.maximum(x, minimum)
    return np.clip(x, minimum, maximum)


def _zeros_like(x):
    return torch.zeros_like(x) if _is_torch(x) else np.zeros_like(x)


def _ones_like(x):
    return torch.ones_like(x) if _is_torch(x) else np.ones_like(x)


def mass(p4, eps: float = 0.0):
    """Invariant mass for four-vectors in (E, px, py, pz) order."""
    m2 = p4[..., 0] ** 2 - p4[..., 1] ** 2 - p4[..., 2] ** 2 - p4[..., 3] ** 2
    return _sqrt(_clamp_min(m2, eps * eps))


def rapidity(p4, eps: float = 1.0e-6):
    e = p4[..., 0]
    pz = p4[..., 3]
    return 0.5 * _log(_clamp_min(e + pz, eps) / _clamp_min(e - pz, eps))


def safe_lambda(M, mt, mtbar):
    return (
        M**4
        + mt**4
        + mtbar**4
        - 2.0 * M**2 * mt**2
        - 2.0 * M**2 * mtbar**2
        - 2.0 * mt**2 * mtbar**2
    )


def boost_p4(p4, beta, eps: float = 1.0e-9):
    """Lorentz boost four-vectors by 3-velocity beta.

    Positive beta boosts a rest-frame vector into a lab frame moving with beta.
    Use -beta to boost lab-frame vectors into that rest frame.
    """
    e = p4[..., 0]
    p = p4[..., 1:4]
    beta2 = (beta * beta).sum(dim=-1) if _is_torch(beta) else np.sum(beta * beta, axis=-1)
    beta2 = _clamp(beta2, minimum=0.0, maximum=1.0 - eps)
    gamma = 1.0 / _sqrt(_clamp_min(1.0 - beta2, eps))
    bp = (beta * p).sum(dim=-1) if _is_torch(beta) else np.sum(beta * p, axis=-1)
    factor = _where(beta2 > eps, (gamma - 1.0) * bp / _clamp_min(beta2, eps) + gamma * e, _zeros_like(e))
    boosted_p = p + factor[..., None] * beta
    boosted_e = gamma * (e + bp)
    return _stack([boosted_e, boosted_p[..., 0], boosted_p[..., 1], boosted_p[..., 2]], dim=-1)


def s2_logmap_encode(n, eps: float = 1.0e-9):
    nx = n[..., 0]
    ny = n[..., 1]
    nz = _clamp(n[..., 2], minimum=-1.0, maximum=1.0)
    r_perp = _sqrt(_clamp_min(nx * nx + ny * ny, 0.0))
    theta = _atan2(r_perp, nz)
    scale = _where(r_perp > eps, theta / _clamp_min(r_perp, eps), _zeros_like(r_perp))
    return _stack([scale * nx, scale * ny], dim=-1)


def s2_logmap_decode(uv, eps: float = 1.0e-9):
    u = uv[..., 0]
    v = uv[..., 1]
    theta = _sqrt(_clamp_min(u * u + v * v, 0.0))
    theta = _clamp(theta, minimum=0.0, maximum=math.pi - eps)
    sin_theta = _sin(theta)
    scale = _where(theta > eps, sin_theta / _clamp_min(theta, eps), _zeros_like(theta))
    nx = scale * u
    ny = scale * v
    nz = _where(theta > eps, _cos(theta), _ones_like(theta))
    return _stack([nx, ny, nz], dim=-1)


def _physical_to_p4(physical, eps: float = 1.0e-6):
    top_pt, top_eta, top_phi, top_m = physical[..., 0], physical[..., 1], physical[..., 2], physical[..., 3]
    at_pt, at_eta, at_phi, at_m = physical[..., 4], physical[..., 5], physical[..., 6], physical[..., 7]

    top_px = top_pt * _cos(top_phi)
    top_py = top_pt * _sin(top_phi)
    top_pz = top_pt * _sinh(top_eta)
    top_e = _sqrt(_clamp_min(top_px**2 + top_py**2 + top_pz**2 + _clamp_min(top_m, eps) ** 2, 0.0))

    at_px = at_pt * _cos(at_phi)
    at_py = at_pt * _sin(at_phi)
    at_pz = at_pt * _sinh(at_eta)
    at_e = _sqrt(_clamp_min(at_px**2 + at_py**2 + at_pz**2 + _clamp_min(at_m, eps) ** 2, 0.0))

    top = _stack([top_e, top_px, top_py, top_pz], dim=-1)
    antitop = _stack([at_e, at_px, at_py, at_pz], dim=-1)
    return top, antitop


def _p4_to_physical(top, antitop, eps: float = 1.0e-6):
    out = []
    for p4 in (top, antitop):
        px = p4[..., 1]
        py = p4[..., 2]
        pz = p4[..., 3]
        pt = _sqrt(_clamp_min(px * px + py * py, 0.0))
        out.extend([pt, _asinh(pz / _clamp_min(pt, eps)), _atan2(py, px), mass(p4, eps=eps)])
    return _stack(out, dim=-1)


def top_antitop_to_ttbar_system_logdelta_s2(top, antitop, eps: float = 1.0e-6):
    """Map top and antitop four-vectors to the 8D log-delta ttbar-system basis."""
    p_tt = top + antitop
    M = mass(p_tt, eps=eps)
    mt = mass(top, eps=eps)
    mtbar = mass(antitop, eps=eps)
    delta = _clamp_min(M - mt - mtbar, 0.0) + float(eps)
    beta = p_tt[..., 1:4] / _clamp_min(p_tt[..., 0], eps)[..., None]
    top_star = boost_p4(top, -beta, eps=eps)
    p_star_vec = top_star[..., 1:4]
    p_star_norm = _sqrt(_clamp_min((p_star_vec * p_star_vec).sum(dim=-1) if _is_torch(p_star_vec) else np.sum(p_star_vec * p_star_vec, axis=-1), 0.0))
    fallback = _stack([_zeros_like(p_star_norm), _zeros_like(p_star_norm), _ones_like(p_star_norm)], dim=-1)
    n = _where((p_star_norm > eps)[..., None], p_star_vec / _clamp_min(p_star_norm, eps)[..., None], fallback)
    uv = s2_logmap_encode(n, eps=eps)
    return _stack(
        [
            _log(delta),
            rapidity(p_tt, eps=eps),
            p_tt[..., 1],
            p_tt[..., 2],
            _log(_clamp_min(mt, eps)),
            _log(_clamp_min(mtbar, eps)),
            uv[..., 0],
            uv[..., 1],
        ],
        dim=-1,
    )


def ttbar_system_logdelta_s2_to_top_antitop(values, eps: float = 1.0e-6):
    """Inverse map from the 8D log-delta basis to top and antitop four-vectors."""
    if values.shape[-1] != 8:
        raise ValueError(f"Expected ttbar_system_logdelta_s2 values with last dimension 8, got {tuple(values.shape)}.")
    log_delta, y, px, py, log_mt, log_mtbar, u, v = [values[..., i] for i in range(8)]
    mt = _exp(log_mt)
    mtbar = _exp(log_mtbar)
    delta = _exp(log_delta)
    M = mt + mtbar + delta
    pt2 = px * px + py * py
    mT = _sqrt(_clamp_min(M * M + pt2, eps * eps))
    E = mT * _cosh(y)
    pz = mT * _sinh(y)
    p_tt = _stack([E, px, py, pz], dim=-1)

    lam = safe_lambda(M, mt, mtbar)
    pstar = _sqrt(_clamp_min(lam, 0.0)) / _clamp_min(2.0 * M, eps)
    e_top_star = (M * M + mt * mt - mtbar * mtbar) / _clamp_min(2.0 * M, eps)
    e_antitop_star = (M * M + mtbar * mtbar - mt * mt) / _clamp_min(2.0 * M, eps)
    n = s2_logmap_decode(_stack([u, v], dim=-1), eps=eps)

    top_star = _stack([e_top_star, pstar * n[..., 0], pstar * n[..., 1], pstar * n[..., 2]], dim=-1)
    antitop_star = _stack([e_antitop_star, -pstar * n[..., 0], -pstar * n[..., 1], -pstar * n[..., 2]], dim=-1)
    beta = p_tt[..., 1:4] / _clamp_min(p_tt[..., 0], eps)[..., None]
    top = boost_p4(top_star, beta, eps=eps)
    antitop = boost_p4(antitop_star, beta, eps=eps)
    return top, antitop


def physical_to_ttbar_system_logdelta_s2(physical, eps: float = 1.0e-6):
    top, antitop = _physical_to_p4(physical, eps=eps)
    return top_antitop_to_ttbar_system_logdelta_s2(top, antitop, eps=eps)


def ttbar_system_logdelta_s2_to_physical(values, eps: float = 1.0e-6):
    top, antitop = ttbar_system_logdelta_s2_to_top_antitop(values, eps=eps)
    return _p4_to_physical(top, antitop, eps=eps)


def physical_to_ttbar_system_logdelta_s2_np(physical, eps: float = 1.0e-6) -> np.ndarray:
    tensor = torch.as_tensor(np.asarray(physical, dtype=np.float64), dtype=torch.float64)
    with torch.no_grad():
        out = physical_to_ttbar_system_logdelta_s2(tensor, eps=eps)
    return out.cpu().numpy().astype(np.float32)


def ttbar_system_logdelta_s2_to_physical_np(values, eps: float = 1.0e-6) -> np.ndarray:
    tensor = torch.as_tensor(np.asarray(values, dtype=np.float64), dtype=torch.float64)
    with torch.no_grad():
        out = ttbar_system_logdelta_s2_to_physical(tensor, eps=eps)
    return out.cpu().numpy().astype(np.float32)


def top_antitop_to_ttbar_system_cms_zmf(top, antitop, eps: float = 1.0e-6):
    """Map top and antitop four-vectors to the CMS-style ttbar ZMF basis."""
    p_tt = top + antitop
    beta = p_tt[..., 1:4] / _clamp_min(p_tt[..., 0], eps)[..., None]
    top_star = boost_p4(top, -beta, eps=eps)
    antitop_star = boost_p4(antitop, -beta, eps=eps)
    return _stack(
        [
            p_tt[..., 1],
            p_tt[..., 2],
            p_tt[..., 3],
            top_star[..., 1],
            top_star[..., 2],
            top_star[..., 3],
            top_star[..., 0],
            antitop_star[..., 0],
        ],
        dim=-1,
    )


def ttbar_system_cms_zmf_to_top_antitop(values, eps: float = 1.0e-6):
    """Inverse map from the CMS-style ttbar ZMF basis to lab-frame four-vectors."""
    if values.shape[-1] != 8:
        raise ValueError(f"Expected ttbar_system_cms_zmf values with last dimension 8, got {tuple(values.shape)}.")
    px_tt, py_tt, pz_tt, px_star, py_star, pz_star, e_top_star, e_antitop_star = [values[..., i] for i in range(8)]
    pstar2 = px_star * px_star + py_star * py_star + pz_star * pz_star
    e_top_star = _sqrt(_clamp_min(e_top_star * e_top_star - pstar2, eps * eps) + pstar2)
    e_antitop_star = _sqrt(_clamp_min(e_antitop_star * e_antitop_star - pstar2, eps * eps) + pstar2)
    m_tt = _clamp_min(e_top_star + e_antitop_star, eps)
    ptt2 = px_tt * px_tt + py_tt * py_tt + pz_tt * pz_tt
    e_tt = _sqrt(_clamp_min(m_tt * m_tt + ptt2, eps * eps))
    beta = _stack([px_tt, py_tt, pz_tt], dim=-1) / _clamp_min(e_tt, eps)[..., None]
    top_star = _stack([e_top_star, px_star, py_star, pz_star], dim=-1)
    antitop_star = _stack([e_antitop_star, -px_star, -py_star, -pz_star], dim=-1)
    top = boost_p4(top_star, beta, eps=eps)
    antitop = boost_p4(antitop_star, beta, eps=eps)
    return top, antitop


def physical_to_ttbar_system_cms_zmf(physical, eps: float = 1.0e-6):
    top, antitop = _physical_to_p4(physical, eps=eps)
    return top_antitop_to_ttbar_system_cms_zmf(top, antitop, eps=eps)


def ttbar_system_cms_zmf_to_physical(values, eps: float = 1.0e-6):
    top, antitop = ttbar_system_cms_zmf_to_top_antitop(values, eps=eps)
    return _p4_to_physical(top, antitop, eps=eps)


def physical_to_ttbar_system_cms_zmf_np(physical, eps: float = 1.0e-6) -> np.ndarray:
    tensor = torch.as_tensor(np.asarray(physical, dtype=np.float64), dtype=torch.float64)
    with torch.no_grad():
        out = physical_to_ttbar_system_cms_zmf(tensor, eps=eps)
    return out.cpu().numpy().astype(np.float32)


def ttbar_system_cms_zmf_to_physical_np(values, eps: float = 1.0e-6) -> np.ndarray:
    tensor = torch.as_tensor(np.asarray(values, dtype=np.float64), dtype=torch.float64)
    with torch.no_grad():
        out = ttbar_system_cms_zmf_to_physical(tensor, eps=eps)
    return out.cpu().numpy().astype(np.float32)
