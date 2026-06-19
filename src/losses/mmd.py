from __future__ import annotations

import torch


def _subsample_rows(values: torch.Tensor, max_samples: int) -> torch.Tensor:
    if max_samples <= 0:
        raise ValueError("max_samples must be positive.")
    if values.shape[0] <= max_samples:
        return values
    idx = torch.linspace(0, values.shape[0] - 1, steps=max_samples, device=values.device)
    return values[idx.round().long()]


def _pairwise_sqdist(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    x2 = (x * x).sum(dim=1, keepdim=True)
    y2 = (y * y).sum(dim=1, keepdim=True).transpose(0, 1)
    return torch.clamp(x2 + y2 - 2.0 * x @ y.transpose(0, 1), min=0.0)


def multi_kernel_mmd(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    bandwidths: list[float] | tuple[float, ...] = (0.5, 1.0, 2.0, 4.0),
    max_samples: int = 256,
    kernel: str = "rbf_multiscale",
) -> torch.Tensor:
    """Biased multiscale MMD with deterministic subsampling to bound O(N^2) cost."""
    if x.ndim != 2 or y.ndim != 2:
        raise ValueError(f"Expected rank-2 tensors, got x={tuple(x.shape)} y={tuple(y.shape)}.")
    if x.shape[1] != y.shape[1]:
        raise ValueError(f"MMD feature dimensions differ: x={tuple(x.shape)} y={tuple(y.shape)}.")
    if not bandwidths:
        raise ValueError("At least one MMD bandwidth is required.")

    x = _subsample_rows(x, int(max_samples))
    y = _subsample_rows(y, int(max_samples))
    xx = _pairwise_sqdist(x, x)
    yy = _pairwise_sqdist(y, y)
    xy = _pairwise_sqdist(x, y)

    loss = torch.zeros((), device=x.device, dtype=x.dtype)
    kernel = str(kernel).lower()
    if kernel not in {"rbf", "rbf_multiscale", "rq", "rq_multiscale"}:
        raise ValueError(f"Unsupported MMD kernel: {kernel!r}.")
    for bandwidth in bandwidths:
        sigma2 = max(float(bandwidth) ** 2, 1.0e-12)
        if kernel in {"rq", "rq_multiscale"}:
            k_xx = torch.pow(1.0 + xx / sigma2, -1.0)
            k_yy = torch.pow(1.0 + yy / sigma2, -1.0)
            k_xy = torch.pow(1.0 + xy / sigma2, -1.0)
        else:
            gamma = 0.5 / sigma2
            k_xx = torch.exp(-gamma * xx)
            k_yy = torch.exp(-gamma * yy)
            k_xy = torch.exp(-gamma * xy)
        loss = loss + k_xx.mean()
        loss = loss + k_yy.mean()
        loss = loss - 2.0 * k_xy.mean()
    return loss / float(len(bandwidths))
