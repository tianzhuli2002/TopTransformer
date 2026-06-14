from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler

from src.data.top_regression_truth import mttbar_bins

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TailSamplerDiagnostics:
    bin_edges: list[float]
    counts: list[int]
    natural_fractions: list[float]
    target_fractions: list[float]
    expected_sampled_fractions: list[float]
    weight_min: float
    weight_median: float
    weight_max: float
    num_samples: int


def _normalise_edges(values: Sequence[float]) -> list[float]:
    edges = []
    for value in values:
        text = str(value).strip().lower()
        if text in {".inf", "inf", "+inf", "infinity", "+infinity"}:
            edges.append(float("inf"))
        elif text in {"-.inf", "-inf", "-infinity"}:
            edges.append(float("-inf"))
        else:
            edges.append(float(value))
    if len(edges) < 2:
        raise ValueError("tail_sampler.bin_edges must contain at least two edges.")
    if any(not edges[i] < edges[i + 1] for i in range(len(edges) - 1)):
        raise ValueError(f"tail_sampler.bin_edges must be strictly increasing, got {edges}.")
    return edges


def _normalise_fractions(values: Sequence[float], n_bins: int) -> np.ndarray:
    fractions = np.asarray([float(v) for v in values], dtype=np.float64)
    if fractions.shape != (n_bins,):
        raise ValueError(f"tail_sampler.bin_fractions length {fractions.size} != number of bins {n_bins}.")
    if np.any(fractions < 0.0) or not np.isfinite(fractions).all():
        raise ValueError(f"tail_sampler.bin_fractions must be finite non-negative values, got {fractions}.")
    total = float(fractions.sum())
    if total <= 0.0:
        raise ValueError("tail_sampler.bin_fractions must sum to a positive value.")
    return fractions / total


def build_tail_sample_weights(
    truth_mttbar: torch.Tensor | np.ndarray,
    bin_edges: Sequence[float],
    bin_fractions: Sequence[float],
    natural_mixture_fraction: float = 0.0,
    *,
    min_bin_count: int = 1,
) -> tuple[torch.Tensor, TailSamplerDiagnostics]:
    values = np.asarray(truth_mttbar.detach().cpu().numpy() if torch.is_tensor(truth_mttbar) else truth_mttbar, dtype=np.float64).reshape(-1)
    if values.size == 0:
        raise ValueError("Cannot build a tail sampler for an empty training set.")
    valid = np.isfinite(values) & (values > 0.0)
    if not valid.all():
        bad = int((~valid).sum())
        raise ValueError(f"truth_mttbar contains {bad} non-finite or non-positive values.")

    edges = _normalise_edges(bin_edges)
    n_bins = len(edges) - 1
    target = _normalise_fractions(bin_fractions, n_bins)
    mixture = float(natural_mixture_fraction)
    if not 0.0 <= mixture <= 1.0:
        raise ValueError(f"tail_sampler.natural_mixture_fraction must be in [0, 1], got {mixture}.")

    labels = np.asarray(mttbar_bins(values, edges), dtype=np.int64)
    labels = np.clip(labels, 0, n_bins - 1)
    counts = np.bincount(labels, minlength=n_bins).astype(np.int64)
    natural = counts.astype(np.float64) / float(values.size)

    available = counts >= max(1, int(min_bin_count))
    adjusted_target = target.copy()
    if not available.all():
        missing_bins = [idx for idx, ok in enumerate(available) if not ok]
        logger.warning(
            "Tail sampler has empty/underpopulated bins %s for edges %s; setting their target fractions to zero.",
            missing_bins,
            edges,
        )
        adjusted_target[~available] = 0.0
        total = float(adjusted_target.sum())
        if total <= 0.0:
            raise ValueError("No populated bins remain after applying tail_sampler.min_bin_count.")
        adjusted_target /= total

    expected = mixture * natural + (1.0 - mixture) * adjusted_target
    event_weights = expected[labels] / np.maximum(counts[labels].astype(np.float64), 1.0)
    event_weights = np.asarray(event_weights, dtype=np.float64)
    weight_tensor = torch.as_tensor(event_weights, dtype=torch.double)

    diagnostics = TailSamplerDiagnostics(
        bin_edges=edges,
        counts=[int(x) for x in counts.tolist()],
        natural_fractions=[float(x) for x in natural.tolist()],
        target_fractions=[float(x) for x in adjusted_target.tolist()],
        expected_sampled_fractions=[float(x) for x in expected.tolist()],
        weight_min=float(np.min(event_weights)),
        weight_median=float(np.median(event_weights)),
        weight_max=float(np.max(event_weights)),
        num_samples=int(values.size),
    )
    return weight_tensor, diagnostics


def build_tail_weighted_sampler(
    truth_mttbar: torch.Tensor | np.ndarray,
    bin_edges: Sequence[float],
    bin_fractions: Sequence[float],
    natural_mixture_fraction: float,
    replacement: bool,
    seed: int,
    *,
    min_bin_count: int = 1,
    num_samples: int | None = None,
) -> tuple[WeightedRandomSampler, TailSamplerDiagnostics]:
    weights, diagnostics = build_tail_sample_weights(
        truth_mttbar,
        bin_edges,
        bin_fractions,
        natural_mixture_fraction,
        min_bin_count=min_bin_count,
    )
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    sampler = WeightedRandomSampler(
        weights=weights,
        num_samples=int(num_samples or len(weights)),
        replacement=bool(replacement),
        generator=generator,
    )
    return sampler, diagnostics


def log_tail_sampler_diagnostics(diagnostics: TailSamplerDiagnostics, *, prefix: str = "Tail sampler") -> None:
    logger.info(
        "%s diagnostics\n"
        "  bin_edges: %s\n"
        "  counts: %s\n"
        "  natural_fractions: %s\n"
        "  target_fractions: %s\n"
        "  expected_sampled_fractions: %s\n"
        "  sample_weights min/median/max: %.6g / %.6g / %.6g\n"
        "  num_samples: %d",
        prefix,
        diagnostics.bin_edges,
        diagnostics.counts,
        [round(x, 6) for x in diagnostics.natural_fractions],
        [round(x, 6) for x in diagnostics.target_fractions],
        [round(x, 6) for x in diagnostics.expected_sampled_fractions],
        diagnostics.weight_min,
        diagnostics.weight_median,
        diagnostics.weight_max,
        diagnostics.num_samples,
    )

