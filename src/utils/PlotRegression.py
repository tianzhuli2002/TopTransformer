#!/usr/bin/env python3
from __future__ import annotations
import argparse
import json
import logging
from datetime import datetime
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from src.utils.utils import log_memory, resolve_run_output_dir, resolve_runtime_path
logger = logging.getLogger(__name__)
REQUIRED_TRUTH_COLUMNS = {
    "truth_top_m",
    "truth_antitop_m",
    "truth_top_pt",
    "truth_antitop_pt",
    "truth_mttbar",
}
PLOT_QUANTITIES = [
    ("top_m", "truth_top_m", "pred_top_m", "Top mass [GeV]"),
    ("antitop_m", "truth_antitop_m", "pred_antitop_m", "Antitop mass [GeV]"),
    ("top_pt", "truth_top_pt", "pred_top_pt", "Top pT [GeV]"),
    ("antitop_pt", "truth_antitop_pt", "pred_antitop_pt", "Antitop pT [GeV]"),
    ("mttbar", "truth_mttbar", "pred_mttbar", "m(ttbar) [GeV]"),
    ("mttbar_q50", "truth_mttbar", "pred_mttbar_q50", "m(ttbar) q50 [GeV]"),
    ("betaStar", "truth_betaStar", "pred_betaStar", "betaStar"),
]
SCATTER_FILENAMES = {
    "top_m": "top_mass_truth_vs_pred.png",
    "antitop_m": "antitop_mass_truth_vs_pred.png",
    "top_pt": "top_pt_truth_vs_pred.png",
    "antitop_pt": "antitop_pt_truth_vs_pred.png",
    "mttbar": "mttbar_truth_vs_pred.png",
    "mttbar_q50": "mttbar_truth_vs_q50.png",
    "betaStar": "betaStar_truth_vs_pred.png",
}
OVERLAY_FILENAMES = {
    "top_m": "top_mass_truth_pred_overlay.png",
    "antitop_m": "antitop_mass_truth_pred_overlay.png",
    "top_pt": "top_pt_truth_pred_overlay.png",
    "antitop_pt": "antitop_pt_truth_pred_overlay.png",
    "mttbar": "mttbar_truth_pred_overlay.png",
}
RESIDUAL_FILENAMES = {
    "top_m": "top_mass_residual.png",
    "antitop_m": "antitop_mass_residual.png",
    "top_pt": "top_pt_residual.png",
    "antitop_pt": "antitop_pt_residual.png",
    "mttbar": "mttbar_residual.png",
    "mttbar_q50": "mttbar_q50_residual.png",
    "betaStar": "betaStar_residual.png",
}
FLOW_CENTRAL_VS_SAMPLE_MEAN = [
    ("top_pt", "pred_top_pt", "pred_top_pt_sample_mean", "Top pT [GeV]"),
    ("top_eta", "pred_top_eta", "pred_top_eta_sample_mean", "Top eta"),
    ("top_phi", "pred_top_phi", "pred_top_phi_sample_mean", "Top phi"),
    ("top_m", "pred_top_m", "pred_top_m_sample_mean", "Top mass [GeV]"),
    ("antitop_pt", "pred_antitop_pt", "pred_antitop_pt_sample_mean", "Antitop pT [GeV]"),
    ("antitop_eta", "pred_antitop_eta", "pred_antitop_eta_sample_mean", "Antitop eta"),
    ("antitop_phi", "pred_antitop_phi", "pred_antitop_phi_sample_mean", "Antitop phi"),
    ("antitop_m", "pred_antitop_m", "pred_antitop_m_sample_mean", "Antitop mass [GeV]"),
    ("mttbar", "pred_mttbar_component_central", "pred_mttbar_sample_mean", "m(ttbar) [GeV]"),
]
FLOW_CENTRAL_VS_SAMPLE_FILENAMES = {
    "top_pt": "flow_central_vs_sample_mean_top_pt.png",
    "top_eta": "flow_central_vs_sample_mean_top_eta.png",
    "top_phi": "flow_central_vs_sample_mean_top_phi.png",
    "top_m": "flow_central_vs_sample_mean_top_m.png",
    "antitop_pt": "flow_central_vs_sample_mean_antitop_pt.png",
    "antitop_eta": "flow_central_vs_sample_mean_antitop_eta.png",
    "antitop_phi": "flow_central_vs_sample_mean_antitop_phi.png",
    "antitop_m": "flow_central_vs_sample_mean_antitop_m.png",
    "mttbar": "flow_central_vs_sample_mean_mttbar.png",
}
FLOW_CENTRAL_MINUS_SAMPLE_FILENAMES = {
    "top_pt": "flow_central_minus_sample_mean_top_pt.png",
    "top_eta": "flow_central_minus_sample_mean_top_eta.png",
    "top_phi": "flow_central_minus_sample_mean_top_phi.png",
    "top_m": "flow_central_minus_sample_mean_top_m.png",
    "antitop_pt": "flow_central_minus_sample_mean_antitop_pt.png",
    "antitop_eta": "flow_central_minus_sample_mean_antitop_eta.png",
    "antitop_phi": "flow_central_minus_sample_mean_antitop_phi.png",
    "antitop_m": "flow_central_minus_sample_mean_antitop_m.png",
    "mttbar": "flow_central_minus_sample_mean_mttbar.png",
}
OBS_LABELS = {
    "mttbar": r"$m_{t\bar{t}}$",
    "mttbar_q50": r"$m_{t\bar{t}}$ q50",
    "betaStar": r"$\beta^{*}$",
    "top_pt": r"$p_{\mathrm{T}}(t)$",
    "top_eta": r"$\eta(t)$",
    "top_phi": r"$\phi(t)$",
    "top_m": r"$m(t)$",
    "antitop_pt": r"$p_{\mathrm{T}}(\bar{t})$",
    "antitop_eta": r"$\eta(\bar{t})$",
    "antitop_phi": r"$\phi(\bar{t})$",
    "antitop_m": r"$m(\bar{t})$",
}
DIRECT_LIMITS = {
    "top_m": (165.0, 180.0),
    "antitop_m": (165.0, 180.0),
    "betaStar": (0.0, 1.0),
}
RESIDUAL_LIMITS = {
    "top_m": (-100.0, 100.0),
    "antitop_m": (-100.0, 100.0),
    "top_pt": (-250.0, 250.0),
    "antitop_pt": (-250.0, 250.0),
    "mttbar": (-500.0, 500.0),
    "mttbar_q50": (-500.0, 500.0),
    "betaStar": (-0.5, 0.5),
}
FLOW_DIFF_LIMITS = {
    "top_m": (-100.0, 100.0),
    "antitop_m": (-100.0, 100.0),
    "top_pt": (-250.0, 250.0),
    "antitop_pt": (-250.0, 250.0),
    "top_eta": (-1.0, 1.0),
    "antitop_eta": (-1.0, 1.0),
    "top_phi": (-1.0, 1.0),
    "antitop_phi": (-1.0, 1.0),
    "mttbar": (-500.0, 500.0),
}
FLOW_DIFF_EXTRA_BINS = 10
def obs_label(quantity: str) -> str:
    return OBS_LABELS.get(quantity, quantity)
def residual_label(quantity: str, label: str) -> str:
    if quantity in OBS_LABELS:
        unit = "" if quantity in {"betaStar", "top_eta", "antitop_eta", "top_phi", "antitop_phi"} else r" [GeV]"
        return rf"{obs_label(quantity)} pred $-$ truth{unit}"
    return f"Predicted - truth {label}"
def central_minus_sample_label(quantity: str, label: str) -> str:
    if quantity in OBS_LABELS:
        unit = "" if quantity in {"betaStar", "top_eta", "antitop_eta", "top_phi", "antitop_phi"} else r" [GeV]"
        return rf"{obs_label(quantity)} central $-$ sample mean{unit}"
    return f"Flow central - physical sample mean {label}"
def apply_grid(ax) -> None:
    ax.grid(True, which="major", linestyle=":", linewidth=0.8, alpha=0.38)
    ax.grid(True, which="minor", linestyle=":", linewidth=0.5, alpha=0.18)
    ax.minorticks_on()
    ax.set_axisbelow(True)
def finite(values) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    return arr[np.isfinite(arr)]
def valid_mask(values, quantity: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    mask = np.isfinite(arr)
    if quantity in {"top_m", "antitop_m", "mttbar", "mttbar_q50"} or quantity.endswith("_m"):
        mask &= arr > 0.0
    elif quantity == "betaStar":
        mask &= (arr >= 0.0) & (arr < 1.0)
    elif quantity.endswith("_pt"):
        mask &= arr > 0.0
    elif quantity.endswith("_resolution"):
        if quantity == "betaStar_resolution":
            mask &= np.abs(arr) < 2.0
        else:
            mask &= np.abs(arr) < 1.0e7
    return mask
def density(counts: np.ndarray, bins: np.ndarray) -> np.ndarray:
    total = np.sum(counts)
    if total <= 0:
        return counts.astype(np.float64)
    widths = np.diff(bins)
    return counts.astype(np.float64) / total / widths
def draw_density(ax, bins, dens, label=None, style=None, fill=False) -> None:
    kwargs = dict(style or {})
    if fill:
        ax.stairs(dens, bins, baseline=0, fill=True, label=label, **kwargs)
    else:
        ax.stairs(dens, bins, label=label, **kwargs)
def choose_bins(values, requested_bins, min_bins=15, adaptive=True, min_events_per_bin=200) -> int:
    vals = finite(values)
    requested = 40 if requested_bins is None else int(requested_bins)
    requested = max(int(min_bins), requested)
    if not bool(adaptive):
        return requested
    n_finite = int(vals.size)
    adaptive_bins = int(np.floor(n_finite / max(int(min_events_per_bin), 1)))
    return int(np.clip(adaptive_bins, int(min_bins), requested))
def unique_edges(parts: list[np.ndarray]) -> np.ndarray:
    edges = np.unique(np.concatenate(parts))
    return edges[np.isfinite(edges)]
def default_range(quantity: str) -> tuple[float, float] | None:
    if quantity in DIRECT_LIMITS:
        return DIRECT_LIMITS[quantity]
    if quantity in RESIDUAL_LIMITS:
        return RESIDUAL_LIMITS[quantity]
    if quantity == "mttbar":
        return (200.0, 2000.0)
    if quantity in {"top_pt", "antitop_pt"}:
        return (0.0, 1000.0)
    if quantity.endswith("_pt"):
        return (0.0, 300.0)
    if quantity.endswith("_eta"):
        return (-5.0, 5.0)
    if quantity.endswith("_phi"):
        return (-np.pi, np.pi)
    if quantity.endswith("_m"):
        return (0.0, 300.0)
    return None
def adaptive_edges(quantity: str, requested_bins: int = 40) -> np.ndarray:
    if quantity == "mttbar":
        return unique_edges(
            [
                np.arange(200, 800, 50),
                np.arange(800, 1400, 100),
                np.arange(1400, 2000 + 1, 500),
            ]
        )
    if quantity in {"top_m", "antitop_m"}:
        return np.linspace(165.0, 180.0, max(16, int(requested_bins)) + 1)
    if quantity == "betaStar":
        return unique_edges(
            [
                np.arange(0.0, 0.10, 0.025),
                np.arange(0.10, 0.90, 0.05),
                np.arange(0.90, 1.0 + 1.0e-9, 0.025),
            ]
        )
    if quantity in {"top_pt", "antitop_pt"}:
        return unique_edges(
            [
                np.arange(0, 300, 50),
                np.arange(300, 700, 100),
                np.arange(700, 1000 + 1, 150),
            ]
        )
    if quantity in {"top_m_resolution", "antitop_m_resolution"}:
        return unique_edges(
            [
                np.arange(-100, -50, 25),
                np.arange(-50, 50, 10),
                np.arange(50, 100 + 1, 25),
            ]
        )
    if quantity in {"top_pt_resolution", "antitop_pt_resolution"}:
        return unique_edges(
            [
                np.arange(-250, -100, 75),
                np.arange(-100, 100, 20),
                np.arange(100, 250 + 1, 75),
            ]
        )
    if quantity in {"mttbar_resolution", "mttbar_q50_resolution"}:
        return unique_edges(
            [
                np.arange(-500, -300, 150),
                np.arange(-300, -100, 100),
                np.arange(-200, 200, 25),
                np.arange(100, 300, 100),
                np.arange(300, 500 + 1, 150),
            ]
        )
    if quantity == "betaStar_resolution":
        return unique_edges(
            [
                np.arange(-0.5, -0.2, 0.075),
                np.arange(-0.2, 0.2, 0.025),
                np.arange(0.2, 0.5 + 1.0e-9, 0.075),
            ]
        )
    range_ = default_range(quantity)
    if range_ is not None:
        return np.linspace(range_[0], range_[1], int(requested_bins) + 1)
    return np.linspace(0.0, 1.0, int(requested_bins) + 1)
def bin_edges_for_values(
    values: np.ndarray,
    quantity: str,
    *,
    bins: int,
    min_bins: int,
    adaptive_binning: bool,
    adaptive_bin_min_events: int,
    xlim: tuple[float, float] | None = None,
) -> np.ndarray:
    if xlim is not None:
        n_bins = choose_bins(
            values,
            bins,
            min_bins=min_bins,
            adaptive=adaptive_binning,
            min_events_per_bin=adaptive_bin_min_events,
        )
        return np.linspace(float(xlim[0]), float(xlim[1]), int(n_bins) + 1)
    if adaptive_binning:
        edges = adaptive_edges(quantity, requested_bins=bins)
        if edges is not None and edges.size >= 2:
            return edges
    range_ = default_range(quantity)
    if range_ is None:
        vals = finite(values)
        if vals.size:
            range_ = (float(np.nanmin(vals)), float(np.nanmax(vals)))
        else:
            range_ = (0.0, 1.0)
    n_bins = choose_bins(
        values,
        bins,
        min_bins=min_bins,
        adaptive=adaptive_binning,
        min_events_per_bin=adaptive_bin_min_events,
    )
    return np.linspace(float(range_[0]), float(range_[1]), int(n_bins) + 1)
def _finite(values: np.ndarray) -> np.ndarray:
    return finite(values)
def _common_bin_edges(values_list: list[np.ndarray], bins: int, xlim: tuple[float, float] | None = None) -> np.ndarray | None:
    if xlim is not None:
        return np.linspace(float(xlim[0]), float(xlim[1]), int(bins) + 1)
    finite_values = [_finite(values) for values in values_list]
    combined = (
        np.concatenate([values for values in finite_values if values.size])
        if any(values.size for values in finite_values)
        else np.asarray([])
    )
    if combined.size == 0:
        return None
    low = float(np.nanmin(combined))
    high = float(np.nanmax(combined))
    if not np.isfinite(low) or not np.isfinite(high) or low >= high:
        return None
    return np.linspace(low, high, int(bins) + 1)
def _ratio_limits(ax, ratio_ylim) -> None:
    if ratio_ylim is None:
        return
    try:
        low, high = float(ratio_ylim[0]), float(ratio_ylim[1])
    except Exception:
        return
    if np.isfinite(low) and np.isfinite(high) and low < high:
        ax.set_ylim(low, high)
def _stats(values: np.ndarray) -> dict[str, float | int]:
    vals = finite(values)
    if vals.size == 0:
        return {
            "n": 0,
            "mean": np.nan,
            "median": np.nan,
            "std": np.nan,
            "rms": np.nan,
            "mae": np.nan,
            "p16": np.nan,
            "p84": np.nan,
        }
    return {
        "n": int(vals.size),
        "mean": float(np.mean(vals)),
        "median": float(np.median(vals)),
        "std": float(np.std(vals)),
        "rms": float(np.sqrt(np.mean(vals * vals))),
        "mae": float(np.mean(np.abs(vals))),
        "p16": float(np.percentile(vals, 16)),
        "p84": float(np.percentile(vals, 84)),
    }
def _stats_label(values: np.ndarray, *, unit: str = "") -> str:
    stats = _stats(values)
    if stats["n"] == 0:
        return "no valid entries"
    suffix = f" {unit}" if unit else ""
    return (
        rf"$\mu$={stats['mean']:.3g}{suffix}, "
        rf"$\sigma$={stats['std']:.3g}{suffix}, "
        rf"MAE={stats['mae']:.3g}{suffix}"
    )
def _finite_pair(frame: pd.DataFrame, truth_col: str, pred_col: str) -> tuple[np.ndarray, np.ndarray]:
    truth = frame[truth_col].to_numpy(dtype=np.float64)
    pred = frame[pred_col].to_numpy(dtype=np.float64)
    mask = np.isfinite(truth) & np.isfinite(pred)
    return truth[mask], pred[mask]
def _downsample_pair(truth: np.ndarray, pred: np.ndarray, max_points: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    if max_points <= 0 or truth.size <= max_points:
        return truth, pred
    rng = np.random.default_rng(seed)
    indices = rng.choice(truth.size, size=max_points, replace=False)
    return truth[indices], pred[indices]
def _plot_truth_vs_pred(
    truth: np.ndarray,
    pred: np.ndarray,
    *,
    quantity: str,
    label: str,
    output_path: Path,
    max_scatter_points: int,
    point_size: float,
    point_alpha: float,
) -> None:
    plot_truth, plot_pred = _downsample_pair(truth, pred, int(max_scatter_points))
    fig, ax = plt.subplots(figsize=(6.5, 6.0), dpi=150)
    ax.scatter(plot_truth, plot_pred, s=point_size, alpha=point_alpha, linewidths=0)
    fixed = DIRECT_LIMITS.get(quantity)
    if fixed is not None:
        min_value, max_value = fixed
    elif truth.size:
        min_value = float(np.nanmin([np.nanmin(truth), np.nanmin(pred)]))
        max_value = float(np.nanmax([np.nanmax(truth), np.nanmax(pred)]))
    else:
        min_value, max_value = 0.0, 1.0
    if np.isfinite(min_value) and np.isfinite(max_value) and min_value < max_value:
        ax.plot([min_value, max_value], [min_value, max_value], color="black", linewidth=1.0)
        ax.set_xlim(min_value, max_value)
        ax.set_ylim(min_value, max_value)
    ax.set_xlabel(f"Truth {obs_label(quantity) if quantity in OBS_LABELS else label}")
    ax.set_ylabel(f"Predicted {obs_label(quantity) if quantity in OBS_LABELS else label}")
    ax.set_title(f"{obs_label(quantity) if quantity in OBS_LABELS else label}: truth vs prediction", pad=8)
    apply_grid(ax)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
def _plot_residual(
    truth: np.ndarray,
    pred: np.ndarray,
    *,
    quantity: str,
    label: str,
    output_path: Path,
    bins: int,
    min_bins: int,
    adaptive_binning: bool,
    adaptive_bin_min_events: int,
    residual_quantile_low: float,
    residual_quantile_high: float,
    xlim: tuple[float, float] | None = None,
) -> None:
    residual = pred - truth
    resolution_quantity = f"{quantity}_resolution"
    if xlim is None and residual.size:
        lower = float(np.nanquantile(residual, residual_quantile_low))
        upper = float(np.nanquantile(residual, residual_quantile_high))
        if np.isfinite(lower) and np.isfinite(upper) and lower < upper:
            xlim = (lower, upper)
    edges = bin_edges_for_values(
        residual,
        resolution_quantity,
        bins=bins,
        min_bins=min_bins,
        adaptive_binning=adaptive_binning,
        adaptive_bin_min_events=adaptive_bin_min_events,
        xlim=xlim,
    )
    hist_mask = np.isfinite(residual) & (residual >= edges[0]) & (residual <= edges[-1])
    vals = residual[hist_mask]
    counts, _ = np.histogram(vals, bins=edges)
    dens = density(counts, edges)
    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=150)
    draw_density(
        ax,
        edges,
        dens,
        label=_stats_label(vals, unit="GeV" if quantity != "betaStar" else ""),
        style={"color": "tab:blue", "alpha": 0.45},
        fill=True,
    )
    draw_density(
        ax,
        edges,
        dens,
        style={"color": "tab:blue", "linewidth": 1.7, "alpha": 1.0},
        fill=False,
    )
    ax.axvline(0.0, color="black", linestyle="--", linewidth=0.9)
    if xlim is not None:
        ax.set_xlim(*xlim)
    ax.set_xlabel(residual_label(quantity, label))
    ax.set_ylabel("Norm. density / unit")
    ax.set_title(f"{obs_label(quantity) if quantity in OBS_LABELS else label} residual", pad=8)
    apply_grid(ax)
    ax.legend(frameon=True, fontsize=9, loc="upper right", framealpha=0.85, facecolor="white", edgecolor="none")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
def _plot_truth_pred_overlay(
    truth: np.ndarray,
    pred: np.ndarray,
    *,
    quantity: str,
    label: str,
    output_path: Path,
    bins: int,
    min_bins: int,
    adaptive_binning: bool,
    adaptive_bin_min_events: int,
    ratio_panel: bool,
    ratio_ylim,
) -> None:
    fixed = DIRECT_LIMITS.get(quantity)
    combined = np.concatenate([truth, pred]) if truth.size and pred.size else truth if truth.size else pred
    edges = bin_edges_for_values(
        combined,
        quantity,
        bins=bins,
        min_bins=min_bins,
        adaptive_binning=adaptive_binning,
        adaptive_bin_min_events=adaptive_bin_min_events,
        xlim=fixed,
    )
    if edges is None or edges.size < 2:
        return
    if ratio_panel:
        fig, (ax, ratio_ax) = plt.subplots(
            2,
            1,
            figsize=(7.2, 6.0),
            dpi=150,
            sharex=True,
            gridspec_kw={"height_ratios": [3, 1], "hspace": 0.06},
        )
    else:
        fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=150)
        ratio_ax = None
    truth_vals = truth[np.isfinite(truth) & (truth >= edges[0]) & (truth <= edges[-1])]
    pred_vals = pred[np.isfinite(pred) & (pred >= edges[0]) & (pred <= edges[-1])]
    truth_counts, _ = np.histogram(truth_vals, bins=edges)
    pred_counts, _ = np.histogram(pred_vals, bins=edges)
    if truth_vals.size:
        draw_density(
            ax,
            edges,
            density(truth_counts, edges),
            label="Truth",
            style={"color": "0.25", "alpha": 0.22},
            fill=True,
        )
    if pred_vals.size:
        draw_density(
            ax,
            edges,
            density(pred_counts, edges),
            label=f"Predicted ({_stats_label(pred_vals, unit='GeV' if quantity != 'betaStar' else '')})",
            style={"color": "tab:blue", "linewidth": 1.7},
            fill=False,
        )
    if ratio_ax is not None and truth_vals.size and pred_vals.size:
        truth_dens = density(truth_counts, edges)
        pred_dens = density(pred_counts, edges)
        ratio = np.divide(
            pred_dens,
            truth_dens,
            out=np.full_like(pred_dens, np.nan, dtype=np.float64),
            where=truth_dens > 0,
        )
        centres = 0.5 * (edges[:-1] + edges[1:])
        ratio_ax.step(centres, ratio, where="mid", color="tab:blue", linewidth=1.3)
        ratio_ax.axhline(1.0, color="black", linestyle="--", linewidth=0.9)
        ratio_ax.set_ylabel("Pred / truth")
        ratio_ax.set_xlabel(obs_label(quantity) if quantity in OBS_LABELS else label)
        apply_grid(ratio_ax)
        _ratio_limits(ratio_ax, ratio_ylim)
    ax.set_xlabel(obs_label(quantity) if quantity in OBS_LABELS else label)
    ax.set_ylabel("Norm. density / unit")
    ax.set_title(f"{obs_label(quantity) if quantity in OBS_LABELS else label}: truth vs prediction", pad=8)
    apply_grid(ax)
    ax.legend(frameon=True, fontsize=8, loc="upper right", framealpha=0.85, facecolor="white", edgecolor="none")
    if ratio_ax is not None:
        ax.set_xlabel("")
        ax.tick_params(labelbottom=False)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
def _plot_central_vs_sample_mean(
    central: np.ndarray,
    sample_mean: np.ndarray,
    *,
    quantity: str,
    label: str,
    output_path: Path,
    max_scatter_points: int,
    point_size: float,
    point_alpha: float,
) -> None:
    central_plot, sample_plot = _downsample_pair(central, sample_mean, int(max_scatter_points))
    fig, ax = plt.subplots(figsize=(6.5, 6.0), dpi=150)
    ax.scatter(central_plot, sample_plot, s=point_size, alpha=point_alpha, linewidths=0)
    fixed = DIRECT_LIMITS.get(quantity)
    if fixed is not None:
        min_value, max_value = fixed
    elif central.size:
        min_value = float(np.nanmin([np.nanmin(central), np.nanmin(sample_mean)]))
        max_value = float(np.nanmax([np.nanmax(central), np.nanmax(sample_mean)]))
    else:
        min_value, max_value = 0.0, 1.0
    if np.isfinite(min_value) and np.isfinite(max_value) and min_value < max_value:
        ax.plot([min_value, max_value], [min_value, max_value], color="black", linewidth=1.0)
        ax.set_xlim(min_value, max_value)
        ax.set_ylim(min_value, max_value)
    label_text = obs_label(quantity) if quantity in OBS_LABELS else label
    ax.set_xlabel(f"Flow central {label_text}")
    ax.set_ylabel(f"Physical sample mean {label_text}")
    ax.set_title(f"{label_text}: central vs sample mean", pad=8)
    apply_grid(ax)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
def _plot_central_minus_sample_mean(
    central: np.ndarray,
    sample_mean: np.ndarray,
    *,
    quantity: str,
    label: str,
    output_path: Path,
    bins: int,
    min_bins: int,
    adaptive_binning: bool,
    adaptive_bin_min_events: int,
    residual_quantile_low: float,
    residual_quantile_high: float,
) -> None:
    diff = central - sample_mean
    xlim = FLOW_DIFF_LIMITS.get(quantity)
    if xlim is None and diff.size:
        lower = float(np.nanquantile(diff, residual_quantile_low))
        upper = float(np.nanquantile(diff, residual_quantile_high))
        if np.isfinite(lower) and np.isfinite(upper) and lower < upper:
            xlim = (lower, upper)
    resolution_quantity = f"{quantity}_resolution"
    edges = bin_edges_for_values(
        diff,
        resolution_quantity,
        bins=int(bins) + FLOW_DIFF_EXTRA_BINS,
        min_bins=min_bins,
        adaptive_binning=adaptive_binning,
        adaptive_bin_min_events=adaptive_bin_min_events,
        xlim=xlim,
    )
    hist_mask = np.isfinite(diff) & (diff >= edges[0]) & (diff <= edges[-1])
    vals = diff[hist_mask]
    counts, _ = np.histogram(vals, bins=edges)
    dens = density(counts, edges)
    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=150)
    draw_density(
        ax,
        edges,
        dens,
        label=_stats_label(vals, unit="GeV" if quantity not in {"top_eta", "antitop_eta", "top_phi", "antitop_phi"} else ""),
        style={"color": "tab:blue", "alpha": 0.45},
        fill=True,
    )
    draw_density(
        ax,
        edges,
        dens,
        style={"color": "tab:blue", "linewidth": 1.7},
        fill=False,
    )
    ax.axvline(0.0, color="black", linestyle="--", linewidth=0.9)
    if xlim is not None:
        ax.set_xlim(*xlim)
    ax.set_xlabel(central_minus_sample_label(quantity, label))
    ax.set_ylabel("Norm. density / unit")
    ax.set_title(f"{obs_label(quantity) if quantity in OBS_LABELS else label}: central - sample mean", pad=8)
    apply_grid(ax)
    ax.legend(frameon=True, fontsize=9, loc="upper right", framealpha=0.85, facecolor="white", edgecolor="none")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
def _append_flow_central_vs_sample_mean_checks(frame: pd.DataFrame, rows: list[dict[str, object]]) -> None:
    for quantity, central_col, sample_col, _label in FLOW_CENTRAL_VS_SAMPLE_MEAN:
        if not {central_col, sample_col}.issubset(frame.columns):
            continue
        central = frame[central_col].to_numpy(dtype=np.float64)
        sample_mean = frame[sample_col].to_numpy(dtype=np.float64)
        mask = np.isfinite(central) & np.isfinite(sample_mean)
        if not mask.any():
            continue
        central = central[mask]
        sample_mean = sample_mean[mask]
        diff = central - sample_mean
        response = central / sample_mean
        finite_response = response[np.isfinite(response)]
        rows.append(
            {
                "quantity": f"flow_central_minus_sample_mean_{quantity}",
                "n": int(diff.size),
                "truth_mean": np.nan,
                "pred_mean": float(np.mean(central)),
                "sample_mean_mean": float(np.mean(sample_mean)),
                "residual_mean": float(np.mean(diff)),
                "residual_median": float(np.median(diff)),
                "residual_std": float(np.std(diff)),
                "residual_rms": float(np.sqrt(np.mean(diff * diff))),
                "residual_p16": float(np.percentile(diff, 16)),
                "residual_p84": float(np.percentile(diff, 84)),
                "mae": float(np.mean(np.abs(diff))),
                "rmse": float(np.sqrt(np.mean(diff**2))),
                "response_mean": float(np.mean(finite_response)) if finite_response.size else np.nan,
            }
        )
def _plot_flow_mttbar_spectrum(
    frame: pd.DataFrame,
    *,
    output_dir: Path,
    bins: int,
    min_bins: int,
    adaptive_binning: bool,
    adaptive_bin_min_events: int,
    ratio_panel: bool,
    ratio_ylim,
    max_sample_values: int,
) -> str | None:
    required = {"truth_mttbar", "pred_mttbar", "pred_mttbar_sample_mean"}
    if not required.issubset(frame.columns):
        return None
    truth = frame["truth_mttbar"].to_numpy(dtype=np.float64)
    central_col = "pred_mttbar_component_central" if "pred_mttbar_component_central" in frame.columns else "pred_mttbar"
    central = frame[central_col].to_numpy(dtype=np.float64)
    sample_mean = frame["pred_mttbar_sample_mean"].to_numpy(dtype=np.float64)
    q50 = frame["pred_mttbar_q50"].to_numpy(dtype=np.float64) if "pred_mttbar_q50" in frame.columns else None
    aux = frame["pred_aux_mttbar"].to_numpy(dtype=np.float64) if "pred_aux_mttbar" in frame.columns else None
    finite_truth = truth[np.isfinite(truth)]
    finite_central = central[np.isfinite(central)]
    finite_sample_mean = sample_mean[np.isfinite(sample_mean)]
    finite_q50 = q50[np.isfinite(q50)] if q50 is not None else np.asarray([], dtype=np.float64)
    finite_aux = aux[np.isfinite(aux)] if aux is not None else np.asarray([], dtype=np.float64)
    raw_samples = None
    samples_path = output_dir / "flow_samples.npz"
    if samples_path.exists():
        try:
            with np.load(samples_path) as payload:
                if "samples_mttbar" in payload:
                    raw_samples = np.asarray(payload["samples_mttbar"], dtype=np.float64).reshape(-1)
                    raw_samples = raw_samples[np.isfinite(raw_samples)]
                    if raw_samples.size > max_sample_values:
                        rng = np.random.default_rng(42)
                        raw_samples = raw_samples[rng.choice(raw_samples.size, size=max_sample_values, replace=False)]
        except Exception:
            logger.exception("Failed to read optional flow sample file %s; continuing without raw sample spectrum.", samples_path)
            raw_samples = None
    output_path = output_dir / "mttbar_spectrum_truth_vs_flow.png"
    all_values = np.concatenate([finite_truth, finite_central, finite_sample_mean, finite_q50, finite_aux])
    edges = bin_edges_for_values(
        all_values,
        "mttbar",
        bins=bins,
        min_bins=min_bins,
        adaptive_binning=adaptive_binning,
        adaptive_bin_min_events=adaptive_bin_min_events,
        xlim=default_range("mttbar"),
    )
    if ratio_panel:
        fig, (ax, ratio_ax) = plt.subplots(
            2,
            1,
            figsize=(7.4, 6.0),
            dpi=150,
            sharex=True,
            gridspec_kw={"height_ratios": [3, 1], "hspace": 0.06},
        )
    else:
        fig, ax = plt.subplots(figsize=(7.4, 4.8), dpi=150)
        ratio_ax = None
    specs = [
        ("Truth", finite_truth, "0.25", "-", 0.25, True),
        ("Central", finite_central, "tab:blue", "-", 1.0, False),
        ("Sample mean", finite_sample_mean, "tab:green", "-", 1.0, False),
        ("mttbar q50", finite_q50, "tab:red", "-", 1.0, False),
        ("Aux", finite_aux, "tab:purple", "-", 1.0, False),
    ]
    truth_counts = None
    for spec_label, values, color, linestyle, alpha, fill in specs:
        values = values[np.isfinite(values) & (values >= edges[0]) & (values <= edges[-1])]
        if not values.size:
            continue
        counts, _ = np.histogram(values, bins=edges)
        dens = density(counts, edges)
        if spec_label == "Truth":
            truth_counts = counts
            draw_density(ax, edges, dens, label=spec_label, style={"color": color, "alpha": alpha}, fill=True)
        else:
            draw_density(
                ax,
                edges,
                dens,
                label=spec_label,
                style={"color": color, "linestyle": linestyle, "linewidth": 1.5, "alpha": alpha},
                fill=False,
            )
    if raw_samples is not None and raw_samples.size:
        raw_samples = raw_samples[(raw_samples >= edges[0]) & (raw_samples <= edges[-1])]
        raw_counts, _ = np.histogram(raw_samples, bins=edges)
        draw_density(
            ax,
            edges,
            density(raw_counts, edges),
            label="Raw samples",
            style={"color": "tab:orange", "linewidth": 1.1},
            fill=False,
        )
    if ratio_ax is not None and truth_counts is not None and np.any(truth_counts > 0):
        truth_dens = density(truth_counts, edges)
        ratio_specs = [
            ("Central", finite_central, "tab:blue"),
            ("Sample mean", finite_sample_mean, "tab:green"),
            ("q50", finite_q50, "tab:red"),
            ("Aux", finite_aux, "tab:purple"),
        ]
        centres = 0.5 * (edges[:-1] + edges[1:])
        for _label, values, color in ratio_specs:
            values = values[np.isfinite(values) & (values >= edges[0]) & (values <= edges[-1])]
            if not values.size:
                continue
            pred_counts, _ = np.histogram(values, bins=edges)
            pred_dens = density(pred_counts, edges)
            ratio = np.divide(
                pred_dens,
                truth_dens,
                out=np.full_like(pred_dens, np.nan, dtype=np.float64),
                where=truth_dens > 0,
            )
            ratio_ax.step(centres, ratio, where="mid", color=color, linewidth=1.2)
        ratio_ax.axhline(1.0, color="black", linestyle="--", linewidth=0.9)
        ratio_ax.set_ylabel("Pred / truth")
        ratio_ax.set_xlabel(r"$m_{t\bar{t}}$ [GeV]")
        apply_grid(ratio_ax)
        _ratio_limits(ratio_ax, ratio_ylim)
    ax.set_xlabel(r"$m_{t\bar{t}}$ [GeV]")
    ax.set_ylabel("Norm. density / unit")
    ax.set_title(r"$m_{t\bar{t}}$: truth vs flow estimators", pad=8)
    apply_grid(ax)
    ax.legend(frameon=True, fontsize=8, loc="upper right", framealpha=0.85, facecolor="white", edgecolor="none")
    if ratio_ax is not None:
        ax.set_xlabel("")
        ax.tick_params(labelbottom=False)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return str(output_path)
def _plot_flow_pull(frame: pd.DataFrame, *, output_dir: Path, bins: int) -> str | None:
    required = {"truth_mttbar", "pred_mttbar"}
    if not required.issubset(frame.columns):
        return None
    truth = frame["truth_mttbar"].to_numpy(dtype=np.float64)
    pred = frame["pred_mttbar"].to_numpy(dtype=np.float64)
    if {"pred_mttbar_q16", "pred_mttbar_q84"}.issubset(frame.columns):
        sigma = 0.5 * (
            frame["pred_mttbar_q84"].to_numpy(dtype=np.float64)
            - frame["pred_mttbar_q16"].to_numpy(dtype=np.float64)
        )
        sigma_label = "0.5 * (q84 - q16)"
    elif "pred_mttbar_sample_std" in frame.columns:
        sigma = frame["pred_mttbar_sample_std"].to_numpy(dtype=np.float64)
        sigma_label = "sample std"
    else:
        return None
    mask = np.isfinite(truth) & np.isfinite(pred) & np.isfinite(sigma) & (sigma > 0)
    if not mask.any():
        return None
    pull = (pred[mask] - truth[mask]) / sigma[mask]
    edges = np.linspace(-5.0, 5.0, max(25, int(bins)) + 1)
    vals = pull[np.isfinite(pull) & (pull >= edges[0]) & (pull <= edges[-1])]
    counts, _ = np.histogram(vals, bins=edges)
    dens = density(counts, edges)
    output_path = output_dir / "mttbar_pull.png"
    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=150)
    draw_density(ax, edges, dens, label=_stats_label(vals), style={"color": "tab:purple", "alpha": 0.45}, fill=True)
    draw_density(ax, edges, dens, style={"color": "tab:purple", "linewidth": 1.7}, fill=False)
    ax.axvline(0.0, color="black", linestyle="--", linewidth=0.9)
    ax.set_xlabel(f"(pred_mttbar - truth_mttbar) / {sigma_label}")
    ax.set_ylabel("Norm. density / unit")
    ax.set_title(r"$m_{t\bar{t}}$ pull", pad=8)
    apply_grid(ax)
    ax.legend(frameon=True, fontsize=9, loc="upper right", framealpha=0.85, facecolor="white", edgecolor="none")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return str(output_path)
def _write_flow_coverage_summary(frame: pd.DataFrame, *, output_dir: Path) -> str | None:
    required = {"truth_mttbar", "pred_mttbar", "pred_mttbar_q16", "pred_mttbar_q84"}
    if not required.issubset(frame.columns):
        return None
    truth = frame["truth_mttbar"].to_numpy(dtype=np.float64)
    pred = frame["pred_mttbar"].to_numpy(dtype=np.float64)
    q16 = frame["pred_mttbar_q16"].to_numpy(dtype=np.float64)
    q84 = frame["pred_mttbar_q84"].to_numpy(dtype=np.float64)
    q05 = frame["pred_mttbar_q05"].to_numpy(dtype=np.float64) if "pred_mttbar_q05" in frame.columns else None
    q95 = frame["pred_mttbar_q95"].to_numpy(dtype=np.float64) if "pred_mttbar_q95" in frame.columns else None
    q50 = frame["pred_mttbar_q50"].to_numpy(dtype=np.float64) if "pred_mttbar_q50" in frame.columns else pred
    mask = np.isfinite(truth) & np.isfinite(pred)
    interval_mask = mask & np.isfinite(q16) & np.isfinite(q84)
    diff = pred[mask] - truth[mask]
    response = pred[mask] / truth[mask]
    finite_response = response[np.isfinite(response)]
    coverage = np.nan
    if interval_mask.any():
        coverage = float(np.mean((truth[interval_mask] >= q16[interval_mask]) & (truth[interval_mask] <= q84[interval_mask])))
    coverage90 = np.nan
    if q05 is not None and q95 is not None:
        interval90_mask = mask & np.isfinite(q05) & np.isfinite(q95)
        if interval90_mask.any():
            coverage90 = float(np.mean((truth[interval90_mask] >= q05[interval90_mask]) & (truth[interval90_mask] <= q95[interval90_mask])))
    summary = {
        "mttbar_mae_central": float(np.mean(np.abs(diff))) if diff.size else np.nan,
        "mttbar_rmse_central": float(np.sqrt(np.mean(diff**2))) if diff.size else np.nan,
        "mttbar_residual_std_central": float(np.std(diff)) if diff.size else np.nan,
        "mttbar_response_mean": float(np.mean(finite_response)) if finite_response.size else np.nan,
        "mttbar_q50_mae": float(np.mean(np.abs(q50[mask] - truth[mask]))) if mask.any() else np.nan,
        "mttbar_68_coverage": coverage,
        "mttbar_90_coverage": coverage90,
        "mttbar_truth_above_q84_frac": float(np.mean(truth[interval_mask] > q84[interval_mask])) if interval_mask.any() else np.nan,
        "mttbar_truth_below_q16_frac": float(np.mean(truth[interval_mask] < q16[interval_mask])) if interval_mask.any() else np.nan,
        "mttbar_pit_mean": float(np.nanmean(frame["pred_mttbar_pit"].to_numpy(dtype=np.float64))) if "pred_mttbar_pit" in frame.columns else np.nan,
        "mttbar_68_width_mean": float(np.mean(q84[interval_mask] - q16[interval_mask])) if interval_mask.any() else np.nan,
        "n_events": int(mask.sum()),
    }
    output_path = output_dir / "flow_coverage_summary.csv"
    pd.DataFrame([summary]).to_csv(output_path, index=False)
    return str(output_path)
def _mttbar_bin_edges() -> list[float]:
    return [250.0, 400.0, 600.0, 800.0, 1000.0, 1500.0, float("inf")]
def _bin_label(low: float, high: float) -> str:
    return f"gt_{int(low)}" if not np.isfinite(high) else f"{int(low)}_{int(high)}"
def _write_mttbar_binned_response_summary(frame: pd.DataFrame, *, output_dir: Path) -> str | None:
    required = {"truth_mttbar", "pred_mttbar_q50", "pred_mttbar_sample_mean"}
    if not required.issubset(frame.columns):
        logger.warning("Skipping mttbar binned response summary; missing columns: %s", sorted(required - set(frame.columns)))
        return None
    truth = frame["truth_mttbar"].to_numpy(dtype=np.float64)
    q50 = frame["pred_mttbar_q50"].to_numpy(dtype=np.float64)
    sample_mean = frame["pred_mttbar_sample_mean"].to_numpy(dtype=np.float64)
    component = (
        frame["pred_mttbar_component_central"].to_numpy(dtype=np.float64)
        if "pred_mttbar_component_central" in frame.columns
        else frame["pred_mttbar"].to_numpy(dtype=np.float64)
    )
    aux = frame["pred_aux_mttbar"].to_numpy(dtype=np.float64) if "pred_aux_mttbar" in frame.columns else None
    q05 = frame["pred_mttbar_q05"].to_numpy(dtype=np.float64) if "pred_mttbar_q05" in frame.columns else None
    q16 = frame["pred_mttbar_q16"].to_numpy(dtype=np.float64) if "pred_mttbar_q16" in frame.columns else None
    q84 = frame["pred_mttbar_q84"].to_numpy(dtype=np.float64) if "pred_mttbar_q84" in frame.columns else None
    q95 = frame["pred_mttbar_q95"].to_numpy(dtype=np.float64) if "pred_mttbar_q95" in frame.columns else None
    pit = frame["pred_mttbar_pit"].to_numpy(dtype=np.float64) if "pred_mttbar_pit" in frame.columns else None
    rows = []
    for low, high in zip(_mttbar_bin_edges()[:-1], _mttbar_bin_edges()[1:]):
        in_bin = np.isfinite(truth) & (truth >= low)
        if np.isfinite(high):
            in_bin &= truth < high
        valid = in_bin & np.isfinite(q50) & np.isfinite(sample_mean) & np.isfinite(component) & (truth > 0)
        if not valid.any():
            rows.append({"bin": _bin_label(low, high), "n": 0})
            continue
        component_res = component[valid] - truth[valid]
        sample_res = sample_mean[valid] - truth[valid]
        q50_res = q50[valid] - truth[valid]
        row = {
            "bin": _bin_label(low, high),
            "low": low,
            "high": high,
            "n": int(valid.sum()),
            "truth_mttbar_mean": float(np.mean(truth[valid])),
            "component_central_response_mean": float(np.mean(component[valid] / truth[valid])),
            "q50_response_mean": float(np.mean(q50[valid] / truth[valid])),
            "sample_mean_response_mean": float(np.mean(sample_mean[valid] / truth[valid])),
            "component_central_bias": float(np.mean(component_res)),
            "sample_mean_bias": float(np.mean(sample_res)),
            "q50_bias": float(np.mean(q50_res)),
            "component_central_std": float(np.std(component_res)),
            "sample_mean_std": float(np.std(sample_res)),
            "q50_std": float(np.std(q50_res)),
            "component_central_mae": float(np.mean(np.abs(component_res))),
            "sample_mean_mae": float(np.mean(np.abs(sample_res))),
            "q50_mae": float(np.mean(np.abs(q50_res))),
            "component_central_rmse": float(np.sqrt(np.mean(component_res**2))),
            "sample_mean_rmse": float(np.sqrt(np.mean(sample_res**2))),
            "q50_rmse": float(np.sqrt(np.mean(q50_res**2))),
            "pit_mean": float(np.mean(pit[valid])) if pit is not None and np.isfinite(pit[valid]).any() else np.nan,
        }
        if aux is not None:
            aux_valid = valid & np.isfinite(aux)
            if aux_valid.any():
                aux_res = aux[aux_valid] - truth[aux_valid]
                row["aux_response_mean"] = float(np.mean(aux[aux_valid] / truth[aux_valid]))
                row["aux_bias"] = float(np.mean(aux_res))
                row["aux_std"] = float(np.std(aux_res))
                row["aux_mae"] = float(np.mean(np.abs(aux_res)))
                row["aux_rmse"] = float(np.sqrt(np.mean(aux_res**2)))
            else:
                row["aux_response_mean"] = np.nan
                row["aux_bias"] = np.nan
                row["aux_std"] = np.nan
                row["aux_mae"] = np.nan
                row["aux_rmse"] = np.nan
        if q16 is not None and q84 is not None:
            interval = valid & np.isfinite(q16) & np.isfinite(q84)
            row["coverage68"] = float(np.mean((truth[interval] >= q16[interval]) & (truth[interval] <= q84[interval]))) if interval.any() else np.nan
            row["truth_above_q84_fraction"] = float(np.mean(truth[interval] > q84[interval])) if interval.any() else np.nan
            row["truth_below_q16_fraction"] = float(np.mean(truth[interval] < q16[interval])) if interval.any() else np.nan
        if q05 is not None and q95 is not None:
            interval90 = valid & np.isfinite(q05) & np.isfinite(q95)
            row["coverage90"] = float(np.mean((truth[interval90] >= q05[interval90]) & (truth[interval90] <= q95[interval90]))) if interval90.any() else np.nan
        rows.append(row)
    output_path = output_dir / "mttbar_binned_response_summary.csv"
    summary = pd.DataFrame(rows)
    summary.to_csv(output_path, index=False)
    _write_mttbar_binned_compact_summary(summary, output_dir=output_dir)
    return str(output_path)
def _write_mttbar_binned_compact_summary(summary: pd.DataFrame, *, output_dir: Path) -> None:
    nonempty = summary[summary["n"].fillna(0) > 0].copy()
    payload: dict[str, object] = {}
    if nonempty.empty:
        return
    for estimator, col in (("sample_mean", "sample_mean_response_mean"), ("aux", "aux_response_mean")):
        if col in nonempty.columns:
            valid = nonempty[np.isfinite(nonempty[col].to_numpy(dtype=np.float64))]
            if not valid.empty:
                idx = (valid[col] - 1.0).abs().idxmax()
                payload[f"worst_response_bin_{estimator}"] = valid.loc[idx].to_dict()
    for label in ("1000_1500", "gt_1500"):
        row = nonempty[nonempty["bin"].astype(str) == label]
        if not row.empty:
            payload[f"response_bin_{label}"] = row.iloc[0].to_dict()
    low_mass = nonempty[nonempty["high"].fillna(np.inf) <= 600.0] if "high" in nonempty.columns else pd.DataFrame()
    if not low_mass.empty and "sample_mean_response_mean" in low_mass.columns:
        payload["low_mass_bins_overpredicted_sample_mean"] = bool((low_mass["sample_mean_response_mean"] > 1.0).all())
    json_path = output_dir / "mttbar_binned_response_compact_summary.json"
    def _json_default(value):
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return None if not np.isfinite(value) else float(value)
        if pd.isna(value):
            return None
        return str(value)
    json_path.write_text(json.dumps(payload, indent=2, default=_json_default) + "\n")
    text_path = output_dir / "mttbar_binned_response_compact_summary.txt"
    lines = [f"{key}: {value}" for key, value in payload.items()]
    text_path.write_text("\n".join(lines) + "\n")
def _write_mttbar_pit_summary(frame: pd.DataFrame, *, output_dir: Path) -> str | None:
    if "pred_mttbar_pit" not in frame.columns:
        logger.warning("Skipping mttbar PIT summary; pred_mttbar_pit is missing.")
        return None
    pit = frame["pred_mttbar_pit"].to_numpy(dtype=np.float64)
    pit = pit[np.isfinite(pit)]
    if pit.size == 0:
        return None
    summary = {
        "n": int(pit.size),
        "pit_mean": float(np.mean(pit)),
        "pit_median": float(np.median(pit)),
        "pit_std": float(np.std(pit)),
        "pit_gt_0p5_fraction": float(np.mean(pit > 0.5)),
        "pit_gt_0p84_fraction": float(np.mean(pit > 0.84)),
        "pit_lt_0p16_fraction": float(np.mean(pit < 0.16)),
    }
    output_path = output_dir / "mttbar_pit_summary.csv"
    pd.DataFrame([summary]).to_csv(output_path, index=False)
    return str(output_path)
def _plot_mttbar_pit(frame: pd.DataFrame, *, output_dir: Path, bins: int) -> str | None:
    if "pred_mttbar_pit" not in frame.columns:
        return None
    pit = frame["pred_mttbar_pit"].to_numpy(dtype=np.float64)
    pit = pit[np.isfinite(pit)]
    if pit.size == 0:
        return None
    output_path = output_dir / "mttbar_pit_hist.png"
    edges = np.linspace(0.0, 1.0, max(15, min(int(bins), 50)) + 1)
    counts, _ = np.histogram(pit, bins=edges)
    dens = density(counts, edges)
    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=150)
    draw_density(ax, edges, dens, label=_stats_label(pit), style={"color": "tab:blue", "alpha": 0.45}, fill=True)
    draw_density(ax, edges, dens, style={"color": "tab:blue", "linewidth": 1.7}, fill=False)
    ax.axhline(1.0, color="black", linewidth=0.9, linestyle="--", label="Uniform")
    ax.set_xlabel(r"$m_{t\bar{t}}$ PIT")
    ax.set_ylabel("Density")
    ax.set_title(r"$m_{t\bar{t}}$ PIT", pad=8)
    apply_grid(ax)
    ax.legend(frameon=True, fontsize=9, loc="upper right", framealpha=0.85, facecolor="white", edgecolor="none")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return str(output_path)
def _plot_mttbar_binned_response(frame: pd.DataFrame, *, output_dir: Path) -> str | None:
    summary_path = output_dir / "mttbar_binned_response_summary.csv"
    if not summary_path.exists():
        return None
    summary = pd.read_csv(summary_path)
    summary = summary[summary["n"].fillna(0) > 0]
    if summary.empty:
        return None
    labels = summary["bin"].astype(str).tolist()
    x = np.arange(len(labels))
    output_path = output_dir / "mttbar_response_vs_truth_bin.png"
    fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=150)
    for col, plot_label, color in (
        ("q50_response_mean", "q50", "tab:red"),
        ("sample_mean_response_mean", "Sample mean", "tab:green"),
        ("component_central_response_mean", "Component central", "tab:blue"),
    ):
        if col in summary.columns:
            ax.plot(x, summary[col].to_numpy(dtype=np.float64), marker="o", linewidth=1.5, label=plot_label, color=color)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("Response mean")
    ax.set_xlabel(r"Truth $m_{t\bar{t}}$ bin [GeV]")
    ax.set_title(r"$m_{t\bar{t}}$ response vs truth bin", pad=8)
    apply_grid(ax)
    ax.legend(frameon=True, fontsize=9, loc="best", framealpha=0.85, facecolor="white", edgecolor="none")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return str(output_path)
def _finite_fraction_gt(values: np.ndarray, threshold: float) -> float:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.mean(arr > threshold)) if arr.size else np.nan
def _write_flow_tail_summary(frame: pd.DataFrame, *, output_dir: Path) -> str | None:
    if "truth_mttbar" not in frame.columns or "pred_mttbar" not in frame.columns:
        return None
    summary = {
        "q99_mean": float(np.nanmean(frame["pred_mttbar_q99"].to_numpy(dtype=np.float64))) if "pred_mttbar_q99" in frame.columns else np.nan,
        "q99_p99": float(np.nanquantile(frame["pred_mttbar_q99"].to_numpy(dtype=np.float64), 0.99)) if "pred_mttbar_q99" in frame.columns else np.nan,
        "truth_above_q84_frac": float(np.nanmean(frame["pred_mttbar_truth_above_q84"].to_numpy(dtype=np.float64)))
        if "pred_mttbar_truth_above_q84" in frame.columns
        else np.nan,
        "truth_below_q16_frac": float(np.nanmean(frame["pred_mttbar_truth_below_q16"].to_numpy(dtype=np.float64)))
        if "pred_mttbar_truth_below_q16" in frame.columns
        else np.nan,
    }
    for label, threshold, sample_col in (
        ("1tev", 1000.0, "pred_mttbar_gt_1tev_sample_frac"),
        ("1p5tev", 1500.0, "pred_mttbar_gt_1p5tev_sample_frac"),
        ("2tev", 2000.0, "pred_mttbar_gt_2tev_sample_frac"),
    ):
        summary[f"truth_gt_{label}_frac"] = _finite_fraction_gt(frame["truth_mttbar"].to_numpy(dtype=np.float64), threshold)
        summary[f"central_gt_{label}_frac"] = _finite_fraction_gt(frame["pred_mttbar"].to_numpy(dtype=np.float64), threshold)
        summary[f"q50_gt_{label}_frac"] = (
            _finite_fraction_gt(frame["pred_mttbar_q50"].to_numpy(dtype=np.float64), threshold)
            if "pred_mttbar_q50" in frame.columns
            else np.nan
        )
        summary[f"sample_mean_gt_{label}_frac"] = (
            _finite_fraction_gt(frame["pred_mttbar_sample_mean"].to_numpy(dtype=np.float64), threshold)
            if "pred_mttbar_sample_mean" in frame.columns
            else np.nan
        )
        summary[f"raw_sample_gt_{label}_frac"] = (
            float(np.nanmean(frame[sample_col].to_numpy(dtype=np.float64)))
            if sample_col in frame.columns
            else np.nan
        )
    summary["raw_sample_gt_5tev_frac"] = (
        float(np.nanmean(frame["pred_mttbar_gt_5tev_sample_frac"].to_numpy(dtype=np.float64)))
        if "pred_mttbar_gt_5tev_sample_frac" in frame.columns
        else np.nan
    )
    samples_path = output_dir / "flow_samples.npz"
    if samples_path.exists():
        try:
            with np.load(samples_path) as payload:
                if "samples_mttbar" in payload:
                    raw = np.asarray(payload["samples_mttbar"], dtype=np.float64).reshape(-1)
                    summary["raw_sample_gt_1tev_frac"] = _finite_fraction_gt(raw, 1000.0)
                    summary["raw_sample_gt_1p5tev_frac"] = _finite_fraction_gt(raw, 1500.0)
                    summary["raw_sample_gt_2tev_frac"] = _finite_fraction_gt(raw, 2000.0)
                    summary["raw_sample_gt_5tev_frac"] = _finite_fraction_gt(raw, 5000.0)
        except Exception:
            logger.exception("Failed to read optional flow sample file %s for tail summary.", samples_path)
    output_path = output_dir / "flow_tail_summary.csv"
    pd.DataFrame([summary]).to_csv(output_path, index=False)
    return str(output_path)
def _summary_row(quantity: str, truth: np.ndarray, pred: np.ndarray) -> dict[str, float | int | str]:
    residual = pred - truth
    response = pred / truth
    finite_response = response[np.isfinite(response)]
    return {
        "quantity": quantity,
        "n": int(truth.size),
        "truth_mean": float(np.mean(truth)) if truth.size else np.nan,
        "truth_std": float(np.std(truth)) if truth.size else np.nan,
        "pred_mean": float(np.mean(pred)) if pred.size else np.nan,
        "pred_std": float(np.std(pred)) if pred.size else np.nan,
        "residual_mean": float(np.mean(residual)) if residual.size else np.nan,
        "residual_median": float(np.median(residual)) if residual.size else np.nan,
        "residual_std": float(np.std(residual)) if residual.size else np.nan,
        "residual_rms": float(np.sqrt(np.mean(residual * residual))) if residual.size else np.nan,
        "residual_p16": float(np.percentile(residual, 16)) if residual.size else np.nan,
        "residual_p84": float(np.percentile(residual, 84)) if residual.size else np.nan,
        "mae": float(np.mean(np.abs(residual))) if residual.size else np.nan,
        "rmse": float(np.sqrt(np.mean(residual**2))) if residual.size else np.nan,
        "response_mean": float(np.mean(finite_response)) if finite_response.size else np.nan,
        "response_std": float(np.std(finite_response)) if finite_response.size else np.nan,
    }
def _resolution_stats(observable: str, estimator: str, truth: np.ndarray, pred: np.ndarray) -> dict[str, object]:
    residual = pred - truth
    response = pred / truth
    finite_response = response[np.isfinite(response)]
    return {
        "observable": observable,
        "estimator": estimator,
        "n": int(residual.size),
        "mean": float(np.mean(residual)) if residual.size else np.nan,
        "median": float(np.median(residual)) if residual.size else np.nan,
        "std": float(np.std(residual)) if residual.size else np.nan,
        "rms": float(np.sqrt(np.mean(residual * residual))) if residual.size else np.nan,
        "p16": float(np.percentile(residual, 16)) if residual.size else np.nan,
        "p84": float(np.percentile(residual, 84)) if residual.size else np.nan,
        "mae": float(np.mean(np.abs(residual))) if residual.size else np.nan,
        "rmse": float(np.sqrt(np.mean(residual**2))) if residual.size else np.nan,
        "response_mean": float(np.mean(finite_response)) if finite_response.size else np.nan,
        "response_std": float(np.std(finite_response)) if finite_response.size else np.nan,
    }
def _resolution_specs(frame: pd.DataFrame) -> list[tuple[str, str, str, str]]:
    specs = [
        ("mttbar", "sample_mean", "truth_mttbar", "pred_mttbar_sample_mean"),
        ("mttbar", "q50", "truth_mttbar", "pred_mttbar_q50"),
        ("mttbar", "aux", "truth_mttbar", "pred_aux_mttbar"),
        ("mttbar", "component_central", "truth_mttbar", "pred_mttbar_component_central"),
        ("top_m", "pred", "truth_top_m", "pred_top_m"),
        ("antitop_m", "pred", "truth_antitop_m", "pred_antitop_m"),
        ("top_pt", "pred", "truth_top_pt", "pred_top_pt"),
        ("antitop_pt", "pred", "truth_antitop_pt", "pred_antitop_pt"),
        ("top_eta", "pred", "truth_top_eta", "pred_top_eta"),
        ("antitop_eta", "pred", "truth_antitop_eta", "pred_antitop_eta"),
    ]
    return [spec for spec in specs if {spec[2], spec[3]}.issubset(frame.columns)]
def _write_resolution_summary(frame: pd.DataFrame, *, output_dir: Path) -> str | None:
    rows = []
    for observable, estimator, truth_col, pred_col in _resolution_specs(frame):
        truth, pred = _finite_pair(frame, truth_col, pred_col)
        if truth.size:
            rows.append(_resolution_stats(observable, estimator, truth, pred))
    if not rows:
        return None
    output_path = output_dir / "resolution_summary.csv"
    pd.DataFrame(rows).to_csv(output_path, index=False)
    return str(output_path)
def _plot_mttbar_resolution(
    frame: pd.DataFrame,
    *,
    output_dir: Path,
    bins: int,
    min_bins: int,
    adaptive_binning: bool,
    adaptive_bin_min_events: int,
    residual_quantile_low: float,
    residual_quantile_high: float,
    resolution_legend_stats: bool,
) -> str | None:
    specs = [
        ("Sample mean", "pred_mttbar_sample_mean", "tab:green"),
        ("q50", "pred_mttbar_q50", "tab:red"),
        ("Aux", "pred_aux_mttbar", "tab:purple"),
        ("Component central", "pred_mttbar_component_central", "tab:blue"),
    ]
    if "truth_mttbar" not in frame.columns:
        return None
    truth_all = frame["truth_mttbar"].to_numpy(dtype=np.float64)
    residuals = []
    for label, pred_col, color in specs:
        if pred_col not in frame.columns:
            continue
        pred_all = frame[pred_col].to_numpy(dtype=np.float64)
        mask = np.isfinite(truth_all) & np.isfinite(pred_all)
        if not mask.any():
            continue
        residual = pred_all[mask] - truth_all[mask]
        residuals.append((label, residual, color))
    if not residuals:
        return None
    all_residuals = np.concatenate([residual for _, residual, _ in residuals])
    xlim = RESIDUAL_LIMITS.get("mttbar")
    edges = bin_edges_for_values(
        all_residuals,
        "mttbar_resolution",
        bins=bins,
        min_bins=min_bins,
        adaptive_binning=adaptive_binning,
        adaptive_bin_min_events=adaptive_bin_min_events,
        xlim=xlim,
    )
    output_path = output_dir / "mttbar_resolution_estimators.png"
    fig, ax = plt.subplots(figsize=(7.8, 4.8), dpi=150)
    for label, residual, color in residuals:
        vals = residual[np.isfinite(residual) & (residual >= edges[0]) & (residual <= edges[-1])]
        counts, _ = np.histogram(vals, bins=edges)
        dens = density(counts, edges)
        legend = label
        if resolution_legend_stats:
            stats = _stats(vals)
            legend = (
                rf"{label}: $\mu$={stats['mean']:.1f} GeV, "
                rf"$\sigma$={stats['std']:.1f} GeV, MAE={stats['mae']:.1f} GeV"
            )
        draw_density(ax, edges, dens, label=legend, style={"color": color, "linewidth": 1.5}, fill=False)
    ax.axvline(0.0, color="black", linestyle="--", linewidth=0.9)
    if xlim is not None:
        ax.set_xlim(*xlim)
    ax.set_xlabel(r"$m_{t\bar{t}}$ pred $-$ truth [GeV]")
    ax.set_ylabel("Norm. density / unit")
    ax.set_title(r"$m_{t\bar{t}}$ resolution by estimator", pad=8)
    apply_grid(ax)
    ax.legend(frameon=True, fontsize=8, loc="upper right", framealpha=0.85, facecolor="white", edgecolor="none")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return str(output_path)
def _append_top_antitop_difference_checks(frame: pd.DataFrame, rows: list[dict[str, object]]) -> None:
    checks = [
        ("top_minus_antitop_pt", "truth_top_pt", "truth_antitop_pt", "pred_top_pt", "pred_antitop_pt"),
        ("top_minus_antitop_m", "truth_top_m", "truth_antitop_m", "pred_top_m", "pred_antitop_m"),
    ]
    for quantity, truth_top, truth_at, pred_top, pred_at in checks:
        if not {truth_top, truth_at, pred_top, pred_at}.issubset(frame.columns):
            continue
        truth = frame[truth_top].to_numpy(dtype=np.float64) - frame[truth_at].to_numpy(dtype=np.float64)
        pred = frame[pred_top].to_numpy(dtype=np.float64) - frame[pred_at].to_numpy(dtype=np.float64)
        mask = np.isfinite(truth) & np.isfinite(pred)
        rows.append(_summary_row(quantity, truth[mask], pred[mask]))
def plot_prediction_csv(
    csv_path: str | Path,
    outdir: str | Path | None = None,
    *,
    max_scatter_points: int = 100000,
    bins: int = 40,
    min_bins: int = 15,
    adaptive_binning: bool = True,
    adaptive_bin_min_events: int = 200,
    ratio_panel: bool = True,
    ratio_ylim=None,
    resolution_legend_stats: bool = True,
    point_size: float = 2.0,
    point_alpha: float = 0.18,
    residual_quantile_low: float = 0.01,
    residual_quantile_high: float = 0.99,
    make_png: bool = True,
) -> dict[str, object]:
    csv_path = Path(resolve_runtime_path(str(csv_path)))
    if outdir is None:
        output_dir = csv_path.parent
    else:
        output_dir = Path(resolve_runtime_path(str(outdir)))
    output_dir.mkdir(parents=True, exist_ok=True)
    log_memory("plot load start", logger)
    frame = pd.read_csv(csv_path)
    log_memory("plot load end", logger)
    if not any(column.startswith("truth_") for column in frame.columns):
        raise ValueError("Prediction CSV has no truth columns; plotting truth-vs-pred requires MC targets.")
    missing_required = sorted(column for column in REQUIRED_TRUTH_COLUMNS if column not in frame.columns)
    if missing_required:
        raise ValueError(f"Prediction CSV is missing required truth columns: {missing_required}")
    rows = []
    plots_written: list[str] = []
    available = [(q, truth, pred, label) for q, truth, pred, label in PLOT_QUANTITIES if truth in frame.columns and pred in frame.columns]
    for quantity, truth_col, pred_col, label in available:
        truth, pred = _finite_pair(frame, truth_col, pred_col)
        rows.append(_summary_row(quantity, truth, pred))
        if not make_png:
            continue
        scatter_name = SCATTER_FILENAMES.get(quantity)
        if scatter_name is not None:
            output_path = output_dir / scatter_name
            _plot_truth_vs_pred(
                truth,
                pred,
                quantity=quantity,
                label=label,
                output_path=output_path,
                max_scatter_points=max_scatter_points,
                point_size=point_size,
                point_alpha=point_alpha,
            )
            plots_written.append(str(output_path))
        residual_name = RESIDUAL_FILENAMES.get(quantity)
        if residual_name is not None:
            output_path = output_dir / residual_name
            _plot_residual(
                truth,
                pred,
                quantity=quantity,
                label=label,
                output_path=output_path,
                bins=bins,
                min_bins=min_bins,
                adaptive_binning=adaptive_binning,
                adaptive_bin_min_events=adaptive_bin_min_events,
                residual_quantile_low=residual_quantile_low,
                residual_quantile_high=residual_quantile_high,
                xlim=RESIDUAL_LIMITS.get(quantity),
            )
            plots_written.append(str(output_path))
        overlay_name = OVERLAY_FILENAMES.get(quantity)
        if overlay_name is not None:
            output_path = output_dir / overlay_name
            _plot_truth_pred_overlay(
                truth,
                pred,
                quantity=quantity,
                label=label,
                output_path=output_path,
                bins=bins,
                min_bins=min_bins,
                adaptive_binning=adaptive_binning,
                adaptive_bin_min_events=adaptive_bin_min_events,
                ratio_panel=ratio_panel,
                ratio_ylim=ratio_ylim,
            )
            plots_written.append(str(output_path))
    _append_top_antitop_difference_checks(frame, rows)
    _append_flow_central_vs_sample_mean_checks(frame, rows)
    if make_png:
        for quantity, central_col, sample_col, label in FLOW_CENTRAL_VS_SAMPLE_MEAN:
            if not {central_col, sample_col}.issubset(frame.columns):
                continue
            central = frame[central_col].to_numpy(dtype=np.float64)
            sample_mean = frame[sample_col].to_numpy(dtype=np.float64)
            mask = np.isfinite(central) & np.isfinite(sample_mean)
            if not mask.any():
                continue
            central = central[mask]
            sample_mean = sample_mean[mask]
            scatter_name = FLOW_CENTRAL_VS_SAMPLE_FILENAMES.get(quantity)
            if scatter_name is not None:
                output_path = output_dir / scatter_name
                _plot_central_vs_sample_mean(
                    central,
                    sample_mean,
                    quantity=quantity,
                    label=label,
                    output_path=output_path,
                    max_scatter_points=max_scatter_points,
                    point_size=point_size,
                    point_alpha=point_alpha,
                )
                plots_written.append(str(output_path))
            residual_name = FLOW_CENTRAL_MINUS_SAMPLE_FILENAMES.get(quantity)
            if residual_name is not None:
                output_path = output_dir / residual_name
                _plot_central_minus_sample_mean(
                    central,
                    sample_mean,
                    quantity=quantity,
                    label=label,
                    output_path=output_path,
                    bins=bins,
                    min_bins=min_bins,
                    adaptive_binning=adaptive_binning,
                    adaptive_bin_min_events=adaptive_bin_min_events,
                    residual_quantile_low=residual_quantile_low,
                    residual_quantile_high=residual_quantile_high,
                )
                plots_written.append(str(output_path))
        flow_spectrum = _plot_flow_mttbar_spectrum(
            frame,
            output_dir=output_dir,
            bins=bins,
            min_bins=min_bins,
            adaptive_binning=adaptive_binning,
            adaptive_bin_min_events=adaptive_bin_min_events,
            ratio_panel=ratio_panel,
            ratio_ylim=ratio_ylim,
            max_sample_values=max(int(max_scatter_points), 1),
        )
        if flow_spectrum is not None:
            plots_written.append(flow_spectrum)
        flow_pull = _plot_flow_pull(frame, output_dir=output_dir, bins=bins)
        if flow_pull is not None:
            plots_written.append(flow_pull)
        pit_plot = _plot_mttbar_pit(frame, output_dir=output_dir, bins=bins)
        if pit_plot is not None:
            plots_written.append(pit_plot)
        mttbar_resolution_plot = _plot_mttbar_resolution(
            frame,
            output_dir=output_dir,
            bins=bins,
            min_bins=min_bins,
            adaptive_binning=adaptive_binning,
            adaptive_bin_min_events=adaptive_bin_min_events,
            residual_quantile_low=residual_quantile_low,
            residual_quantile_high=residual_quantile_high,
            resolution_legend_stats=resolution_legend_stats,
        )
        if mttbar_resolution_plot is not None:
            plots_written.append(mttbar_resolution_plot)
    flow_summary_path = _write_flow_coverage_summary(frame, output_dir=output_dir)
    flow_tail_summary_path = _write_flow_tail_summary(frame, output_dir=output_dir)
    mttbar_binned_summary_path = _write_mttbar_binned_response_summary(frame, output_dir=output_dir)
    mttbar_pit_summary_path = _write_mttbar_pit_summary(frame, output_dir=output_dir)
    resolution_summary_path = _write_resolution_summary(frame, output_dir=output_dir)
    if make_png:
        binned_response_plot = _plot_mttbar_binned_response(frame, output_dir=output_dir)
        if binned_response_plot is not None:
            plots_written.append(binned_response_plot)
    summary_path = output_dir / "regression_summary.csv"
    pd.DataFrame(rows).to_csv(summary_path, index=False)
    manifest_path = output_dir / "plotting_manifest.txt"
    manifest_lines = [
        f"timestamp: {datetime.now().isoformat(timespec='seconds')}",
        f"input_csv: {csv_path}",
        f"output_dir: {output_dir}",
        f"n_rows_read: {len(frame)}",
        f"plots_written: {', '.join(plots_written)}",
        f"columns_found: {', '.join(frame.columns)}",
        f"target_basis: {cfg.dataset.get('target', {}).get('training_parameterisation', '')}",
        "observable_losses_enabled: "
        + ",".join(
            name
            for name, section in (cfg.train.get("observable_losses", {}) or {}).items()
            if bool(section.get("enabled", False))
        ),
        f"summary_csv: {summary_path}",
        "units_assumption: input CSV values are already in GeV where applicable",
        "top_antitop_mass_direct_range: 165,180",
        "top_antitop_mass_residual_range: -100,100",
        "top_antitop_pt_residual_range: -250,250",
    ]
    if flow_summary_path is not None:
        manifest_lines.append(f"flow_coverage_summary_csv: {flow_summary_path}")
    if flow_tail_summary_path is not None:
        manifest_lines.append(f"flow_tail_summary_csv: {flow_tail_summary_path}")
    if mttbar_binned_summary_path is not None:
        manifest_lines.append(f"mttbar_binned_response_summary_csv: {mttbar_binned_summary_path}")
    if mttbar_pit_summary_path is not None:
        manifest_lines.append(f"mttbar_pit_summary_csv: {mttbar_pit_summary_path}")
    if resolution_summary_path is not None:
        manifest_lines.append(f"resolution_summary_csv: {resolution_summary_path}")
    manifest_path.write_text("\n".join(manifest_lines) + "\n")
    logger.info("Wrote regression plots and summary to %s.", output_dir)
    return {
        "input_csv": csv_path,
        "output_dir": output_dir,
        "summary_csv": summary_path,
        "manifest": manifest_path,
        "plots_written": plots_written,
        "n_rows": len(frame),
    }
def plot_regression_predictions(cfg) -> dict[str, object]:
    plotting_cfg = cfg.get("plotting", {}) if hasattr(cfg, "get") else getattr(cfg, "plotting", {})
    run_dir = resolve_run_output_dir(cfg)
    prediction_csv_value = plotting_cfg.get("prediction_csv", "predictions.csv")
    prediction_csv = Path(str(prediction_csv_value))
    if not prediction_csv.is_absolute():
        resolved_prediction_csv = Path(resolve_runtime_path(str(prediction_csv)))
        prediction_csv = resolved_prediction_csv if resolved_prediction_csv.exists() else run_dir / prediction_csv.name
    output_dir_value = plotting_cfg.get("output_dir", None)
    output_dir = run_dir if output_dir_value is None else Path(resolve_runtime_path(str(output_dir_value)))
    return plot_prediction_csv(
        prediction_csv,
        output_dir,
        max_scatter_points=int(plotting_cfg.get("max_scatter_points", 100000)),
        bins=int(plotting_cfg.get("bins", 40)),
        min_bins=int(plotting_cfg.get("min_bins", 15)),
        adaptive_binning=bool(plotting_cfg.get("adaptive_binning", True)),
        adaptive_bin_min_events=int(plotting_cfg.get("adaptive_bin_min_events", 200)),
        ratio_panel=bool(plotting_cfg.get("ratio_panel", True)),
        ratio_ylim=plotting_cfg.get("ratio_ylim", [0.5, 1.5]),
        resolution_legend_stats=bool(plotting_cfg.get("resolution_legend_stats", True)),
        point_size=float(plotting_cfg.get("point_size", 2.0)),
        point_alpha=float(plotting_cfg.get("point_alpha", 0.18)),
        residual_quantile_low=float(plotting_cfg.get("residual_quantile_low", 0.01)),
        residual_quantile_high=float(plotting_cfg.get("residual_quantile_high", 0.99)),
        make_png=bool(plotting_cfg.get("make_png", True)),
    )
def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Plot top-regression predictions against MC truth.")
    parser.add_argument("--csv", required=True, help="Prediction CSV path.")
    parser.add_argument("--outdir", default=None, help="Output directory. Defaults to the CSV parent.")
    parser.add_argument("--max-scatter-points", type=int, default=100000)
    parser.add_argument("--bins", type=int, default=40)
    args = parser.parse_args(argv)
    plot_prediction_csv(
        args.csv,
        args.outdir,
        max_scatter_points=args.max_scatter_points,
        bins=args.bins,
    )
if __name__ == "__main__":
    main()
