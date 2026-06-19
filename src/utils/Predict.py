# src/utils/Predict.py

import logging
import csv
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import open_dict

from src.data.RegressionTargets import (
    mttbar_from_physical,
    target_components_for_parameterisation,
    training_array_to_physical,
)
from src.utils.utils import (
    get_hydra_config_name,
    get_latest_checkpoint_path,
    log_memory,
    load_checkpoint_into_model,
    resolve_run_output_dir,
    set_execution_device,
)

logger = logging.getLogger(__name__)


TRAINING_PREDICTION_COLUMNS = [
    "pred_top_log_pt",
    "pred_top_eta",
    "pred_top_sin_phi",
    "pred_top_cos_phi",
    "pred_top_log_m",
    "pred_antitop_log_pt",
    "pred_antitop_eta",
    "pred_antitop_sin_phi",
    "pred_antitop_cos_phi",
    "pred_antitop_log_m",
]

CARTESIAN_LOGM_PREDICTION_COLUMNS = [
    "pred_top_px",
    "pred_top_py",
    "pred_top_pz",
    "pred_top_log_m",
    "pred_antitop_px",
    "pred_antitop_py",
    "pred_antitop_pz",
    "pred_antitop_log_m",
]

PHYSICAL_PREDICTION_COLUMNS = [
    "pred_top_pt",
    "pred_top_eta_phys",
    "pred_top_phi",
    "pred_top_m",
    "pred_antitop_pt",
    "pred_antitop_eta_phys",
    "pred_antitop_phi",
    "pred_antitop_m",
    "pred_mttbar",
]

TRUTH_COLUMNS = [
    "truth_top_pt",
    "truth_top_eta",
    "truth_top_phi",
    "truth_top_m",
    "truth_antitop_pt",
    "truth_antitop_eta",
    "truth_antitop_phi",
    "truth_antitop_m",
    "truth_mttbar",
]

PREDICTION_COLUMNS_WITH_TRUTH = (
    ["event_index", "sample", "path"]
    + TRAINING_PREDICTION_COLUMNS
    + PHYSICAL_PREDICTION_COLUMNS
    + TRUTH_COLUMNS
)

PREDICTION_COLUMNS_NO_TRUTH = (
    ["event_index", "sample", "path"]
    + TRAINING_PREDICTION_COLUMNS
    + PHYSICAL_PREDICTION_COLUMNS
)

FLOW_CENTRAL_COLUMNS = [
    "pred_top_pt",
    "pred_top_eta",
    "pred_top_phi",
    "pred_top_m",
    "pred_antitop_pt",
    "pred_antitop_eta",
    "pred_antitop_phi",
    "pred_antitop_m",
    "pred_mttbar",
    "pred_mttbar_component_central",
]

FLOW_PHYSICAL_SAMPLE_MEAN_COLUMNS = [
    "pred_top_pt_sample_mean",
    "pred_top_eta_sample_mean",
    "pred_top_phi_sample_mean",
    "pred_top_m_sample_mean",
    "pred_antitop_pt_sample_mean",
    "pred_antitop_eta_sample_mean",
    "pred_antitop_phi_sample_mean",
    "pred_antitop_m_sample_mean",
]

FLOW_PHYSICAL_SAMPLE_MEDIAN_COLUMNS = [
    "pred_top_pt_sample_median",
    "pred_top_eta_sample_median",
    "pred_top_phi_sample_median",
    "pred_top_m_sample_median",
    "pred_antitop_pt_sample_median",
    "pred_antitop_eta_sample_median",
    "pred_antitop_phi_sample_median",
    "pred_antitop_m_sample_median",
]

FLOW_STD_COLUMNS = [
    "pred_top_pt_std",
    "pred_top_eta_std",
    "pred_top_phi_std",
    "pred_top_m_std",
    "pred_antitop_pt_std",
    "pred_antitop_eta_std",
    "pred_antitop_phi_std",
    "pred_antitop_m_std",
]

FLOW_MTTBAR_SUMMARY_COLUMNS = [
    "pred_mttbar_sample_mean",
    "pred_mttbar_sample_median",
    "pred_mttbar_sample_trimmed_mean",
    "pred_mttbar_sample_std",
    "pred_mttbar_q05",
    "pred_mttbar_q16",
    "pred_mttbar_q50",
    "pred_mttbar_q84",
    "pred_mttbar_q95",
    "pred_mttbar_q99",
    "pred_mttbar_gt_1tev_sample_frac",
    "pred_mttbar_gt_1p5tev_sample_frac",
    "pred_mttbar_gt_2tev_sample_frac",
    "pred_mttbar_gt_5tev_sample_frac",
]

FLOW_AUX_COLUMNS = [
    "pred_aux_mttbar",
]

FLOW_TRUTH_DIAGNOSTIC_COLUMNS = [
    "pred_mttbar_pit",
    "pred_mttbar_truth_quantile",
    "pred_mttbar_truth_above_q84",
    "pred_mttbar_truth_below_q16",
    "pred_mttbar_sample_mean_response",
    "pred_mttbar_q50_response",
    "pred_mttbar_component_central_response",
    "pred_aux_mttbar_response",
    "pred_mttbar_sample_mean_residual",
    "pred_mttbar_q50_residual",
    "pred_mttbar_component_central_residual",
    "pred_aux_mttbar_residual",
]

FLOW_PREDICTION_COLUMNS_NO_TRUTH = (
    ["event_index", "sample", "path"]
    + FLOW_CENTRAL_COLUMNS
    + FLOW_PHYSICAL_SAMPLE_MEAN_COLUMNS
    + FLOW_PHYSICAL_SAMPLE_MEDIAN_COLUMNS
    + FLOW_STD_COLUMNS
    + FLOW_MTTBAR_SUMMARY_COLUMNS
    + FLOW_AUX_COLUMNS
)

FLOW_PREDICTION_COLUMNS_WITH_TRUTH = FLOW_PREDICTION_COLUMNS_NO_TRUTH + TRUTH_COLUMNS + FLOW_TRUTH_DIAGNOSTIC_COLUMNS


TARGET_KEYS = {
    "targets",
    "targets_unscaled",
    "targets_physical",
    "target_mean",
    "target_std",
}


def _batch_to_device(batch, device):
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}


def _cfg_get(cfg, key, default=None):
    if cfg is None:
        return default
    if hasattr(cfg, "get"):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _has_samples(cfg_section) -> bool:
    samples = _cfg_get(cfg_section, "samples", None)
    return samples is not None and len(samples) > 0


def _mttbar_np(physical):
    return mttbar_from_physical(physical).astype(np.float32)


def _target_parameterisation_from_model(model) -> str:
    cfg = getattr(model, "full_config", None)
    if cfg is not None:
        return str(cfg.dataset.target.get("training_parameterisation", "logpt_eta_sincos_logm")).lower()
    return str(getattr(model, "target_parameterisation", "logpt_eta_sincos_logm")).lower()


def _training_prediction_columns(parameterisation: str, target_components: list[str] | None = None) -> list[str]:
    if target_components is not None:
        return [f"pred_{name}" for name in target_components]
    if str(parameterisation).lower() == "logpt_eta_sincos_logm":
        return list(TRAINING_PREDICTION_COLUMNS)
    if str(parameterisation).lower() == "cartesian_logm":
        return list(CARTESIAN_LOGM_PREDICTION_COLUMNS)
    return [f"pred_{name}" for name in target_components_for_parameterisation(parameterisation)]


def _unscale_predictions(preds, batch, model):
    target_dim = int(getattr(model, "target_dim", np.asarray(preds).shape[-1]))
    model_mean = getattr(model, "target_mean", torch.zeros(target_dim, device=next(model.parameters()).device))
    model_std = getattr(model, "target_std", torch.ones(target_dim, device=next(model.parameters()).device))

    if torch.any(model_mean != 0) or torch.any(model_std != 1):
        mean = model_mean.detach().cpu().numpy().astype(np.float32)
        std = model_std.detach().cpu().numpy().astype(np.float32)
        return np.asarray(preds, dtype=np.float32) * std + mean

    if "target_mean" not in batch or "target_std" not in batch:
        mean = model_mean.detach().cpu().numpy().astype(np.float32)
        std = model_std.detach().cpu().numpy().astype(np.float32)
        return np.asarray(preds, dtype=np.float32) * std + mean

    mean = batch["target_mean"].detach().cpu().numpy().astype(np.float32)
    std = batch["target_std"].detach().cpu().numpy().astype(np.float32)
    return np.asarray(preds, dtype=np.float32) * std + mean


def _physical_from_training_array(training_values, parameterisation: str, fixed_top_mass: float | None = None):
    return training_array_to_physical(training_values, parameterisation, fixed_top_mass=fixed_top_mass).astype(np.float32)


def _circular_mean(phi_samples: np.ndarray, axis: int = 1) -> np.ndarray:
    return np.arctan2(
        np.sin(phi_samples).mean(axis=axis),
        np.cos(phi_samples).mean(axis=axis),
    ).astype(np.float32)


def _physical_sample_mean(samples_physical: np.ndarray) -> np.ndarray:
    """
    Physical-space mean of sampled top/antitop variables.

    Input shape:
      (batch, n_samples, 8)

    Physical order:
      [top_pt, top_eta, top_phi, top_m,
       antitop_pt, antitop_eta, antitop_phi, antitop_m]

    Phi is averaged circularly.
    """
    arr = np.asarray(samples_physical, dtype=np.float32)

    if arr.ndim != 3 or arr.shape[-1] != 8:
        raise ValueError(f"Expected samples_physical shape (batch, n_samples, 8), got {arr.shape}.")

    mean = arr.mean(axis=1).astype(np.float32)
    mean[:, 2] = _circular_mean(arr[:, :, 2], axis=1)
    mean[:, 6] = _circular_mean(arr[:, :, 6], axis=1)

    return mean


def _physical_sample_median(samples_physical: np.ndarray) -> np.ndarray:
    """
    Physical-space median of sampled top/antitop variables.

    For phi, compute an approximate circular median by shifting around
    the circular mean, taking the median, then wrapping back to [-pi, pi].
    """
    arr = np.asarray(samples_physical, dtype=np.float32)

    if arr.ndim != 3 or arr.shape[-1] != 8:
        raise ValueError(f"Expected samples_physical shape (batch, n_samples, 8), got {arr.shape}.")

    median = np.median(arr, axis=1).astype(np.float32)

    for phi_idx in (2, 6):
        centre = _circular_mean(arr[:, :, phi_idx], axis=1)
        shifted = np.angle(np.exp(1j * (arr[:, :, phi_idx] - centre[:, None])))
        median[:, phi_idx] = centre + np.median(shifted, axis=1)
        median[:, phi_idx] = np.arctan2(np.sin(median[:, phi_idx]), np.cos(median[:, phi_idx]))

    return median.astype(np.float32)


def _trimmed_mean(values: np.ndarray, trim_fraction: float = 0.1, axis: int = 1) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    n = arr.shape[axis]
    trim = int(max(0, min(n // 2 - 1, round(n * float(trim_fraction))))) if n >= 4 else 0
    if trim <= 0:
        return arr.mean(axis=axis).astype(np.float32)
    sorted_arr = np.sort(arr, axis=axis)
    slicer = [slice(None)] * sorted_arr.ndim
    slicer[axis] = slice(trim, n - trim)
    return sorted_arr[tuple(slicer)].mean(axis=axis).astype(np.float32)


def _select_mttbar_summary(arrays: dict[str, np.ndarray], predict_cfg) -> np.ndarray:
    summary = str(_cfg_get(predict_cfg, "mttbar_summary", "sample_median")).lower()
    if summary == "component_central":
        return arrays["pred_mtt"]
    if summary == "sample_mean":
        return arrays["sample_mean_mtt"]
    if summary in {"sample_median", "q50"}:
        return arrays["mtt_q50"]
    if summary == "sample_trimmed_mean":
        return arrays["sample_trimmed_mean_mtt"]
    if summary == "sample_quantile":
        quantile = float(_cfg_get(predict_cfg, "mttbar_summary_quantile", 0.5))
        return np.quantile(arrays["samples_mtt"], quantile, axis=1).astype(np.float32)
    raise ValueError(
        "predict.mttbar_summary must be one of: component_central, sample_mean, "
        "sample_median, sample_trimmed_mean, sample_quantile."
    )


def _target_scale_from_model(model):
    mean = getattr(model, "target_mean", None)
    std = getattr(model, "target_std", None)

    if mean is None or std is None:
        return np.zeros(int(getattr(model, "target_dim", 10)), dtype=np.float32), np.ones(int(getattr(model, "target_dim", 10)), dtype=np.float32)

    return (
        mean.detach().cpu().numpy().astype(np.float32),
        std.detach().cpu().numpy().astype(np.float32),
    )


def _unscale_with_model_buffers(values, model):
    mean, std = _target_scale_from_model(model)
    return np.asarray(values, dtype=np.float32) * std + mean


def _prediction_columns(
    output_mode: str,
    has_truth: bool,
    parameterisation: str = "logpt_eta_sincos_logm",
    target_components: list[str] | None = None,
) -> list[str]:
    if str(output_mode).lower() == "flow":
        return FLOW_PREDICTION_COLUMNS_WITH_TRUTH if has_truth else FLOW_PREDICTION_COLUMNS_NO_TRUTH

    training_columns = _training_prediction_columns(parameterisation, target_components)
    columns = ["event_index", "sample", "path"] + training_columns + PHYSICAL_PREDICTION_COLUMNS
    if has_truth:
        columns += TRUTH_COLUMNS
    return columns


def _truth_available_in_dataloader(dataloader) -> bool:
    dataset = getattr(dataloader, "dataset", None)
    payload = getattr(dataset, "cache_payload", None)

    if isinstance(payload, dict) and "targets_physical" in payload:
        return True

    return bool(getattr(dataset, "has_targets", False))


def _row_base(event_index, sample_name: str, sample_path: str) -> dict[str, object]:
    return {
        "event_index": int(event_index),
        "sample": str(sample_name),
        "path": str(sample_path),
    }


def _strip_targets_from_batch(batch):
    """
    Prediction must depend only on reco inputs.

    Truth targets may be present in the dataloader for diagnostics, but they
    should not be passed into model.predict_flow.
    """
    return {key: value for key, value in batch.items() if key not in TARGET_KEYS}


def _flow_prediction_arrays(model, batch, *, sample_count: int, central: str, predict_cfg=None):
    """
    Run flow prediction and return central/sample summaries.

    Returns a dict of numpy arrays.
    """
    model_batch = _strip_targets_from_batch(batch)

    result = model.predict_flow(model_batch, num_samples=sample_count, central=central)

    central_scaled = result["pred_scaled_central"].detach().cpu().numpy().astype(np.float32)
    samples_scaled = result["samples_scaled"].detach().cpu().numpy().astype(np.float32)

    central_training = _unscale_with_model_buffers(central_scaled, model)
    samples_training = _unscale_with_model_buffers(samples_scaled, model)
    parameterisation = _target_parameterisation_from_model(model)

    fixed_top_mass = getattr(model, "fixed_top_mass", None)
    pred_physical = _physical_from_training_array(central_training, parameterisation, fixed_top_mass=fixed_top_mass)
    samples_physical = _physical_from_training_array(samples_training, parameterisation, fixed_top_mass=fixed_top_mass)

    pred_mtt = _mttbar_np(pred_physical)

    samples_mtt = _mttbar_np(samples_physical.reshape(-1, 8)).reshape(
        samples_physical.shape[0],
        samples_physical.shape[1],
    )

    sample_mean_physical = _physical_sample_mean(samples_physical)
    sample_median_physical = _physical_sample_median(samples_physical)

    # Correct definition: E[mttbar(sample)], not mttbar(E[sample]).
    sample_mean_mtt = samples_mtt.mean(axis=1).astype(np.float32)
    sample_trimmed_mean_mtt = _trimmed_mean(
        samples_mtt,
        trim_fraction=float(_cfg_get(predict_cfg, "mttbar_trim_fraction", 0.1)),
        axis=1,
    )

    physical_std = samples_physical.std(axis=1).astype(np.float32)
    mtt_std = samples_mtt.std(axis=1).astype(np.float32)

    mtt_q05, mtt_q16, mtt_q50, mtt_q84, mtt_q95, mtt_q99 = np.quantile(
        samples_mtt,
        [0.05, 0.16, 0.50, 0.84, 0.95, 0.99],
        axis=1,
    )

    arrays = {
        "pred_physical": pred_physical,
        "pred_mtt": pred_mtt,
        "samples_physical": samples_physical,
        "samples_mtt": samples_mtt.astype(np.float32),
        "sample_mean_physical": sample_mean_physical,
        "sample_median_physical": sample_median_physical,
        "sample_mean_mtt": sample_mean_mtt,
        "sample_trimmed_mean_mtt": sample_trimmed_mean_mtt,
        "mtt_std": mtt_std,
        "mtt_q05": mtt_q05.astype(np.float32),
        "mtt_q16": mtt_q16.astype(np.float32),
        "mtt_q50": mtt_q50.astype(np.float32),
        "mtt_q84": mtt_q84.astype(np.float32),
        "mtt_q95": mtt_q95.astype(np.float32),
        "mtt_q99": mtt_q99.astype(np.float32),
        "mtt_gt_1tev_sample_frac": (samples_mtt > 1000.0).mean(axis=1).astype(np.float32),
        "mtt_gt_1p5tev_sample_frac": (samples_mtt > 1500.0).mean(axis=1).astype(np.float32),
        "mtt_gt_2tev_sample_frac": (samples_mtt > 2000.0).mean(axis=1).astype(np.float32),
        "mtt_gt_5tev_sample_frac": (samples_mtt > 5000.0).mean(axis=1).astype(np.float32),
        "physical_std": physical_std,
    }
    if "pred_aux_mttbar" in result:
        arrays["pred_aux_mttbar"] = result["pred_aux_mttbar"].detach().cpu().numpy().astype(np.float32).reshape(-1)
    return arrays


def _write_flow_rows(
    writer,
    *,
    event_indices,
    sample_name: str,
    sample_path: str,
    arrays: dict[str, np.ndarray],
    has_truth: bool,
    truth_physical=None,
    truth_mtt=None,
    predict_cfg=None,
) -> int:
    n_rows = 0

    pred_physical = arrays["pred_physical"]
    pred_mtt_component_central = arrays["pred_mtt"]
    pred_mtt = _select_mttbar_summary(arrays, predict_cfg)
    sample_mean_physical = arrays["sample_mean_physical"]
    sample_median_physical = arrays["sample_median_physical"]
    physical_std = arrays["physical_std"]

    sample_mean_mtt = arrays["sample_mean_mtt"]
    sample_trimmed_mean_mtt = arrays["sample_trimmed_mean_mtt"]
    mtt_std = arrays["mtt_std"]
    mtt_q05 = arrays["mtt_q05"]
    mtt_q16 = arrays["mtt_q16"]
    mtt_q50 = arrays["mtt_q50"]
    mtt_q84 = arrays["mtt_q84"]
    mtt_q95 = arrays["mtt_q95"]
    mtt_q99 = arrays["mtt_q99"]

    for i, event_index in enumerate(event_indices):
        row = _row_base(event_index, sample_name, sample_path)

        row.update(
            {
                name: float(value)
                for name, value in zip(FLOW_CENTRAL_COLUMNS[:-2], pred_physical[i])
            }
        )
        row["pred_mttbar"] = float(pred_mtt[i])
        row["pred_mttbar_component_central"] = float(pred_mtt_component_central[i])

        row.update(
            {
                name: float(value)
                for name, value in zip(FLOW_PHYSICAL_SAMPLE_MEAN_COLUMNS, sample_mean_physical[i])
            }
        )

        row.update(
            {
                name: float(value)
                for name, value in zip(FLOW_PHYSICAL_SAMPLE_MEDIAN_COLUMNS, sample_median_physical[i])
            }
        )

        row.update(
            {
                name: float(value)
                for name, value in zip(FLOW_STD_COLUMNS, physical_std[i])
            }
        )

        row.update(
            {
                "pred_mttbar_sample_mean": float(sample_mean_mtt[i]),
                "pred_mttbar_sample_median": float(mtt_q50[i]),
                "pred_mttbar_sample_trimmed_mean": float(sample_trimmed_mean_mtt[i]),
                "pred_mttbar_sample_std": float(mtt_std[i]),
                "pred_mttbar_q05": float(mtt_q05[i]),
                "pred_mttbar_q16": float(mtt_q16[i]),
                "pred_mttbar_q50": float(mtt_q50[i]),
                "pred_mttbar_q84": float(mtt_q84[i]),
                "pred_mttbar_q95": float(mtt_q95[i]),
                "pred_mttbar_q99": float(mtt_q99[i]),
                "pred_mttbar_gt_1tev_sample_frac": float(arrays["mtt_gt_1tev_sample_frac"][i]),
                "pred_mttbar_gt_1p5tev_sample_frac": float(arrays["mtt_gt_1p5tev_sample_frac"][i]),
                "pred_mttbar_gt_2tev_sample_frac": float(arrays["mtt_gt_2tev_sample_frac"][i]),
                "pred_mttbar_gt_5tev_sample_frac": float(arrays["mtt_gt_5tev_sample_frac"][i]),
            }
        )
        if "pred_aux_mttbar" in arrays:
            row["pred_aux_mttbar"] = float(arrays["pred_aux_mttbar"][i])

        if has_truth:
            row.update(
                {
                    name: float(value)
                    for name, value in zip(TRUTH_COLUMNS[:-1], truth_physical[i])
                }
            )
            row["truth_mttbar"] = float(truth_mtt[i])
            if np.isfinite(truth_mtt[i]) and truth_mtt[i] > 0:
                samples_mtt = arrays["samples_mtt"][i]
                pit = float(np.mean(samples_mtt <= truth_mtt[i]))
                row.update(
                    {
                        "pred_mttbar_pit": pit,
                        "pred_mttbar_truth_quantile": pit,
                        "pred_mttbar_truth_above_q84": float(truth_mtt[i] > mtt_q84[i]),
                        "pred_mttbar_truth_below_q16": float(truth_mtt[i] < mtt_q16[i]),
                        "pred_mttbar_sample_mean_response": float(sample_mean_mtt[i] / truth_mtt[i]),
                        "pred_mttbar_q50_response": float(mtt_q50[i] / truth_mtt[i]),
                        "pred_mttbar_component_central_response": float(pred_mtt_component_central[i] / truth_mtt[i]),
                        "pred_mttbar_sample_mean_residual": float(sample_mean_mtt[i] - truth_mtt[i]),
                        "pred_mttbar_q50_residual": float(mtt_q50[i] - truth_mtt[i]),
                        "pred_mttbar_component_central_residual": float(pred_mtt_component_central[i] - truth_mtt[i]),
                    }
                )
                if "pred_aux_mttbar" in arrays:
                    row["pred_aux_mttbar_response"] = float(arrays["pred_aux_mttbar"][i] / truth_mtt[i])
                    row["pred_aux_mttbar_residual"] = float(arrays["pred_aux_mttbar"][i] - truth_mtt[i])

        writer.writerow(row)
        n_rows += 1

    return n_rows


def _write_deterministic_rows(
    writer,
    *,
    event_indices,
    sample_name: str,
    sample_path: str,
    pred_training,
    pred_physical,
    pred_mtt,
    has_truth: bool,
    truth_physical=None,
    truth_mtt=None,
    training_columns=None,
) -> int:
    n_rows = 0

    for i, event_index in enumerate(event_indices):
        row = _row_base(event_index, sample_name, sample_path)

        row.update(
            {
                name: float(value)
                for name, value in zip(training_columns or TRAINING_PREDICTION_COLUMNS, pred_training[i])
            }
        )

        row.update(
            {
                name: float(value)
                for name, value in zip(PHYSICAL_PREDICTION_COLUMNS[:-1], pred_physical[i])
            }
        )
        row["pred_mttbar"] = float(pred_mtt[i])

        if has_truth:
            row.update(
                {
                    name: float(value)
                    for name, value in zip(TRUTH_COLUMNS[:-1], truth_physical[i])
                }
            )
            row["truth_mttbar"] = float(truth_mtt[i])

        writer.writerow(row)
        n_rows += 1

    return n_rows


def _write_dataloader_predictions(
    dataloader,
    model,
    device,
    sample_name: str,
    sample_path: str,
    *,
    predict_cfg,
    run_dir: Path,
    output_csv: Path,
) -> dict[str, object]:
    output_mode = str(getattr(model, "output_mode", "deterministic")).lower()
    parameterisation = _target_parameterisation_from_model(model)
    has_truth_any = _truth_available_in_dataloader(dataloader)
    columns = _prediction_columns(output_mode, has_truth_any, parameterisation, getattr(model, "target_components", None))

    n_rows = 0
    sample_count = None
    central = None
    save_flow_samples = False

    raw_event_indices = []
    raw_samples_physical = []
    raw_samples_mttbar = []

    if output_mode == "flow":
        model_flow_cfg = getattr(model.full_config.model, "flow", {})
        sample_count = _cfg_get(predict_cfg, "flow_sample_count", None)

        if sample_count is None:
            sample_count = model_flow_cfg.get("predict_sample_count", 128)

        sample_count = int(sample_count)
        central = str(model_flow_cfg.get("central_prediction", "mean"))
        save_flow_samples = bool(_cfg_get(predict_cfg, "save_flow_samples", False))

        logger.info(
            "Flow prediction reduction: central=%s sample_count=%d save_flow_samples=%s.",
            central,
            sample_count,
            save_flow_samples,
        )

    log_memory("prediction loop start", logger)

    with output_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()

        with torch.inference_mode():
            for batch_idx, batch in enumerate(dataloader):
                batch = _batch_to_device(batch, device)
                event_indices = batch["event_index"].detach().cpu().numpy().reshape(-1)

                has_truth = "targets_physical" in batch
                truth_physical = None
                truth_mtt = None

                if has_truth:
                    truth_physical = batch["targets_physical"].detach().cpu().numpy().astype(np.float32)
                    truth_mtt = _mttbar_np(truth_physical)

                if output_mode == "flow":
                    arrays = _flow_prediction_arrays(
                        model,
                        batch,
                        sample_count=sample_count,
                        central=central,
                        predict_cfg=predict_cfg,
                    )

                    if save_flow_samples:
                        raw_event_indices.append(event_indices.astype(np.int64))
                        raw_samples_physical.append(arrays["samples_physical"].astype(np.float32))
                        raw_samples_mttbar.append(arrays["samples_mtt"].astype(np.float32))

                    n_rows += _write_flow_rows(
                        writer,
                        event_indices=event_indices,
                        sample_name=sample_name,
                        sample_path=sample_path,
                        arrays=arrays,
                        has_truth=has_truth,
                        truth_physical=truth_physical,
                        truth_mtt=truth_mtt,
                        predict_cfg=predict_cfg,
                    )

                else:
                    preds = model.predict_deterministic(batch)
                    pred_training = _unscale_predictions(
                        preds.detach().cpu().numpy().astype(np.float32),
                        batch,
                        model,
                    )
                    pred_physical = _physical_from_training_array(pred_training, parameterisation, fixed_top_mass=getattr(model, "fixed_top_mass", None))
                    pred_mtt = _mttbar_np(pred_physical)

                    n_rows += _write_deterministic_rows(
                        writer,
                        event_indices=event_indices,
                        sample_name=sample_name,
                        sample_path=sample_path,
                        pred_training=pred_training,
                        pred_physical=pred_physical,
                        pred_mtt=pred_mtt,
                        has_truth=has_truth,
                        truth_physical=truth_physical,
                        truth_mtt=truth_mtt,
                        training_columns=_training_prediction_columns(parameterisation, getattr(model, "target_components", None)),
                    )

                if (batch_idx + 1) % 10 == 0:
                    logger.info("Prediction progress: batches=%d rows=%d", batch_idx + 1, n_rows)
                    log_memory("prediction loop", logger)

    if save_flow_samples and raw_event_indices:
        samples_path = run_dir / "flow_samples.npz"
        np.savez_compressed(
            samples_path,
            event_index=np.concatenate(raw_event_indices, axis=0),
            samples_physical=np.concatenate(raw_samples_physical, axis=0),
            samples_mttbar=np.concatenate(raw_samples_mttbar, axis=0),
        )
        logger.info("Wrote raw flow samples to %s.", samples_path)

    log_memory("prediction loop end", logger)

    return {
        "n_predictions": n_rows,
        "has_truth": has_truth_any,
        "columns": columns,
        "flow_sample_count": sample_count,
        "flow_central": central,
        "save_flow_samples": save_flow_samples,
    }


def _predict_dataloader_deterministic(dataloader, model, device, sample_name: str, sample_path: str) -> pd.DataFrame:
    rows = []
    has_truth_any = False
    parameterisation = _target_parameterisation_from_model(model)
    training_columns = _training_prediction_columns(parameterisation, getattr(model, "target_components", None))

    with torch.inference_mode():
        for batch in dataloader:
            batch = _batch_to_device(batch, device)

            preds = model.predict_deterministic(batch)

            pred_training = _unscale_predictions(
                preds.detach().cpu().numpy().astype(np.float32),
                batch,
                model,
            )
            pred_physical = _physical_from_training_array(pred_training, parameterisation, fixed_top_mass=getattr(model, "fixed_top_mass", None))
            pred_mtt = _mttbar_np(pred_physical)

            event_indices = batch["event_index"].detach().cpu().numpy().reshape(-1)

            has_truth = "targets_physical" in batch
            has_truth_any = has_truth_any or has_truth

            if has_truth:
                truth_physical = batch["targets_physical"].detach().cpu().numpy().astype(np.float32)
                truth_mtt = _mttbar_np(truth_physical)

            for i, event_index in enumerate(event_indices):
                row = _row_base(event_index, sample_name, sample_path)

                row.update(
                    {
                        name: float(value)
                        for name, value in zip(training_columns, pred_training[i])
                    }
                )

                row.update(
                    {
                        name: float(value)
                        for name, value in zip(PHYSICAL_PREDICTION_COLUMNS[:-1], pred_physical[i])
                    }
                )
                row["pred_mttbar"] = float(pred_mtt[i])

                if has_truth:
                    row.update(
                        {
                            name: float(value)
                            for name, value in zip(TRUTH_COLUMNS[:-1], truth_physical[i])
                        }
                    )
                    row["truth_mttbar"] = float(truth_mtt[i])

                rows.append(row)

    columns = _prediction_columns("deterministic", has_truth_any, parameterisation, getattr(model, "target_components", None))
    return pd.DataFrame(rows, columns=columns)


def _predict_dataloader_flow(
    dataloader,
    model,
    device,
    sample_name: str,
    sample_path: str,
    *,
    sample_count: int,
    central: str,
    save_flow_samples: bool,
    run_dir: Path,
    predict_cfg=None,
) -> pd.DataFrame:
    rows = []
    has_truth_any = False

    raw_event_indices = []
    raw_samples_physical = []
    raw_samples_mttbar = []
    total_sampled_events = 0

    with torch.inference_mode():
        for batch in dataloader:
            batch = _batch_to_device(batch, device)

            arrays = _flow_prediction_arrays(
                model,
                batch,
                sample_count=sample_count,
                central=central,
                predict_cfg=predict_cfg,
            )

            event_indices = batch["event_index"].detach().cpu().numpy().reshape(-1)
            total_sampled_events += int(event_indices.size)

            if save_flow_samples:
                raw_event_indices.append(event_indices.astype(np.int64))
                raw_samples_physical.append(arrays["samples_physical"].astype(np.float32))
                raw_samples_mttbar.append(arrays["samples_mtt"].astype(np.float32))

            has_truth = "targets_physical" in batch
            has_truth_any = has_truth_any or has_truth

            if has_truth:
                truth_physical = batch["targets_physical"].detach().cpu().numpy().astype(np.float32)
                truth_mtt = _mttbar_np(truth_physical)
            else:
                truth_physical = None
                truth_mtt = None

            pred_mtt = _select_mttbar_summary(arrays, predict_cfg)

            for i, event_index in enumerate(event_indices):
                row = _row_base(event_index, sample_name, sample_path)

                row.update(
                    {
                        name: float(value)
                        for name, value in zip(FLOW_CENTRAL_COLUMNS[:-2], arrays["pred_physical"][i])
                    }
                )
                row["pred_mttbar"] = float(pred_mtt[i])
                row["pred_mttbar_component_central"] = float(arrays["pred_mtt"][i])

                row.update(
                    {
                        name: float(value)
                        for name, value in zip(FLOW_PHYSICAL_SAMPLE_MEAN_COLUMNS, arrays["sample_mean_physical"][i])
                    }
                )

                row.update(
                    {
                        name: float(value)
                        for name, value in zip(FLOW_PHYSICAL_SAMPLE_MEDIAN_COLUMNS, arrays["sample_median_physical"][i])
                    }
                )

                row.update(
                    {
                        name: float(value)
                        for name, value in zip(FLOW_STD_COLUMNS, arrays["physical_std"][i])
                    }
                )

                row.update(
                    {
                        "pred_mttbar_sample_mean": float(arrays["sample_mean_mtt"][i]),
                        "pred_mttbar_sample_median": float(arrays["mtt_q50"][i]),
                        "pred_mttbar_sample_trimmed_mean": float(arrays["sample_trimmed_mean_mtt"][i]),
                        "pred_mttbar_sample_std": float(arrays["mtt_std"][i]),
                        "pred_mttbar_q05": float(arrays["mtt_q05"][i]),
                        "pred_mttbar_q16": float(arrays["mtt_q16"][i]),
                        "pred_mttbar_q50": float(arrays["mtt_q50"][i]),
                        "pred_mttbar_q84": float(arrays["mtt_q84"][i]),
                        "pred_mttbar_q95": float(arrays["mtt_q95"][i]),
                        "pred_mttbar_q99": float(arrays["mtt_q99"][i]),
                        "pred_mttbar_gt_1tev_sample_frac": float(arrays["mtt_gt_1tev_sample_frac"][i]),
                        "pred_mttbar_gt_1p5tev_sample_frac": float(arrays["mtt_gt_1p5tev_sample_frac"][i]),
                        "pred_mttbar_gt_2tev_sample_frac": float(arrays["mtt_gt_2tev_sample_frac"][i]),
                        "pred_mttbar_gt_5tev_sample_frac": float(arrays["mtt_gt_5tev_sample_frac"][i]),
                    }
                )
                if "pred_aux_mttbar" in arrays:
                    row["pred_aux_mttbar"] = float(arrays["pred_aux_mttbar"][i])

                if has_truth:
                    row.update(
                        {
                            name: float(value)
                            for name, value in zip(TRUTH_COLUMNS[:-1], truth_physical[i])
                        }
                    )
                    row["truth_mttbar"] = float(truth_mtt[i])
                    if np.isfinite(truth_mtt[i]) and truth_mtt[i] > 0:
                        samples_mtt = arrays["samples_mtt"][i]
                        pit = float(np.mean(samples_mtt <= truth_mtt[i]))
                        row.update(
                            {
                                "pred_mttbar_pit": pit,
                                "pred_mttbar_truth_quantile": pit,
                                "pred_mttbar_truth_above_q84": float(truth_mtt[i] > arrays["mtt_q84"][i]),
                                "pred_mttbar_truth_below_q16": float(truth_mtt[i] < arrays["mtt_q16"][i]),
                                "pred_mttbar_sample_mean_response": float(arrays["sample_mean_mtt"][i] / truth_mtt[i]),
                                "pred_mttbar_q50_response": float(arrays["mtt_q50"][i] / truth_mtt[i]),
                                "pred_mttbar_component_central_response": float(arrays["pred_mtt"][i] / truth_mtt[i]),
                                "pred_mttbar_sample_mean_residual": float(arrays["sample_mean_mtt"][i] - truth_mtt[i]),
                                "pred_mttbar_q50_residual": float(arrays["mtt_q50"][i] - truth_mtt[i]),
                                "pred_mttbar_component_central_residual": float(arrays["pred_mtt"][i] - truth_mtt[i]),
                            }
                        )
                        if "pred_aux_mttbar" in arrays:
                            row["pred_aux_mttbar_response"] = float(arrays["pred_aux_mttbar"][i] / truth_mtt[i])
                            row["pred_aux_mttbar_residual"] = float(arrays["pred_aux_mttbar"][i] - truth_mtt[i])

                rows.append(row)

    if save_flow_samples:
        if total_sampled_events * int(sample_count) > 1_000_000:
            logger.warning(
                "Saving raw flow samples for %d events x %d samples. This can become very large for full production runs.",
                total_sampled_events,
                int(sample_count),
            )

        if raw_event_indices:
            samples_path = run_dir / "flow_samples.npz"
            np.savez_compressed(
                samples_path,
                event_index=np.concatenate(raw_event_indices, axis=0),
                samples_physical=np.concatenate(raw_samples_physical, axis=0),
                samples_mttbar=np.concatenate(raw_samples_mttbar, axis=0),
            )
            logger.info("Wrote raw flow samples to %s.", samples_path)

    columns = FLOW_PREDICTION_COLUMNS_WITH_TRUTH if has_truth_any else FLOW_PREDICTION_COLUMNS_NO_TRUTH
    return pd.DataFrame(rows, columns=columns)


def _predict_dataloader(
    dataloader,
    model,
    device,
    sample_name: str,
    sample_path: str,
    predict_cfg=None,
    run_dir: Path | None = None,
) -> pd.DataFrame:
    output_mode = str(getattr(model, "output_mode", "deterministic")).lower()

    if output_mode == "flow":
        model_flow_cfg = getattr(model.full_config.model, "flow", {})
        sample_count = _cfg_get(predict_cfg, "flow_sample_count", None)

        if sample_count is None:
            sample_count = model_flow_cfg.get("predict_sample_count", 128)

        central = str(model_flow_cfg.get("central_prediction", "mean"))
        save_flow_samples = bool(_cfg_get(predict_cfg, "save_flow_samples", False))

        if run_dir is None:
            raise ValueError("Flow prediction requires run_dir so optional raw samples have a defined output path.")

        return _predict_dataloader_flow(
            dataloader,
            model,
            device,
            sample_name,
            sample_path,
            sample_count=int(sample_count),
            central=central,
            save_flow_samples=save_flow_samples,
            run_dir=run_dir,
            predict_cfg=predict_cfg,
        )

    return _predict_dataloader_deterministic(
        dataloader,
        model,
        device,
        sample_name=sample_name,
        sample_path=sample_path,
    )


def predict_sample(
    sample_cfg,
    base_cfg,
    model,
    checkpoint_path,
    device,
    datamodule=None,
    batch_size=None,
    run_dir=None,
) -> pd.DataFrame:
    sample_name = _cfg_get(sample_cfg, "name", None)
    sample_path = _cfg_get(sample_cfg, "path", None)

    if sample_name is None or sample_path is None:
        raise ValueError("Each prediction sample requires both 'name' and 'path'.")

    if datamodule is None:
        from src.data.DataModuleTransformer import TransformerDataModule

        datamodule = TransformerDataModule(base_cfg)
        datamodule.setup()

    dataloader = datamodule.sample_dataloader(sample_cfg, batch_size=batch_size)

    logger.info("Predicting sample %s from %s using checkpoint %s.", sample_name, sample_path, checkpoint_path)

    return _predict_dataloader(
        dataloader,
        model,
        device,
        sample_name=sample_name,
        sample_path=sample_path,
        predict_cfg=base_cfg.get("predict", {}),
        run_dir=run_dir,
    )


def predict_samples(
    samples,
    base_cfg,
    model,
    checkpoint_path,
    device,
    datamodule=None,
    batch_size=None,
    run_dir=None,
) -> pd.DataFrame:
    frames = [
        predict_sample(
            sample_cfg,
            base_cfg,
            model,
            checkpoint_path,
            device,
            datamodule=datamodule,
            batch_size=batch_size,
            run_dir=run_dir,
        )
        for sample_cfg in samples
    ]

    if not frames:
        return pd.DataFrame(columns=PREDICTION_COLUMNS_NO_TRUTH)

    return pd.concat(frames, ignore_index=True)


def predict(datamodule, model, cfg) -> None:
    predict_cfg = cfg.get("predict", {})
    checkpoint_path = predict_cfg.get("checkpoint_path", None)

    if checkpoint_path is None:
        raise ValueError("Prediction requires a checkpoint path. Set 'predict.checkpoint_path'.")

    checkpoint_path = get_latest_checkpoint_path(checkpoint_path)

    run_dir = resolve_run_output_dir(cfg)
    output_csv_name = Path(str(predict_cfg.get("output_csv", "predictions.csv"))).name
    output_csv = run_dir / output_csv_name

    device = torch.device(set_execution_device(cfg.general.device))

    model = load_checkpoint_into_model(
        model,
        checkpoint_path,
        strict=bool(predict_cfg.get("strict_checkpoint", True)),
    ).to(device)
    model.eval()

    mean, std = _target_scale_from_model(model)
    with open_dict(cfg):
        cfg.dataset.target.mean = [float(x) for x in mean.tolist()]
        cfg.dataset.target.std = [float(x) for x in std.tolist()]

    datamodule.setup(stage="predict")
    log_memory("dataloader construction", logger)

    if _has_samples(predict_cfg):
        predictions = predict_samples(
            predict_cfg.samples,
            cfg,
            model,
            checkpoint_path,
            device,
            datamodule=datamodule,
            batch_size=predict_cfg.get("batch_size", None),
            run_dir=run_dir,
        )

        predictions.to_csv(output_csv, index=False, columns=predictions.columns.tolist())

        prediction_info = {
            "n_predictions": len(predictions),
            "has_truth": any(column.startswith("truth_") for column in predictions.columns),
            "columns": predictions.columns.tolist(),
            "flow_sample_count": predict_cfg.get("flow_sample_count", None),
            "flow_central": str(getattr(model.full_config.model, "flow", {}).get("central_prediction", "")),
            "save_flow_samples": bool(predict_cfg.get("save_flow_samples", False)),
            "mttbar_summary": str(predict_cfg.get("mttbar_summary", "")),
        }

    else:
        prediction_info = _write_dataloader_predictions(
            datamodule.predict_dataloader(),
            model,
            device,
            sample_name="test_split",
            sample_path=cfg.dataset.get("predict_set", cfg.dataset.get("input_h5_path", "")),
            predict_cfg=predict_cfg,
            run_dir=run_dir,
            output_csv=output_csv,
        )

    manifest = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "config_name": get_hydra_config_name(default="top_regression"),
        "prediction_mode": str(cfg.general.get("mode", "predict")),
        "model_output_mode": str(getattr(model, "output_mode", "deterministic")),
        "checkpoint_path": str(checkpoint_path),
        "model_checkpoint_dir": str(Path(checkpoint_path).parent),
        "input_h5_path": str(cfg.dataset.get("input_h5_path", "")),
        "target_source": str(cfg.dataset.get("target", {}).get("source", "")),
        "target_basis": str(cfg.dataset.get("target", {}).get("training_parameterisation", "")),
        "observable_losses_enabled": ",".join(
            name
            for name, section in (cfg.train.get("observable_losses", {}) or {}).items()
            if bool(section.get("enabled", False))
        ),
        "output_csv": str(output_csv),
        "n_predictions": str(prediction_info["n_predictions"]),
        "has_truth": str(bool(prediction_info["has_truth"])).lower(),
        "prediction_columns": ",".join(prediction_info["columns"]),
        "flow_point_estimate": str(prediction_info.get("flow_central", "")),
        "mttbar_summary": str(predict_cfg.get("mttbar_summary", "sample_median")),
        "flow_sample_count": str(prediction_info.get("flow_sample_count", "")),
        "save_flow_samples": str(bool(prediction_info.get("save_flow_samples", False))).lower(),
        "run_dir": str(run_dir),
    }

    manifest_path = run_dir / "prediction_manifest.txt"
    manifest_path.write_text("\n".join(f"{key}: {value}" for key, value in manifest.items()) + "\n")

    logger.info("Wrote %d regression predictions to %s.", int(prediction_info["n_predictions"]), output_csv)
    logger.info("Wrote prediction manifest to %s.", manifest_path)
