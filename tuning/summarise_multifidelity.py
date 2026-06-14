from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any


COLUMNS = [
    "stage",
    "trial",
    "objective",
    "val_nll",
    "MAE",
    "global_sample_response",
    "q50_response",
    "tail_gt1TeV_response",
    "response_800_1000",
    "response_1000_1500",
    "response_gt1500",
    "PIT",
    "coverage68",
    "truth_gt1TeV_frac",
    "pred_mean_gt1TeV_frac",
    "truth_gt1p5TeV_frac",
    "pred_mean_gt1p5TeV_frac",
    "truth_gt2TeV_frac",
    "pred_mean_gt2TeV_frac",
    "LR",
    "alpha",
    "max_weight",
    "aux_weight",
    "hidden_dim",
    "num_bins",
    "sample_loss_weight",
    "tail_sampler_mix",
    "tail_class_weight",
    "tail_reg_weight",
]


METRICS = {
    "val_nll": "val_nll",
    "MAE": "val_mttbar_sample_mean_mae",
    "global_sample_response": "val_mttbar_sample_mean_response_mean",
    "q50_response": "val_mttbar_sample_q50_response_mean",
    "tail_gt1TeV_response": "val_mttbar_tail_gt_1TeV_response",
    "response_800_1000": "val_mttbar_sample_mean_response_mean_bin_800_1000",
    "response_1000_1500": "val_mttbar_sample_mean_response_mean_bin_1000_1500",
    "response_gt1500": "val_mttbar_sample_mean_response_mean_bin_gt_1500",
    "PIT": "val_mttbar_truth_pit_mean",
    "coverage68": "val_mttbar_sample_68_coverage",
    "truth_gt1TeV_frac": "val_mttbar_truth_gt_1tev_frac",
    "pred_mean_gt1TeV_frac": "val_mttbar_sample_mean_gt_1tev_frac",
    "truth_gt1p5TeV_frac": "val_mttbar_truth_gt_1p5tev_frac",
    "pred_mean_gt1p5TeV_frac": "val_mttbar_sample_mean_gt_1p5tev_frac",
    "truth_gt2TeV_frac": "val_mttbar_truth_gt_2tev_frac",
    "pred_mean_gt2TeV_frac": "val_mttbar_sample_mean_gt_2tev_frac",
}


PARAMS = {
    "LR": "train.learning_rate",
    "alpha": "train.nll_weighting.alpha",
    "max_weight": "train.nll_weighting.max_weight",
    "aux_weight": "model.auxiliary.mttbar.loss_weight",
    "hidden_dim": "model.flow.hidden_dim",
    "num_bins": "model.flow.num_bins",
    "sample_loss_weight": "model.flow.training_sample_loss.loss_weight",
    "tail_sampler_mix": "train.tail_sampler.natural_mixture_fraction",
    "tail_class_weight": "model.flow.tail_conditioning.loss_weight_class",
    "tail_reg_weight": "model.flow.tail_conditioning.loss_weight_regression",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Print compact CSV summaries for one stage or a multi-stage run.")
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    rows = collect_rows(args.path)
    writer = csv.DictWriter(sys.stdout, fieldnames=COLUMNS, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)


def collect_rows(path: Path) -> list[dict[str, Any]]:
    stage_dirs = _stage_dirs(path)
    rows: list[dict[str, Any]] = []
    for stage_dir in stage_dirs:
        for objective_path in sorted((stage_dir / "trials").glob("trial_*/objective.json")):
            try:
                payload = json.loads(objective_path.read_text())
            except json.JSONDecodeError:
                continue
            rows.append(_row_from_payload(stage_dir.name, objective_path.parent.name, payload))
    rows.sort(key=lambda row: (row["stage"], _trial_number(str(row["trial"]))))
    return rows


def _stage_dirs(path: Path) -> list[Path]:
    if (path / "trials").is_dir():
        return [path]
    return sorted(child for child in path.iterdir() if (child / "trials").is_dir())


def _row_from_payload(stage: str, trial_name: str, payload: dict[str, Any]) -> dict[str, Any]:
    metrics = payload.get("raw_metrics") or {}
    params = payload.get("trial_params") or {}
    row: dict[str, Any] = {
        "stage": stage,
        "trial": _trial_number(trial_name),
        "objective": _fmt(payload.get("objective")),
    }
    for column, key in METRICS.items():
        row[column] = _fmt(metrics.get(key))
    for column, key in PARAMS.items():
        row[column] = params.get(key, "")
    return row


def _trial_number(name: str) -> int:
    try:
        return int(name.rsplit("_", 1)[1])
    except (IndexError, ValueError):
        return -1


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    try:
        return f"{float(value):.6g}"
    except (TypeError, ValueError):
        return str(value)


if __name__ == "__main__":
    main()
