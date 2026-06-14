from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


KEY_METRICS = (
    "val_nll",
    "val_mttbar_sample_mean_mae",
    "val_mttbar_sample_mean_response_mean",
    "val_mttbar_sample_q50_response_mean",
    "val_mttbar_tail_gt_1TeV_response",
    "val_mttbar_sample_mean_response_mean_bin_800_1000",
    "val_mttbar_sample_mean_response_mean_bin_1000_1500",
    "val_mttbar_sample_mean_response_mean_bin_gt_1500",
    "val_mttbar_truth_pit_mean",
    "val_mttbar_sample_68_coverage",
)


def collect_completed_trials(study_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted((study_dir / "trials").glob("trial_*/objective.json")):
        try:
            payload = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        objective = _finite_float(payload.get("objective"))
        params = payload.get("trial_params") or {}
        if objective is None or not isinstance(params, dict) or not params:
            continue
        trial_name = path.parent.name
        source_trial_number = _trial_number(trial_name)
        metrics = payload.get("raw_metrics") or {}
        rows.append(
            {
                "source_trial_number": source_trial_number,
                "source_trial_name": trial_name,
                "source_trial_dir": str(path.parent),
                "source_objective": objective,
                "trial_params": dict(params),
                "metrics": {key: metrics[key] for key in KEY_METRICS if key in metrics},
            }
        )
    rows.sort(key=lambda row: (float(row["source_objective"]), int(row["source_trial_number"])))
    return rows


def promote_top_candidates(source_study_dir: Path, top_n: int, output_json: Path, output_csv: Path | None = None) -> dict[str, Any]:
    candidates = collect_completed_trials(source_study_dir)[: int(top_n)]
    payload = {
        "source_study_dir": str(source_study_dir),
        "top_n": int(top_n),
        "candidates": candidates,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    if output_csv is not None:
        write_candidates_csv(candidates, output_csv)
    return payload


def write_candidates_csv(candidates: list[dict[str, Any]], path: Path) -> None:
    rows: list[dict[str, Any]] = []
    for candidate in candidates:
        row = {
            "source_trial_number": candidate.get("source_trial_number"),
            "source_objective": candidate.get("source_objective"),
        }
        row.update({key: candidate.get("metrics", {}).get(key) for key in KEY_METRICS})
        row.update({f"param_{key}": value for key, value in candidate.get("trial_params", {}).items()})
        rows.append(row)
    if not rows:
        path.write_text("")
        return
    keys = ["source_trial_number", "source_objective"]
    keys.extend(KEY_METRICS)
    keys.extend(sorted({key for row in rows for key in row if key.startswith("param_")}))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _trial_number(name: str) -> int:
    try:
        return int(name.rsplit("_", 1)[1])
    except (IndexError, ValueError):
        return -1


def _finite_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Promote top Optuna trial parameters to fixed-candidate JSON.")
    parser.add_argument("source_study_dir", type=Path)
    parser.add_argument("--top-n", type=int, required=True)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-csv", type=Path, default=None)
    args = parser.parse_args()
    output_json = args.output_json or (args.source_study_dir / "promoted_candidates.json")
    output_csv = args.output_csv or output_json.with_suffix(".csv")
    payload = promote_top_candidates(args.source_study_dir, args.top_n, output_json, output_csv)
    print(f"wrote {len(payload['candidates'])} candidates to {output_json}")


if __name__ == "__main__":
    main()
