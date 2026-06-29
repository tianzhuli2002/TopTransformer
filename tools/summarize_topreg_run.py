#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize a TopRegression run directory.")
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir

    print(f"run_dir: {run_dir}")
    print(f"best_checkpoint: {_best_checkpoint(run_dir) or 'missing'}")
    print(f"predictions_csv: {_first_existing([run_dir / 'run' / 'predictions.csv', run_dir / 'predictions.csv']) or 'missing'}")
    plots_dir = _first_existing([run_dir / "run" / "plots", run_dir / "plots"])
    print(f"plots_dir: {plots_dir or 'missing'}")

    for path in sorted(run_dir.glob("training_logs/**/metrics_summary.json"))[-3:]:
        print(f"metrics_summary: {path}")
        try:
            payload = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        for key in ("best_val_loss", "best_val_rmse", "best_checkpoint_path", "final_epoch"):
            if key in payload:
                print(f"  {key}: {payload[key]}")

    for name in (
        "mttbar_binned_response_summary.csv",
        "mttbar_pit_summary.csv",
        "flow_coverage_summary.csv",
        "regression_summary.csv",
    ):
        found = list(run_dir.glob(f"**/{name}"))
        if found:
            print(f"{name}: {found[-1]}")
    return 0


def _best_checkpoint(run_dir: Path) -> Path | None:
    explicit = run_dir / "best_checkpoint.txt"
    if explicit.exists():
        text = explicit.read_text().strip()
        if text:
            return Path(text)
    ckpts = [path for path in run_dir.glob("training_logs/**/*.ckpt") if path.name != "last.ckpt"]
    if not ckpts:
        ckpts = list(run_dir.glob("training_logs/**/*.ckpt"))
    return max(ckpts, key=lambda path: path.stat().st_mtime) if ckpts else None


def _first_existing(paths: list[Path]) -> Path | None:
    for path in paths:
        if path.exists():
            return path
    return None


if __name__ == "__main__":
    raise SystemExit(main())
