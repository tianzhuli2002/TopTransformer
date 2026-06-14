# TopTransformer

Direct ttbar dilepton top/antitop regression from reconstructed object inputs.

## What this repo expects
- Reconstructed H5 inputs under `/INPUTS/JET`, `/INPUTS/ELECTRON`, `/INPUTS/MUON`, `/INPUTS/GLOBAL`.
- Event-level regression targets under `/TARGETS/TOP` with fields:
	- `top_pt`, `top_eta`, `top_phi`, `top_m`
	- `antitop_pt`, `antitop_eta`, `antitop_phi`, `antitop_m`
- Targets are for MC training and validation only; prediction on data can run without targets.

## Setup

```bash
conda env create -f requirements.yaml
conda activate TopTransformer
pip install -e .
```

Requires Python 3.13 in the provided environment file.

## Run

Training:

```bash
python TopRegression.py general.mode=train
```

Prediction:

```bash
python TopRegression.py general.mode=predict
```

Plotting:

```bash
python TopRegression.py general.mode=plot outputs.run_dir=results/runs/top_regression/<run_tag>
```

The default config is `configs/top_regression.yaml`. Override `dataset.input_h5_path` and `predict.checkpoint_path` as needed.

Predictions and plots are written under `results/runs/<config_name>/<timestamp>/` by default. Pass
`outputs.run_dir=<path>` to make train, predict, and plot steps share a specific run directory.

## Notes
- `TopRegression.py` supports `train`, `predict`, and `plot`.
- `model.output_mode=deterministic` is the default; use `model.output_mode=flow` for the conditional spline flow.
- See `TOP_REGRESSION_PREP_AUDIT.md` for the implementation map and target-source notes.
