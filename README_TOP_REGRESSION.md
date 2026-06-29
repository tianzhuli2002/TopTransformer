# TopRegression Workflow

`TopRegression.py` is the entry point for dileptonic `ttbar` top-pair regression. The default production model is a transformer-conditioned normalising flow in the `ttbar_system_logdelta_s2` target basis with standard scaling and `top_queries` pooling.

## User-Facing Configs

- `configs/topreg_flow_mmd.yaml`: production config. Uses flow NLL, sample-level `mttbar` SmoothL1, q50 log-`mttbar`, response, CRPS, and top-system MMD losses.
- `configs/topreg_flow_nll.yaml`: likelihood-only baseline. Keeps the same target, architecture, NLL weighting, tail sampler, auxiliary head, and tail conditioning, but disables sample/observable losses.
- `configs/topreg_deterministic_mse.yaml`: deterministic MSE ablation. This is not the production model and should be used only to compare against the flow.

CMS-ZMF and robust-IQR variants are archived as research history. They are not active defaults.

## Default Settings

Full-training defaults are conservative for GPU batch reliability:

- batches: train `512`, val `1024`, test `512`
- workers: all dataloaders `0`
- `pin_memory: true`, `persistent_workers: false`
- trainer precision: `32-true`
- flow training sample loss: `4` samples
- observable losses: `8` samples
- MMD max samples: `1024`
- prediction flow samples: `128`
- cache chunk size: `4096`

Condor defaults request `1` CPU, `12GB` memory, `12GB` disk, and `1` GPU with `getenv = false` and `should_transfer_files = IF_NEEDED`.

## Common Commands

Smoke training, 10k events and one epoch:

```bash
scripts/topreg/smoke.sh
```

Smoke with prediction and plots:

```bash
SMOKE_PREDICT=1 scripts/topreg/smoke.sh
```

Full local/GPU train, predict, and plot:

```bash
scripts/topreg/train_predict_plot.sh
```

Train only:

```bash
scripts/topreg/train.sh
```

Predict from the best/latest checkpoint:

```bash
scripts/topreg/predict.sh
```

Plot an existing prediction CSV:

```bash
scripts/topreg/plot.sh
```

Condor probe and full run:

```bash
condor_submit scripts/topreg/condor_probe_gpu_fs.sub
condor_submit scripts/topreg/condor_full.sub
```

Slurm full run:

```bash
sbatch scripts/topreg/slurm_full.sbatch
```

Loss-only v4 tuning scan:

```bash
/home/leet/miniforge3/envs/TopTransformer/bin/python tuning/optuna_top_regression.py \
  --study-config tuning/study_configs/topreg_shape_scan_v4.yaml \
  --study-name topreg_shape_scan_v4 \
  --mode condor \
  --n-trials 1 \
  --max-parallel 1
```

Audit active cleanup state:

```bash
/home/leet/miniforge3/envs/TopTransformer/bin/python tools/audit_topreg_repo.py
```

## Overrides

All scripts source `scripts/topreg/env.sh`. Override paths and names with environment variables:

```bash
TRAIN_H5=/path/train.h5 \
PRED_H5=/path/predict.h5 \
RUN_NAME=my_run \
CACHE_DIR=/path/cache \
FLOW_SAMPLE_COUNT=128 \
scripts/topreg/train_predict_plot.sh
```

Outputs go under `${RUN_ROOT}`. By default this is `/home/leet/TopTransformer/runs/${RUN_NAME}` with predictions in `${RUN_ROOT}/run/predictions.csv` and plots in `${RUN_ROOT}/run/plots`.

## Inspection Tools

Validate a config:

```bash
/home/leet/miniforge3/envs/TopTransformer/bin/python tools/validate_topreg_config.py configs/topreg_flow_mmd.yaml
```

Summarize a run:

```bash
/home/leet/miniforge3/envs/TopTransformer/bin/python tools/summarize_topreg_run.py runs/topreg_flow_mmd
```
