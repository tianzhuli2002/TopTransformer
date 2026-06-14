# TopRegression Tail-Aware Production Runbook

Canonical active configs:

- `configs/top_regression.yaml`: base schema and defaults.
- `configs/top_regression_cartesian_flow_tailaware_full.yaml`: full 9M production training.
- `configs/top_regression_cartesian_flow_tailaware_2M_smoke.yaml`: 2M single-candidate confirmation.
- `configs/top_regression_cartesian_flow_tailaware_debug.yaml`: 1024-event syntax/smoke config.

Archived configs are under `configs/archive/top_regression/`. Archived
submission scripts are under `sub_scripts/archive/top_regression/`.

## Production Setup

The full config trains the cartesian-logm 8D transformer plus conditional spline
flow with:

- tail-stratified training sampler;
- sampled `m_ttbar` training loss;
- tail-conditioning bin and log-`m_ttbar` heads;
- auxiliary log-`m_ttbar` head;
- simple cache at `/data/leet/TopTransformer/data/.transformer_cache/top_regression_tailaware_full`;
- run outputs at `/home/leet/TopTransformer/runs/top_regression_tailaware_full` by default.

The production config does not use fixed-top-mass mode or `ttbar_system`.

## Submit Jobs

Training only:

```bash
cd /home/leet/TopTransformer/sub_scripts
condor_submit top_regression_tailaware_train.sub
```

Predict and plot using an existing checkpoint:

```bash
cd /home/leet/TopTransformer/sub_scripts
condor_submit top_regression_tailaware_predict_plot.sub
```

Train, then predict and plot in one job:

```bash
cd /home/leet/TopTransformer/sub_scripts
condor_submit top_regression_tailaware_all.sub
```

Use a custom run name:

```bash
cd /home/leet/TopTransformer/sub_scripts
RUN_NAME=top_regression_tailaware_full_v2 condor_submit top_regression_tailaware_all.sub
```

Use a specific checkpoint for predict and plot:

```bash
cd /home/leet/TopTransformer/sub_scripts
CKPT=/path/to/checkpoint.ckpt condor_submit top_regression_tailaware_predict_plot.sub
```

If `CKPT=auto`, the predict script searches under
`/home/leet/TopTransformer/runs/${RUN_NAME}/training_logs`, preferring a
checkpoint with `best` in the filename and otherwise using the newest `.ckpt`.

## Monitor

```bash
condor_q "$USER"
tail -f /home/leet/TopTransformer/sub_scripts/err/top_regression_tailaware_train.<cluster>.0.err
tail -f /home/leet/TopTransformer/sub_scripts/out/top_regression_tailaware_train.<cluster>.0.out
```

The active submit files write logs to:

- `sub_scripts/logs/`
- `sub_scripts/out/`
- `sub_scripts/err/`

## Dry Run

Print commands without running TopRegression:

```bash
cd /home/leet/TopTransformer
DRY_RUN=1 bash sub_scripts/top_regression_tailaware_train.sh
DRY_RUN=1 bash sub_scripts/top_regression_tailaware_predict_plot.sh
DRY_RUN=1 bash sub_scripts/top_regression_tailaware_all.sh
```

## Package Results

```bash
cd /home/leet/TopTransformer
tar \
  --exclude='*.ckpt' \
  --exclude='predictions.csv' \
  --exclude='*.pt' \
  --exclude='*.png' \
  -czf top_regression_tailaware_full_summary.tgz \
  runs/top_regression_tailaware_full
```
