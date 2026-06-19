# TopRegression Optuna Tuning

This package runs Optuna studies around the existing `TopRegression.py` Hydra entrypoint. The original flat controller remains available as `tuning/optuna_top_regression.py`; the staged workflow is implemented in `tuning/multifidelity_top_regression.py`.

Tail-aware top-regression flow configs and validation commands are documented in
[`docs/top_regression_tailaware.md`](../docs/top_regression_tailaware.md). The
first recommended tail-aware staged plan is
`tuning/study_configs/strongtail_tailaware_multifidelity.yaml`.

## Why Multi-Fidelity

Full studies such as 20 trials x 2M events x 30 epochs are expensive and slow to recover from. The multi-fidelity workflow first explores a narrow strong-tail search space cheaply on 500k events, promotes the best completed trials, then reruns those exact hyperparameters at 2M events. The final promoted candidates are exported for later full 9M training.

## Cache Prebuild

Do not launch parallel jobs into a new shared cache directory. If a stage sets `prebuild_cache: true`, the staged controller first runs one serial cache-building trial with `n_trials=1`, `max_parallel=1`, the stage `limit_events`, and `prebuild_epochs` epochs. It waits for that job to finish, then checks that the cache directory exists and no `*.build.lock` remains before starting parallel trials.

The tail-aware plan `strongtail_tailaware_multifidelity.yaml` sets
`prebuild_cache: true` for both the 500k and 2M stages. The prebuild trial runs
prediction as well as training, then skips plotting, so the shared training and
prediction caches exist before parallel trials start.

## Running the Controller

The Condor controller polls jobs and writes Optuna state from the login process. Run real studies in `tmux` or `nohup` so logout does not kill the controller.

## Manchester CSF3 Slurm Shape-MMD Studies

Dry-run the Manchester shape-focused Slurm plan:

```bash
python tuning/multifidelity_top_regression.py \
  --plan tuning/study_configs/shape_mmd_system_logdelta_multifidelity.yaml \
  --run-name shape_mmd_system_logdelta_dryrun \
  --mode slurm \
  --dry-run true
```

Run the Manchester Slurm study for real:

```bash
tmux new -s optuna_shape_mmd

cd /mnt/iusers01/fatpou01/phy01/w00238tl/scratch/TopTransformer

python tuning/multifidelity_top_regression.py \
  --plan tuning/study_configs/shape_mmd_system_logdelta_multifidelity.yaml \
  --run-name shape_mmd_system_logdelta_v1 \
  --mode slurm \
  --dry-run false
```

The Slurm backend writes per-trial `command.sh`, `run_slurm_trial.sh`,
`slurm_job_id.txt`, `slurm_submit_attempts.json`, `trial_exit_code.txt`,
`slurm.stdout.log`, and `slurm.stderr.log` under
`tuning_studies/<study>/<stage>/trials/trial_XXX/`. Dry runs create these files
but do not call `sbatch`.

## UChicago Condor Studies

Condor dry-run:

```bash
python tuning/optuna_top_regression.py \
  --study-config tuning/study_configs/strongtail_tailaware_500k.yaml \
  --study-name condor_compat_dryrun \
  --mode condor \
  --n-trials 2 \
  --max-parallel 1 \
  --limit-events 1024 \
  --max-epochs 1 \
  --dry-run true
```

Run the UChicago Condor study for real:

```bash
python tuning/multifidelity_top_regression.py \
  --plan tuning/study_configs/strongtail_tailaware_multifidelity.yaml \
  --run-name topflow_strongtail_tailaware_v1 \
  --mode condor \
  --dry-run false
```

## Summarising and Promotion

After a stage completes, promoted candidates are written to
`promoted_candidates.json` and `promoted_candidates.csv`. Rebuild them manually
with:

```bash
python tuning/promote_candidates.py \
  tuning_studies/shape_mmd_system_logdelta_v1/shape_500k_10ep \
  --top-n 8
```

Print a compact stage or run summary with:

```bash
python tuning/summarise_multifidelity.py \
  tuning_studies/shape_mmd_system_logdelta_v1
```

Dry-run the full staged plan:

```bash
cd /home/leet/TopTransformer
conda run -n TopTransformer python tuning/multifidelity_top_regression.py \
  --plan tuning/study_configs/strongtail_multifidelity.yaml \
  --run-name dryrun_multifidelity_test \
  --mode condor \
  --dry-run true
```

Run the full staged workflow:

```bash
tmux new -s optuna_multifidelity
cd /home/leet/TopTransformer
conda run -n TopTransformer python tuning/multifidelity_top_regression.py \
  --plan tuning/study_configs/strongtail_multifidelity.yaml \
  --run-name topflow_strongtail_multifidelity_v1 \
  --mode condor \
  --dry-run false
```

Detach with `Ctrl-b` then `d`; reattach with:

```bash
tmux attach -t optuna_multifidelity
```

## Running Individual Stages

Run only the 500k broad stage:

```bash
conda run -n TopTransformer python tuning/multifidelity_top_regression.py \
  --plan tuning/study_configs/strongtail_multifidelity.yaml \
  --run-name topflow_strongtail_multifidelity_v1 \
  --mode condor \
  --only-stage phase2_500k_10ep \
  --dry-run false
```

After the 500k stage has completed, run only the promoted 2M stage:

```bash
conda run -n TopTransformer python tuning/multifidelity_top_regression.py \
  --plan tuning/study_configs/strongtail_multifidelity.yaml \
  --run-name topflow_strongtail_multifidelity_v1 \
  --mode condor \
  --only-stage phase2_2M_20ep \
  --dry-run false
```

The 2M stage reads `tuning_studies/<run-name>/phase2_500k_10ep/promoted_candidates.json`. If it is missing, the controller rebuilds it from completed `objective.json` files in the source stage.

## Fixed Candidate Promotion

Promote candidates manually:

```bash
conda run -n TopTransformer python tuning/promote_candidates.py \
  tuning_studies/topflow_strongtail_multifidelity_v1/phase2_500k_10ep \
  --top-n 8
```

The JSON payload includes source trial number, source objective, trial parameters, and selected key metrics. Fixed-candidate stages pass those parameters back to Optuna as singleton categorical suggestions so `best_summary.json`, `best_command.sh`, and `trials_summary.csv` keep normal parameter fields.

## Summaries

Print a compact CSV table for a full run:

```bash
conda run -n TopTransformer python tuning/summarise_multifidelity.py \
  tuning_studies/topflow_strongtail_multifidelity_v1
```

Print one stage:

```bash
conda run -n TopTransformer python tuning/summarise_multifidelity.py \
  tuning_studies/topflow_strongtail_multifidelity_v1/phase2_2M_20ep
```

Package summary outputs for review:

```bash
tar \
  --exclude='*.ckpt' \
  --exclude='predictions.csv' \
  --exclude='*.pt' \
  --exclude='*.png' \
  -czf topflow_strongtail_multifidelity_v1_summary.tgz \
  tuning_studies/topflow_strongtail_multifidelity_v1
```

## Original Single-Study Controller

Local dry-run:

```bash
conda run -n TopTransformer python tuning/optuna_top_regression.py \
  --study-config tuning/study_configs/strongtail_phase1.yaml \
  --study-name smoke_dryrun \
  --mode local \
  --n-trials 2 \
  --limit-events 1024 \
  --max-epochs 1 \
  --dry-run true
```

Condor dry-run:

```bash
conda run -n TopTransformer python tuning/optuna_top_regression.py \
  --study-config tuning/study_configs/strongtail_phase1.yaml \
  --study-name smoke_condor_dryrun \
  --mode condor \
  --n-trials 2 \
  --max-parallel 1 \
  --limit-events 1024 \
  --max-epochs 1 \
  --dry-run true
```

Study outputs are written under `tuning_studies/<study_name>/`, including `study.sqlite3`, per-trial commands/logs/metrics/objectives, `best_overrides.yaml`, `best_summary.json`, `best_command.sh`, and `trials_summary.csv`.
