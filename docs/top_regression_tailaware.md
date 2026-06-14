# Tail-Aware Top-Regression Flow

The baseline `cartesian_logm` conditional flow is good globally, but rare high
truth `m_ttbar` events can remain compressed because NLL alone does not force
the final sample-mean estimator to be unbiased in sparse tails.

This implementation keeps the existing `cartesian_logm` path as the default.
All new behavior is opt-in through config overrides.

## Features

- `train.tail_sampler`: training-only weighted sampling by truth `m_ttbar`.
  Validation, prediction, plots, and summaries remain naturally distributed.
- `model.flow.training_sample_loss`: differentiable loss on sampled
  `m_ttbar`, using `E[m_ttbar(sample)]` and optional tail weights.
- `model.flow.tail_conditioning`: auxiliary bin classification and
  log-`m_ttbar` regression heads. When `feed_into_flow=true`, learned summaries
  are concatenated to the flow context.
- `dataset.target.fixed_top_mass`: experimental 6D cartesian target that drops
  the two log-mass coordinates and reconstructs energies with a fixed mass.
- `dataset.target.training_parameterisation=ttbar_system`: experimental target
  transform scaffold with validation utilities. It is not the recommended first
  production run.

## Configs

- `tuning/study_configs/strongtail_tailaware_500k.yaml`
- `tuning/study_configs/strongtail_tailaware_2M.yaml`
- `tuning/study_configs/strongtail_tailaware_fixedmass_500k.yaml`
- `tuning/study_configs/strongtail_ttbar_system_500k.yaml`
- `tuning/study_configs/strongtail_tailaware_multifidelity.yaml`

Recommended comparison:

1. Baseline `strongtail_phase2_500k.yaml` / `strongtail_phase2_2M.yaml`
2. Tail-aware `cartesian_logm`
3. Tail-aware fixed-mass cartesian
4. `ttbar_system` only after transform validation

## Validation

```bash
python tools/validate_top_regression_h5_truth.py --h5 /data/leet/TopTransformer/data/TtbarDilepton_TopRegression_partonic_truth_9M_even.h5 --max-events 100000 --chunk-size 100000
python tools/validate_tail_sampler.py --h5 /data/leet/TopTransformer/data/TtbarDilepton_TopRegression_partonic_truth_9M_even.h5 --max-events 500000 --sample-count 200000
python tools/validate_top_target_transforms.py
```

The multi-fidelity prebuild stage now runs prediction in a single serial trial
and skips plotting. This intentionally pre-creates both training and prediction
caches before parallel trials start.

## First Real Run

```bash
conda run -n TopTransformer python tuning/multifidelity_top_regression.py \
  --plan tuning/study_configs/strongtail_tailaware_multifidelity.yaml \
  --run-name topflow_strongtail_tailaware_v1 \
  --mode condor \
  --dry-run false
```

