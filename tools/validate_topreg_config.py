#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from omegaconf import OmegaConf


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate and summarize a TopRegression config.")
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    errors: list[str] = []

    target = cfg.dataset.target
    model = cfg.model
    flow = model.get("flow", {})
    train = cfg.train

    print(f"config: {args.config}")
    print(f"run_name: {cfg.general.get('run_name')}")
    print(f"target_basis: {target.get('training_parameterisation')}")
    print(f"target_scaler: {target.get('scaler')}")
    print(f"model_mode: {model.get('output_mode')}")
    print(f"flow: type={flow.get('type')} layers={flow.get('num_layers')} hidden_dim={flow.get('hidden_dim')} bins={flow.get('num_bins')} tail_bound={flow.get('tail_bound')}")
    print(f"sample_loss: enabled={flow.get('training_sample_loss', {}).get('enabled')} weight={flow.get('training_sample_loss', {}).get('loss_weight')} samples={flow.get('training_sample_loss', {}).get('num_samples')}")
    print(f"tail_conditioning: enabled={flow.get('tail_conditioning', {}).get('enabled')} feed_into_flow={flow.get('tail_conditioning', {}).get('feed_into_flow')}")
    print(f"nll_weighting: enabled={train.nll_weighting.get('enabled')} alpha={train.nll_weighting.get('alpha')} max_weight={train.nll_weighting.get('max_weight')}")
    print(f"tail_sampler: enabled={train.tail_sampler.get('enabled')} natural_mixture_fraction={train.tail_sampler.get('natural_mixture_fraction')}")
    for name, section in train.get("observable_losses", {}).items():
        print(f"observable_loss.{name}: enabled={section.get('enabled')} weight={section.get('weight')} max_samples={section.get('max_samples', '')}")
    print(f"batches: train={cfg.dataset.get('train_batch_size')} val={cfg.dataset.get('val_batch_size')} test={cfg.dataset.get('test_batch_size')}")
    print(f"workers: train={cfg.dataset.get('train_num_workers')} val={cfg.dataset.get('val_num_workers')} test={cfg.dataset.get('test_num_workers')} predict={cfg.dataset.get('predict_num_workers')}")
    print(f"cache_dir: {cfg.dataset.cache.get('cache_dir')}")
    print(f"output_dir: {cfg.logging.train.get('output_dir')}")
    print(f"run_dir: {cfg.outputs.get('run_dir')}")

    yaml_text = OmegaConf.to_yaml(cfg).lower()
    if "robust_iqr" in yaml_text:
        errors.append("robust_iqr appears in active config")
    if target.get("training_parameterisation") != "ttbar_system_logdelta_s2":
        errors.append("target basis is not ttbar_system_logdelta_s2")
    if target.get("scaler") != "standard":
        errors.append("target scaler is not standard")
    if float(train.nll_weighting.get("max_weight", 0.0)) > 3.0:
        errors.append("nll_weighting.max_weight exceeds 3.0")
    if float(flow.get("training_sample_loss", {}).get("tail_weight_max", 0.0)) > 7.5:
        errors.append("training_sample_loss.tail_weight_max exceeds 7.5")
    if float(train.tail_sampler.get("natural_mixture_fraction", -1.0)) == 0.0:
        errors.append("tail_sampler.natural_mixture_fraction is 0.0")

    if errors:
        print("CONFIG_UNSAFE")
        for item in errors:
            print(f"- {item}")
        return 1
    print("CONFIG_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
