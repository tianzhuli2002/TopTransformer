#!/usr/bin/env python3
from __future__ import annotations

import re
import sys
from pathlib import Path

from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[1]
ACTIVE_CONFIGS = {
    "topreg_flow_mmd.yaml",
    "topreg_flow_nll.yaml",
    "topreg_deterministic_mse.yaml",
}
REQUIRED_IGNORES = {
    "runs/",
    "logs/",
    "tuning_studies/",
    "condor_outputs/",
    "sub_scripts/out/",
    "sub_scripts/err/",
    "*.ckpt",
    "*.pt",
    "*.sqlite3",
    "*.tgz",
    "*.tar",
    "*.bak*",
    "*_jobs_to_remove.txt",
    ".transformer_cache/",
}


def main() -> int:
    errors: list[str] = []
    configs = sorted(
        path.name
        for path in (REPO / "configs").glob("*.yaml")
        if path.name.startswith(("top_regression", "topreg_"))
    )
    if set(configs) != ACTIVE_CONFIGS:
        errors.append(f"active top-regression configs are {configs}, expected {sorted(ACTIVE_CONFIGS)}")

    prod_path = REPO / "configs" / "topreg_flow_mmd.yaml"
    prod = _load_config(prod_path, errors)
    if prod is not None:
        _check_prod(prod, errors)

    for path in sorted((REPO / "configs").glob("*.yaml")):
        _load_config(path, errors)

    _check_scripts(errors)
    _check_condor(errors)
    _check_gitignore(errors)

    if errors:
        print("TOPREG_AUDIT_FAIL")
        for item in errors:
            print(f"- {item}")
        return 1
    print("TOPREG_AUDIT_OK")
    print("active_configs:", ", ".join(sorted(ACTIVE_CONFIGS)))
    return 0


def _load_config(path: Path, errors: list[str]):
    try:
        return OmegaConf.load(path)
    except Exception as exc:
        errors.append(f"failed to load {path.relative_to(REPO)}: {exc}")
        return None


def _check_prod(cfg, errors: list[str]) -> None:
    checks = {
        "dataset.target.training_parameterisation": ("ttbar_system_logdelta_s2", cfg.dataset.target.get("training_parameterisation")),
        "dataset.target.scaler": ("standard", cfg.dataset.target.get("scaler")),
        "model.output_mode": ("flow", cfg.model.get("output_mode")),
    }
    for key, (expected, observed) in checks.items():
        if observed != expected:
            errors.append(f"production {key}={observed!r}, expected {expected!r}")
    if not bool(cfg.model.flow.training_sample_loss.get("enabled", False)):
        errors.append("production sample-level mttbar loss is disabled")
    if not bool(cfg.train.observable_losses.mmd_top_system.get("enabled", False)):
        errors.append("production MMD top-system loss is disabled")
    if not bool(cfg.train.observable_losses.mttbar_response.get("enabled", False)):
        errors.append("production response loss is disabled")
    if float(cfg.train.tail_sampler.get("natural_mixture_fraction", -1.0)) != 0.5:
        errors.append("production tail_sampler.natural_mixture_fraction is not 0.5")
    if float(cfg.model.flow.training_sample_loss.get("tail_weight_max", 0.0)) > 7.5:
        errors.append("production tail_weight_max exceeds 7.5")
    if float(cfg.train.nll_weighting.get("max_weight", 0.0)) > 3.0:
        errors.append("production nll_weighting.max_weight exceeds 3.0")

    text = OmegaConf.to_yaml(cfg).lower()
    if "robust_iqr" in text:
        errors.append("production config contains robust_iqr")
    if float(cfg.train.tail_sampler.get("natural_mixture_fraction", -1.0)) == 0.0:
        errors.append("production tail_sampler.natural_mixture_fraction is 0.0")
    if float(cfg.model.flow.training_sample_loss.get("loss_weight", 0.0)) == 0.05:
        errors.append("production training_sample_loss.loss_weight is 0.05")
    if float(cfg.model.flow.training_sample_loss.get("tail_weight_max", 0.0)) == 10.0:
        errors.append("production training_sample_loss.tail_weight_max is 10.0")
    if float(cfg.train.nll_weighting.get("max_weight", 0.0)) == 5.0:
        errors.append("production nll_weighting.max_weight is 5.0")
    if float(cfg.train.observable_losses.mmd_top_system.get("weight", 0.0)) == 0.2:
        errors.append("production mmd_top_system.weight is 0.2")


def _check_scripts(errors: list[str]) -> None:
    script_root = REPO / "scripts" / "topreg"
    if not script_root.is_dir():
        errors.append("scripts/topreg is missing")
        return
    plain_python = re.compile(r"(^|[;&|\s])python(\s|$)")
    for path in sorted(script_root.glob("*")):
        if path.suffix not in {".sh", ".sbatch"}:
            continue
        text = path.read_text()
        if plain_python.search(text):
            errors.append(f"{path.relative_to(REPO)} calls plain python")


def _check_condor(errors: list[str]) -> None:
    for path in sorted((REPO / "scripts" / "topreg").glob("*.sub")):
        text = path.read_text()
        if "should_transfer_files = IF_NEEDED" not in text:
            errors.append(f"{path.relative_to(REPO)} missing should_transfer_files = IF_NEEDED")
        for match in re.finditer(r"request_memory\s*=\s*(\d+)\s*GB", text, flags=re.IGNORECASE):
            if int(match.group(1)) > 16:
                errors.append(f"{path.relative_to(REPO)} requests more than 16GB by default")


def _check_gitignore(errors: list[str]) -> None:
    path = REPO / ".gitignore"
    lines = {line.strip() for line in path.read_text().splitlines() if line.strip() and not line.startswith("#")}
    missing = sorted(REQUIRED_IGNORES - lines)
    if missing:
        errors.append(f".gitignore missing patterns: {missing}")


if __name__ == "__main__":
    sys.exit(main())
