import logging
import os
import random
import resource
import sys
from datetime import datetime
from pathlib import Path

from hydra.utils import to_absolute_path
import numpy as np
import torch


def rss_mb() -> float:
    """Return current process RSS in MB, preferring psutil when available."""
    try:
        import psutil

        return float(psutil.Process(os.getpid()).memory_info().rss) / 1024.0**2
    except Exception:
        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin":
            return float(usage) / 1024.0**2
        return float(usage) / 1024.0


def log_memory(label: str, logger: logging.Logger | None = None) -> None:
    target_logger = logger or logging.getLogger(__name__)
    target_logger.info("MEMORY %s: rss=%.1f MB", label, rss_mb())


class ColoredHeaderFormatter(logging.Formatter):
    RESET = "\033[0m"
    DIM = "\033[2m"
    BOLD = "\033[1m"
    NAME = "\033[36m"
    LEVEL_STYLES = {
        logging.DEBUG: "\033[36m",
        logging.INFO: "\033[32m",
        logging.WARNING: "\033[33m",
        logging.ERROR: "\033[31m",
        logging.CRITICAL: "\033[1;37;41m",
    }

    def format(self, record: logging.LogRecord) -> str:
        colored_record = logging.makeLogRecord(record.__dict__.copy())
        level_style = self.LEVEL_STYLES.get(record.levelno, self.BOLD)
        colored_record.levelname = f"{level_style}[{record.levelname:^8}]{self.RESET}"
        colored_record.name = f"{self.NAME}{record.name}{self.RESET}"

        rendered = super().format(colored_record)
        if self.usesTime():
            timestamp = self.formatTime(record, self.datefmt)
            rendered = rendered.replace(timestamp, f"{self.DIM}{timestamp}{self.RESET}", 1)

        return rendered


def should_use_colors(color_mode: object, stream: object) -> bool:
    if os.getenv("NO_COLOR"):
        return False

    if isinstance(color_mode, bool):
        return color_mode

    mode = str(color_mode).lower()
    if mode in {"false", "off", "no", "0"}:
        return False
    if mode in {"true", "on", "yes", "1", "always"}:
        return True

    return hasattr(stream, "isatty") and stream.isatty()


def setup_logging(cfg) -> logging.Logger:
    log_cfg = getattr(cfg, "logging", None)
    level_name = str(getattr(log_cfg, "level", "INFO")).upper()
    level = getattr(logging, level_name, logging.INFO)
    log_format = str(
        getattr(
            log_cfg,
            "format",
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        )
    )
    date_format = str(getattr(log_cfg, "datefmt", "%Y-%m-%d %H:%M:%S"))
    file_path = getattr(log_cfg, "file", None)
    capture_warnings = bool(getattr(log_cfg, "capture_warnings", True))
    color_mode = getattr(log_cfg, "colors", "auto")

    console_handler = logging.StreamHandler(stream=sys.stderr)
    formatter_cls = ColoredHeaderFormatter if should_use_colors(color_mode, console_handler.stream) else logging.Formatter
    console_handler.setFormatter(formatter_cls(log_format, datefmt=date_format))

    handlers: list[logging.Handler] = [console_handler]

    if file_path:
        resolved_file_path = resolve_runtime_path(file_path)
        ensure_parent_dir(resolved_file_path)
        file_handler = logging.FileHandler(resolved_file_path)
        file_handler.setFormatter(logging.Formatter(log_format, datefmt=date_format))
        handlers.append(file_handler)

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.setLevel(level)
    for handler in handlers:
        root_logger.addHandler(handler)

    logging.captureWarnings(capture_warnings)

    logger = logging.getLogger("TopRegression")
    logger.setLevel(level)
    return logger


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def set_execution_device(cfg_device: str) -> str:
    logger = logging.getLogger(__name__)

    if cfg_device is None:
        return "cpu"

    if cfg_device == "gpu":
        cfg_device = "cuda"

    if cfg_device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA requested but unavailable. Falling back to CPU.")
        return "cpu"

    if cfg_device == "mps" and not torch.backends.mps.is_available():
        logger.warning("MPS requested but unavailable. Falling back to CPU.")
        return "cpu"

    return cfg_device


def resolve_runtime_path(path_str: str) -> str:
    if path_str is None:
        return None
    return to_absolute_path(path_str)


def ensure_parent_dir(path_str: str) -> None:
    parent = Path(path_str).parent
    parent.mkdir(parents=True, exist_ok=True)


def safe_path_name(text: object, default: str = "run") -> str:
    """Convert arbitrary text into a filesystem-safe path component."""
    value = str(text) if text is not None else default
    cleaned = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in value)
    cleaned = cleaned.strip("_")
    return cleaned or default


def get_hydra_config_name(default: str = "config") -> str:
    """Return the active Hydra config name when available."""
    try:
        from hydra.core.hydra_config import HydraConfig

        if HydraConfig.initialized():
            config_name = HydraConfig.get().job.config_name
            if config_name:
                return str(config_name)
    except Exception:
        pass
    return default


def resolve_run_output_dir(cfg, *, create: bool = True) -> Path:
    """Resolve a top-regression run-specific output directory.

    Priority:
      1. outputs.run_dir if explicitly set.
      2. outputs.base_dir / <config_name> / <YYYYMMDD_HHMMSS>.
    """
    outputs_cfg = cfg.get("outputs", {}) if hasattr(cfg, "get") else getattr(cfg, "outputs", {})

    run_dir = outputs_cfg.get("run_dir", None) if hasattr(outputs_cfg, "get") else getattr(outputs_cfg, "run_dir", None)
    if run_dir:
        path = Path(resolve_runtime_path(str(run_dir)))
        if create:
            path.mkdir(parents=True, exist_ok=True)
        return path

    base_dir = outputs_cfg.get("base_dir", "results/runs") if hasattr(outputs_cfg, "get") else getattr(outputs_cfg, "base_dir", "results/runs")
    base_dir = Path(resolve_runtime_path(str(base_dir)))

    config_name = safe_path_name(get_hydra_config_name(default="top_regression"))
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = base_dir / config_name / timestamp

    counter = 1
    while path.exists():
        path = base_dir / config_name / f"{timestamp}_{counter:02d}"
        counter += 1

    if create:
        path.mkdir(parents=True, exist_ok=False)
    return path


def get_latest_checkpoint_path(checkpoint_dir: str) -> str:
    checkpoint_dir = resolve_runtime_path(checkpoint_dir)

    if os.path.isfile(checkpoint_dir):
        return checkpoint_dir

    if not os.path.isdir(checkpoint_dir):
        raise FileNotFoundError(f"Checkpoint path not found: {checkpoint_dir}")

    root = Path(checkpoint_dir)
    checkpoints = [path for path in root.rglob("*.ckpt") if path.is_file()]
    if not checkpoints:
        raise ValueError(f"No .ckpt files found under {checkpoint_dir}")

    def sort_key(path: Path):
        parts = path.parts
        version_rank = -1
        for part in reversed(parts):
            if part.startswith("version_"):
                try:
                    version_rank = int(part.split("_", 1)[1])
                except ValueError:
                    version_rank = -1
                break
        return (version_rank, path.stat().st_mtime, path.name != "last.ckpt", str(path))

    checkpoints.sort(key=sort_key)
    for path in reversed(checkpoints):
        if path.name != "last.ckpt":
            return str(path)
    return str(checkpoints[-1])


def load_checkpoint_into_model(model: torch.nn.Module, ckpt_path: str, *, strict: bool = True) -> torch.nn.Module:
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    checkpoint_has_aux_mttbar = any(str(key).startswith("aux_mttbar_head.") for key in state_dict)
    model_has_aux_mttbar = getattr(model, "aux_mttbar_head", None) is not None
    if checkpoint_has_aux_mttbar and not model_has_aux_mttbar:
        raise ValueError(
            "Checkpoint contains auxiliary mttbar head weights but "
            "model.auxiliary.mttbar.enabled=false. Use the matching training config or enable the aux head."
        )
    model.load_state_dict(state_dict, strict=bool(strict))
    return model

def set_execution_device(cfg_device: str) -> str:
    logger = logging.getLogger(__name__)

    if cfg_device is None:
        return "cpu"

    if cfg_device == "gpu":
        cfg_device = "cuda"

    if cfg_device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA requested but unavailable. Falling back to CPU.")
        return "cpu"

    if cfg_device == "mps" and not torch.backends.mps.is_available():
        logger.warning("MPS requested but unavailable. Falling back to CPU.")
        return "cpu"

    return cfg_device

## This section defines the factories for models and datasets

def _selected_model_name(cfg) -> str:
    model_cfg = getattr(cfg, "model", None)
    if model_cfg is not None:
        model_name = model_cfg.get("name", None)
        if model_name is not None:
            return str(model_name).lower()
    return str(cfg.general.model).lower()

def dataset_factory(cfg):
    dataset_name = _selected_model_name(cfg)
    if "transformer" in dataset_name:
        from src.data.DataModuleTransformer import TransformerDataModule
        return TransformerDataModule(cfg)
    else:
        raise ValueError(f"Unsupported dataset name: {dataset_name}")

def model_factory(cfg, datamodule=None):
    model_name = _selected_model_name(cfg)
    if "transformer" in model_name:
        from src.models.Transformer import TransformerModel
        return TransformerModel(cfg, datamodule=datamodule)
    else:
        raise ValueError(f"Unsupported model name: {model_name}")
