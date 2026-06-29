import logging
import json
from pathlib import Path

import lightning as L
import torch
from omegaconf import DictConfig
from lightning.pytorch.callbacks import Callback, EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger

from src.utils.utils import set_execution_device, set_seed

logger = logging.getLogger(__name__)


class BestCheckpointLogger(Callback):
    """Log the current best validation checkpoint after validation."""

    def on_validation_epoch_end(self, trainer, pl_module):
        checkpoint_callback = trainer.checkpoint_callback
        if checkpoint_callback is None:
            return

        best_metric_value = checkpoint_callback.best_model_score
        best_path = checkpoint_callback.best_model_path
        monitor = checkpoint_callback.monitor

        if best_metric_value is not None and best_path:
            logger.info(
                "Best checkpoint so far: epoch=%d, %s=%.6f, path=%s",
                trainer.current_epoch,
                monitor,
                float(best_metric_value.detach().cpu()),
                best_path,
            )


class MetricsSummaryWriter(Callback):
    """Write a compact per-run metrics summary for sweep aggregation."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.best_val_loss = None
        self.best_val_rmse = None

    @staticmethod
    def _to_float(value):
        if value is None:
            return None
        if torch.is_tensor(value):
            return float(value.detach().cpu())
        return float(value)

    def _update_best_metrics(self, trainer):
        val_loss = self._to_float(trainer.callback_metrics.get("val_loss"))
        val_rmse = self._to_float(trainer.callback_metrics.get("val_rmse"))
        if val_loss is not None and (self.best_val_loss is None or val_loss < self.best_val_loss):
            self.best_val_loss = val_loss
        if val_rmse is not None and (self.best_val_rmse is None or val_rmse < self.best_val_rmse):
            self.best_val_rmse = val_rmse

    def _callback_metrics_summary(self, trainer):
        summary = {}
        for key, value in trainer.callback_metrics.items():
            try:
                metric_value = self._to_float(value)
            except Exception:
                continue
            if metric_value is not None:
                summary[str(key)] = metric_value
        return summary

    def on_validation_epoch_end(self, trainer, pl_module):
        if not trainer.sanity_checking:
            self._update_best_metrics(trainer)

    def on_train_epoch_end(self, trainer, pl_module):
        self._update_best_metrics(trainer)

    def on_fit_end(self, trainer, pl_module):
        try:
            logger_obj = trainer.logger
            log_dir_value = getattr(logger_obj, "log_dir", None) if logger_obj is not None else None
            if not log_dir_value:
                return
            log_dir = Path(log_dir_value)
            log_dir.mkdir(parents=True, exist_ok=True)

            checkpoint_callback = trainer.checkpoint_callback
            self._update_best_metrics(trainer)
            if checkpoint_callback is not None and checkpoint_callback.best_model_score is not None:
                best_metric_value = self._to_float(checkpoint_callback.best_model_score)
                if checkpoint_callback.monitor == "val_loss":
                    self.best_val_loss = best_metric_value
                elif checkpoint_callback.monitor == "val_rmse":
                    self.best_val_rmse = best_metric_value

            general_cfg = self.cfg.get("general", {})
            model_cfg = self.cfg.get("model", {})
            model_name = str(general_cfg.get("model", model_cfg.get("name", ""))).lower()

            learning_rate = self._to_float(self.cfg.train.get("learning_rate", self.cfg.train.get("lr", None)))
            weight_decay = self._to_float(self.cfg.train.get("weight_decay", None))

            common_summary = {
                "run_name": self.cfg.logging.train.experiment_name,
                "model": model_name,
                "learning_rate": learning_rate,
                "weight_decay": weight_decay,
                "optimizer": str(self.cfg.train.get("optimizer", "")),
                "monitor_metric": str(self.cfg.train.get("monitor_metric", "val_loss")),
                "monitor_mode": str(self.cfg.train.get("monitor_mode", "min")),
                "best_val_loss": self.best_val_loss,
                "best_val_rmse": self.best_val_rmse,
                "best_checkpoint_path": checkpoint_callback.best_model_path if checkpoint_callback is not None else "",
                "last_checkpoint_path": checkpoint_callback.last_model_path if checkpoint_callback is not None else "",
                "final_epoch": int(trainer.current_epoch),
            }

            transformer_summary = {}
            if "transformer" in model_name:
                transformer_summary = {
                    "d_model": model_cfg.get("d_model", None),
                    "nhead": model_cfg.get("nhead", None),
                    "num_layers": model_cfg.get("num_layers", None),
                    "dim_feedforward": model_cfg.get("dim_feedforward", None),
                    "dropout": model_cfg.get("dropout", None),
                    "regression_pooling": model_cfg.get("regression_pooling", None),
                    "regressor_hidden_dim": model_cfg.get("regressor_hidden_dim", None),
                    "shared_top_head": model_cfg.get("shared_top_head", None),
                    "use_type_embedding": model_cfg.get("use_type_embedding", None),
                }

            summary = {
                **common_summary,
                **transformer_summary,
            }

            summary_path = log_dir / "metrics_summary.json"
            summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True))
            logger.info("Saved run metrics summary to %s", summary_path)

            tuning_summary = {
                **summary,
                **self._callback_metrics_summary(trainer),
            }
            tuning_summary["best_val_loss"] = self.best_val_loss
            tuning_summary["best_val_rmse"] = self.best_val_rmse
            tuning_summary_path = log_dir / "tuning_metrics.json"
            tuning_summary_path.write_text(json.dumps(tuning_summary, indent=2, sort_keys=True))
            logger.info("Saved tuning metrics summary to %s", tuning_summary_path)
        except Exception:
            logger.exception("Failed to save metrics summary; training itself completed.")


def _compile_model_if_requested(model, cfg):
    if not bool(cfg.train.get("compile", False)):
        return model

    if not hasattr(model, "model"):
        logger.warning("train.compile=true but model has no 'model' attribute; leaving %s uncompiled.", type(model).__name__)
        return model

    torch.set_float32_matmul_precision("high")
    try:
        model.model = torch.compile(model.model)
        logger.info("Compiled model.model with torch.compile.")
    except Exception:
        logger.exception("torch.compile failed for model.model; continuing without compile.")
    return model


def _trainer_kwargs(cfg, fallback_accelerator):
    trainer_cfg = cfg.get("trainer", None)
    if trainer_cfg is None:
        kwargs = {
            "accelerator": fallback_accelerator,
            "devices": "auto",
        }
    else:
        kwargs = {
            "accelerator": trainer_cfg.get("accelerator", fallback_accelerator),
            "devices": trainer_cfg.get("devices", "auto"),
            "precision": trainer_cfg.get("precision", "32-true"),
            "log_every_n_steps": trainer_cfg.get("log_every_n_steps", 50),
            "enable_progress_bar": trainer_cfg.get("enable_progress_bar", True),
        }
        check_val_every_n_epoch = trainer_cfg.get("check_val_every_n_epoch", None)
        if check_val_every_n_epoch is not None:
            kwargs["check_val_every_n_epoch"] = int(check_val_every_n_epoch)
        passthrough_keys = {
            "limit_train_batches": None,
            "limit_val_batches": None,
            "num_sanity_val_steps": int,
            "accumulate_grad_batches": int,
            "deterministic": bool,
            "benchmark": bool,
        }
        for key, caster in passthrough_keys.items():
            value = trainer_cfg.get(key, None)
            if value is None:
                continue
            kwargs[key] = caster(value) if caster is not None else value

    train_cfg = cfg.get("train", {})
    gradient_clip_val = None
    if trainer_cfg is not None:
        gradient_clip_val = trainer_cfg.get("gradient_clip_val", train_cfg.get("gradient_clip", None))
    else:
        gradient_clip_val = train_cfg.get("gradient_clip", None)
    if gradient_clip_val is not None and float(gradient_clip_val) > 0:
        kwargs["gradient_clip_val"] = float(gradient_clip_val)
        kwargs["gradient_clip_algorithm"] = str(
            trainer_cfg.get("gradient_clip_algorithm", "norm") if trainer_cfg is not None else "norm"
        )

    return kwargs


def train(datamodule, model_class, cfg: DictConfig) -> None:
    set_seed(cfg.general.seed)
    device = set_execution_device(cfg.general.device)

    monitor_metric = str(cfg.train.get("monitor_metric", "val_loss"))
    monitor_mode = str(cfg.train.get("monitor_mode", "min"))
    checkpoint_callback = ModelCheckpoint(
        monitor=monitor_metric,
        mode=monitor_mode,
        save_top_k=1,
        save_last=False,
        verbose=True,
        filename="{epoch:03d}-{" + monitor_metric + ":.6f}",
        auto_insert_metric_name=False,
    )
    early_stopping_patience = int(cfg.train.get("early_stopping_patience", cfg.train.get("lr_patience", 30)))
    logger.info("Early stopping patience: %d epochs monitored on %s.", early_stopping_patience, monitor_metric)

    callbacks = [
        checkpoint_callback,
        BestCheckpointLogger(),
        MetricsSummaryWriter(cfg),
        LearningRateMonitor(logging_interval="epoch"),
        EarlyStopping(
            monitor=monitor_metric,
            patience=early_stopping_patience,
            mode=monitor_mode,
            verbose=True,
        ),
    ]

    model_class = _compile_model_if_requested(model_class, cfg)

    train_logger = TensorBoardLogger(
        save_dir=cfg.logging.train.output_dir,
        name=cfg.logging.train.experiment_name,
    )

    trainer_kwargs = _trainer_kwargs(cfg, device)
    trainer = L.Trainer(
        max_epochs=cfg.train.n_epochs,
        callbacks=callbacks,
        logger=train_logger,
        **trainer_kwargs,
    )

    torch.set_float32_matmul_precision("high")
    trainer.fit(model=model_class, datamodule=datamodule)
