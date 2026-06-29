import hydra
import logging
import time
from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import ConfigAttributeError
from rich import print
from rich.syntax import Syntax

from src.utils.Train import train
from src.utils.Predict import predict
from src.utils.PlotRegression import plot_regression_predictions
from src.utils.utils import log_memory, setup_logging, model_factory, dataset_factory


@hydra.main(version_base=None, config_path="configs", config_name="topreg_flow_mmd")
def main(cfg: DictConfig) -> None:
    start_time = time.time()
    logger = setup_logging(cfg)
    log_memory("process start", logger)

    try:
        syntax = Syntax(OmegaConf.to_yaml(cfg), "yaml", theme="monokai", line_numbers=False)
        logger.info("Configuration:")
        print(syntax)
        log_memory("config load", logger)

        if cfg.general.mode == "train":
            logger.info("Selecting data module and model according to config.")
            datamodule = dataset_factory(cfg)
            model = model_factory(cfg, datamodule=datamodule)
            logger.info("Starting training...")
            train(datamodule, model, cfg)
        elif cfg.general.mode == "predict":
            logger.info("Selecting data module and model according to config.")
            datamodule = dataset_factory(cfg)
            model = model_factory(cfg, datamodule=datamodule)
            logger.info("Starting prediction...")
            predict(datamodule, model, cfg)
        elif cfg.general.mode == "cache":
            logger.info("Selecting data module for cache-only setup.")
            datamodule = dataset_factory(cfg)
            logger.info("Starting cache-only setup...")
            datamodule.setup(stage="cache")
            logger.info("Cache-only setup completed.")
        elif cfg.general.mode == "plot":
            logger.info("Starting top-regression plotting...")
            plot_regression_predictions(cfg)
        else:
            raise ValueError(f"Unsupported mode: {cfg.general.mode}. Supported modes are train, cache, predict, and plot.")
    except ConfigAttributeError:
        logger.exception("Configuration error: please check required keys in config.")
        raise

    end_time = time.time()
    elapsed_time = end_time - start_time
    logger.info(f"Execution completed in {elapsed_time:.2f} seconds.")


if __name__ == "__main__":
    main()
