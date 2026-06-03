import os
import random
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
from dotmap import DotMap

from mbrl.experiments import MBRL
from utils import logger as logger_module
from utils import parse_cfg


CONFIG_DIR = "cfg"
LOG_DIR = "logs"


def seed_everything(seed):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main(config):
    config = DotMap(config)
    seed_everything(config.seed)

    if not torch.cuda.is_available():
        raise RuntimeError("CRIF requires a CUDA-capable GPU.")

    log_dir = Path.cwd() / LOG_DIR / config.env
    logger = logger_module.Logger(log_dir, config)
    executor = MBRL(config, logger)

    executor.train_offline_dynamics_model()
    if config.experiment.offline_train:
        executor.train_offline_policy()
    return executor.train_online_policy()


if __name__ == "__main__":
    main(parse_cfg.parse_cfg(Path.cwd() / CONFIG_DIR))
