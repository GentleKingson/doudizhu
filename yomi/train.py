from __future__ import annotations

import torch
import tyro

from marvel.device import import_tpu_if_available
from marvel.utils import configure_torch

from yomi.config import TrainConfig
from yomi.training.trainer import BeliefTrainer

import_tpu_if_available()
torch.set_float32_matmul_precision("high")


def main() -> None:
    cfg = tyro.cli(TrainConfig)
    configure_torch(cfg)
    BeliefTrainer(cfg).run()


if __name__ == "__main__":
    main()
