# Fine-tuning ChemGLaM
import argparse
import json
import torch
import lightning as L
import pandas as pd
from torch.nn import functional as F
from torch.utils.data import DataLoader
from datetime import timedelta
from lightning.pytorch.strategies import DDPStrategy
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning import seed_everything

from chemglam.model.chemglam import ChemGLaM
from chemglam.data.datamodule import DTIDataModule
from chemglam.utils.config import Config

import torch
torch.set_float32_matmul_precision('medium')


def main():
    args = argparse.ArgumentParser()
    args.add_argument("-c", "--config", type=str, default="./config/config_demo.json")
    args = args.parse_args()

    # json_fileからconfigを読み込む
    config = Config(args.config)
    seed_everything(config.seed, workers=True)

    model = ChemGLaM(config)
    datamodule = DTIDataModule(config)

    # Save all checkpoints with epoch number
    # checkpoint_callback = ModelCheckpoint(
    #     dirpath=f"./logs/{config.experiment_name}/checkpoints",
    #     filename="epoch_{epoch:02d}",
    #     save_top_k=-1,  # -1 = save all epochs
    #     every_n_epochs=1,  # save every epoch
    #     enable_version_counter=False,
    # )

    # Also save the best model separately
    best_checkpoint_callback = ModelCheckpoint(
        monitor="avg_val_loss",
        mode="min",
        save_top_k=1,
        dirpath=f"./logs/{config.experiment_name}",
        filename="best_checkpoint",
        enable_version_counter=False,
    )

    wandb_logger = WandbLogger(project="ChemGLaM", name=config.experiment_name)

    # Use validation metrics for model selection
    # For final test evaluation, run predict.py after training
    # callbacks = [checkpoint_callback, best_checkpoint_callback]
    callbacks = [best_checkpoint_callback]

    trainer = L.Trainer(
        max_epochs=config.num_epochs,
        enable_progress_bar=True,
        accelerator="gpu",
        gradient_clip_val=None,
        default_root_dir=f"./logs/{config.experiment_name}",
        devices=config.num_gpus,
        callbacks=callbacks,
        logger=wandb_logger,
        num_sanity_val_steps=0,
    )

    trainer.fit(model, datamodule, ckpt_path=config.checkpoint_path,)

if __name__ == "__main__":
    main()
