from argparse import ArgumentParser
from pathlib import Path

import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger

from models.build import Segmentation
from util.util import DEFAULT_CFG, build_data, loader, load_config


def train(cfg, resume=None, accelerator="auto"):
    train_set, val_set = build_data(cfg)
    settings = cfg["TRAIN"]
    root = Path(settings["checkpoints_dir"]) / cfg["DATASET"]["dataset"]
    logger = CSVLogger(str(root), name="runs")
    checkpoint = ModelCheckpoint(
        dirpath=str(Path(logger.log_dir) / "weights"),
        filename="best",
        monitor="val_foreground_iou",
        mode="max",
        save_last=True,
    )
    trainer = pl.Trainer(
        accelerator=accelerator,
        devices=1,
        max_epochs=settings["nepoch"],
        callbacks=[checkpoint],
        logger=logger,
        check_val_every_n_epoch=settings["eval_interval"],
        enable_model_summary=False,
    )
    trainer.fit(
        Segmentation(cfg, train_set.CLASSES),
        loader(cfg, train_set, True),
        loader(cfg, val_set),
        ckpt_path=resume,
    )
    print("Best validation checkpoint", checkpoint.best_model_path)
    return checkpoint.best_model_path


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--cfg", default=DEFAULT_CFG)
    parser.add_argument("--resume", help="Lightning checkpoint for resuming training")
    parser.add_argument("--accelerator", default="auto", choices=["auto", "gpu", "cpu"])
    args = parser.parse_args()
    train(load_config(args.cfg), args.resume, args.accelerator)
