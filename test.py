from argparse import ArgumentParser
import pytorch_lightning as pl
from util.util import DEFAULT_CFG, dataset, loader, load_config
from models.build import load_checkpoint


def evaluate(cfg, checkpoint, accelerator="auto"):
    data = dataset(cfg, "test")
    model = load_checkpoint(cfg, checkpoint, data.CLASSES)
    trainer = pl.Trainer(
        devices=1,
        accelerator=accelerator,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
    )
    return trainer.test(model, dataloaders=loader(cfg, data))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--cfg", default=DEFAULT_CFG)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--accelerator", default="auto", choices=["auto", "gpu", "cpu"])
    args = parser.parse_args()
    evaluate(load_config(args.cfg), args.checkpoint, args.accelerator)
