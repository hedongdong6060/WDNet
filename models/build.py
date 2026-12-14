from time import perf_counter
import torch
import torch.nn.functional as F
import pytorch_lightning as pl
from models.Wavelet import WaveletNet
from util.metrics import confusion, scores
from util.scheduler import warmup_cosine


class Segmentation(pl.LightningModule):
    def __init__(self, cfg, classes):
        super().__init__()
        self.save_hyperparameters()
        self.cfg = cfg
        self.classes = classes
        options = cfg["MODEL"].copy()
        options.pop("input_size")
        self.model = WaveletNet(1, len(classes), **options)
        self.ignore = cfg["DATASET"]["ignore_index"]

    def forward(self, low, details, size):
        logits = self.model(low, details)
        return F.interpolate(logits, size=size, mode="bilinear", align_corners=False)

    def logits(self, batch):
        return self(batch["low_freq"], batch["high_freq"], batch["label"].shape[-2:])

    def training_step(self, batch, batch_idx):
        loss = F.cross_entropy(
            self.logits(batch), batch["label"], ignore_index=self.ignore
        )
        self.log("train_loss", loss, on_epoch=True, batch_size=len(batch["label"]))
        return loss

    def histogram(self, logits, batch):
        return confusion(
            logits.argmax(1), batch["label"], len(self.classes), self.ignore
        )

    def on_validation_epoch_start(self):
        self.val_hist = torch.zeros(
            (len(self.classes),) * 2, device=self.device, dtype=torch.long
        )

    def validation_step(self, batch, batch_idx):
        self.val_hist += self.histogram(self.logits(batch), batch)

    def on_validation_epoch_end(self):
        metric = scores(self.val_hist)["foreground_iou"]
        if not self.trainer.sanity_checking and not torch.isfinite(metric):
            raise ValueError("No foreground IoU available for checkpoint selection")
        self.log("val_foreground_iou", metric, prog_bar=True)

    def on_test_epoch_start(self):
        self.histograms = {}
        self.timing = {}

    def sync_device(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def test_step(self, batch, batch_idx):
        group = batch["group"][0]
        if group not in self.histograms:
            self.logits(batch)  # Warm up once per dataset, outside the timer.
            self.timing[group] = [0, 0.0]
        self.sync_device()
        start = perf_counter()
        logits = self.logits(batch)
        self.sync_device()
        self.timing[group][0] += len(logits)
        self.timing[group][1] += perf_counter() - start
        hist = self.histogram(logits, batch)
        self.histograms[group] = self.histograms.get(group, 0) + hist

    def on_test_epoch_end(self):
        for group, hist in self.histograms.items():
            stats = scores(hist)
            count, seconds = self.timing[group]
            result = {f"{group}/model_fps": count / seconds}
            for key, value in stats.items():
                if value.ndim == 0:
                    result[f"{group}/{key}"] = value
                else:
                    for name, score in zip(self.classes, value):
                        result[f"{group}/{name}/{key}"] = score
            self.log_dict(result)

    def configure_optimizers(self):
        opt = torch.optim.AdamW(
            self.parameters(), **self.cfg["OPTIMIZER"], foreach=False
        )
        steps = self.trainer.estimated_stepping_batches // self.trainer.max_epochs
        scheduler = warmup_cosine(
            opt, steps, self.trainer.max_epochs, self.cfg["SCHEDULER"]
        )
        return {
            "optimizer": opt,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }


def load_checkpoint(cfg, path, classes):
    # Only load checkpoints created by this code or another trusted source.
    model = Segmentation.load_from_checkpoint(path, map_location="cpu", strict=True)
    if (
        model.classes != classes
        or model.cfg["DATASET"]["dataset"] != cfg["DATASET"]["dataset"]
    ):
        raise ValueError("Checkpoint and dataset classes do not match")
    if model.cfg["DATASET"].get("category_names") != cfg["DATASET"].get(
        "category_names"
    ):
        raise ValueError("Category mapping differs from the training checkpoint")
    if model.cfg["MODEL"] != cfg["MODEL"]:
        raise ValueError("MODEL settings differ from the training checkpoint")
    return model
