from pathlib import Path
import yaml
import pytorch_lightning as pl
from torch.utils.data import DataLoader
from torch.nn import functional as F
from torch.utils.data import default_collate

from dataloader.New_PolypDateset import New_PolypDateset
from dataloader.Polyp_Benchmark import Polyp_Benchmark_Dataset
from dataloader.kvasir_instrument import kvasir_instrument_Dataset

DEFAULT_CFG = "config/Polyp_Benchmark.yaml"
DATASETS = {
    "New_PolypDateset": New_PolypDateset,
    "Polyp_Benchmark": Polyp_Benchmark_Dataset,
    "kvasir-instrument": kvasir_instrument_Dataset,
}


def load_config(path):
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf8"))
    data = cfg["DATASET"]
    if len(DATASETS[data["dataset"]].CLASSES) != data["num_labels"]:
        raise ValueError("num_labels does not match the selected dataset")
    pl.seed_everything(cfg["TRAIN"]["seed"], workers=True)
    return cfg


def dataset(cfg, split):
    data = cfg["DATASET"]
    return DATASETS[data["dataset"]](cfg, data["dataroot"], split)


def check_disjoint(first, second):
    for field in ("keys", "cases"):
        overlap = getattr(first, field, set()) & getattr(second, field, set())
        if overlap:
            raise ValueError(f"Overlapping split {field}: {len(overlap)}")


def build_data(cfg):
    train, val = dataset(cfg, "train"), dataset(cfg, "val")
    check_disjoint(train, val)
    return train, val


def resize_labels(samples, size):
    for item in samples:
        item["label"] = F.interpolate(
            item["label"][None, None].float(), size=size, mode="nearest"
        )[0, 0].long()
    return default_collate(samples)


def loader(cfg, data, training=False):
    from functools import partial

    options = cfg["TRAIN"]
    return DataLoader(
        data,
        batch_size=options["batch_size"] if training else 1,
        num_workers=options["num_workers"],
        shuffle=training,
        collate_fn=partial(resize_labels, size=options["size"]) if training else None,
    )
