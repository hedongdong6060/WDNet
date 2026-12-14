from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .custom_transforms import wavelet_input


def read_image(path, flag=cv2.IMREAD_COLOR):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), flag)
    if image is None:
        raise ValueError(f"Unreadable image: {path}")
    return image


def sample(cfg, path, mask, group):
    image = read_image(path)
    if image.shape[:2] != mask.shape:
        raise ValueError(f"Mask size mismatch: {path}")
    result = wavelet_input(image, cfg["MODEL"]["input_size"])
    result.update(label=torch.from_numpy(mask).long(), img_path=str(path), group=group)
    return result


def index_files(directory):
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing split directory: {directory}")
    files = {}
    for path in sorted(directory.rglob("*")):
        if path.suffix.lower() in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"):
            key = path.relative_to(directory).with_suffix("").as_posix()
            if key in files:
                raise ValueError(f"Ambiguous image stem: {key}")
            files[key] = path
    return files


class PairedDataset(Dataset):
    def __init__(self, cfg):
        self.cfg = cfg
        self.items = []
        self.keys = set()

    def add(self, images, masks, group):
        inputs, labels = index_files(images), index_files(masks)
        if not inputs or inputs.keys() != labels.keys():
            raise ValueError(
                f"Empty or unpaired masks under {images}: {sorted(inputs.keys() ^ labels.keys())[:3]}"
            )
        self.items.extend((inputs[key], labels[key], group) for key in inputs)
        self.keys.update(inputs)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, label, group = self.items[index]
        mask = read_image(label, cv2.IMREAD_GRAYSCALE)
        if mask.max() > 1:
            mask = (mask >= 128).astype(np.uint8)
        return sample(self.cfg, path, mask, group)
