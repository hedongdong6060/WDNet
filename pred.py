from argparse import ArgumentParser, BooleanOptionalAction
from pathlib import Path

import cv2
import numpy as np
import torch
from dataloader.custom_transforms import wavelet_input
from dataloader.paired import read_image
from models.build import load_checkpoint
from util.util import DEFAULT_CFG, DATASETS, load_config


def save_png(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    success, buffer = cv2.imencode(".png", image)
    if not success:
        raise OSError(f"Cannot encode {path}")
    buffer.tofile(path)


@torch.inference_mode()
def predict(cfg, checkpoint, source, destination, overlay=True, device=None):
    source = Path(source)
    destination = Path(destination)
    name = cfg["DATASET"]["dataset"]
    classes = DATASETS[name].CLASSES
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = load_checkpoint(cfg, checkpoint, classes).to(device).eval()
    paths = (
        [source]
        if source.is_file()
        else sorted(
            p
            for p in source.rglob("*")
            if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")
            and destination.resolve() not in p.resolve().parents
        )
    )
    if not paths:
        raise ValueError(f"No input images at {source}")
    colors = np.array([[0, 0, 0], [0, 255, 0], [0, 0, 255]], dtype=np.uint8)
    for path in paths:
        image = read_image(path)
        x = wavelet_input(image, cfg["MODEL"]["input_size"])
        logits = model(
            x["low_freq"][None].to(device),
            x["high_freq"][None].to(device),
            image.shape[:2],
        )
        mask = logits.argmax(1)[0].cpu().numpy().astype(np.uint8)
        relative = path.relative_to(source if source.is_dir() else source.parent)
        out = relative.with_name(relative.name + ".png")
        save_png(destination / "masks" / out, mask if len(classes) > 2 else mask * 255)
        if overlay:
            blended = cv2.addWeighted(image, 0.6, colors[mask], 0.4, 0)
            blended[mask == 0] = image[mask == 0]
            save_png(destination / "overlay" / out, blended)
    return len(paths)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--cfg", default=DEFAULT_CFG)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output_pred", default="predictions")
    parser.add_argument("--overlay", action=BooleanOptionalAction, default=True)
    args = parser.parse_args()
    print(
        "Images processed",
        predict(
            load_config(args.cfg),
            args.checkpoint,
            args.input,
            args.output_pred,
            args.overlay,
        ),
    )
