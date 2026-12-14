import json
from pathlib import Path
from unittest.mock import patch

import cv2
import torch
import numpy as np
import pytest

from dataloader.custom_transforms import wavelet_input
from models.Wavelet import DiffusionBlock, WaveletNet, WaveletFusion
from util.metrics import confusion, scores
from util.util import build_data, dataset, load_config
from test import evaluate
from train import train
from pred import predict, save_png


torch.set_num_threads(2)


def config(name, root):
    cfg = load_config(f"config/{name}.yaml")
    assert cfg["OPTIMIZER"] == dict(lr=6e-5, weight_decay=1e-4)
    assert cfg["TRAIN"]["batch_size"] == 8
    cfg["MODEL"].update(input_size=[32, 32], base_channels=2)
    cfg["TRAIN"].update(
        nepoch=1, batch_size=2, size=[24, 36], checkpoints_dir=str(root / "outputs")
    )
    cfg["DATASET"]["dataroot"] = str(root)
    return cfg


def test_soft_threshold():
    fusion = WaveletFusion(0.1)
    details = torch.tensor([0.4, -0.3, 0.05]).view(1, 3, 1, 1)
    torch.testing.assert_close(fusion(details), torch.tensor([[[[0.1]]]]))
    image = np.zeros((27, 37, 3), dtype=np.uint8)
    inputs = wavelet_input(image, (33, 42))
    assert inputs["high_freq"].shape == (3, 33, 42)
    assert all(t.isfinite().all() for t in inputs.values())


def test_discrete_equation():
    block = DiffusionBlock(2, 2, num_diffusion_steps=1, eval_noise=True).eval()
    x = torch.randn(1, 2, 9, 7)
    expected = block.noise_layers[0](x) + 0.1 * x.sigmoid()
    context = block.global_projection(expected)
    assert context.shape == (1, 2, 1, 1)
    with patch("torch.randn_like", torch.ones_like):
        torch.testing.assert_close(block(x), block.channel_project(expected) + context)


@pytest.mark.parametrize("steps,high", [(2, False), (4, True), (6, True)])
def test_network(steps, high):
    torch.manual_seed(45)
    model = WaveletNet(1, 3, steps, base_channels=2, high_branch=high)
    low = torch.rand(2, 1, 33, 41)
    high_inputs = torch.randn(2, 3, 33, 41)
    output = model(low, high_inputs)
    assert output.shape == (2, 3, 33, 41)
    output.square().mean().backward()
    assert all(
        p.grad is not None and p.grad.isfinite().all() for p in model.parameters()
    )
    if high:
        assert (model.fusion.raw_threshold.grad.abs() > 0).all()
    model.eval()
    torch.testing.assert_close(
        model(low, high_inputs), model(low, high_inputs), rtol=0, atol=0
    )


def test_metrics():
    hist = confusion(torch.tensor([0, 1, 1, 0]), torch.tensor([0, 0, 1, 255]), 2, 255)
    result = scores(hist)
    assert result["foreground_iou"].item() == 0.5
    assert result["foreground_f1"].item() == pytest.approx(2 / 3)
    assert result["accuracy"].item() == pytest.approx(2 / 3)


def make_split(root, name, split):
    rng = np.random.default_rng(24)
    mask = np.zeros((30, 40), dtype=np.uint8)
    mask[5:18, 4:19] = 255
    images = []
    for i in range(2):
        image = rng.integers(0, 256, size=(30, 40, 3), dtype=np.uint8)
        stem = f"{split}_{i}"
        if name == "New_PolypDateset":
            path = root / split / (stem + ".png")
            images.append(
                dict(id=i + 1, file_name=path.name, width=40, height=30, case_id=split)
            )
        else:
            if name == "Polyp_Benchmark":
                if split == "test":
                    folder = root / "TestDataset" / ("Kvasir" if i else "CVC-300")
                    inputs, labels = folder / "images", folder / "masks"
                else:
                    folder = root / (
                        "TrainDataset" if split == "train" else "ValDataset"
                    )
                    inputs, labels = folder / "image", folder / "mask"
            else:
                inputs, labels = root / "images" / split, root / "masks" / split
            path = inputs / (stem + ".png")
            save_png(labels / (stem + ".png"), mask)
        save_png(path, image)
    if images:
        categories = [dict(id=8, name="Polyp"), dict(id=15, name="instrument")]
        anns = [
            dict(
                id=i + 1,
                image_id=1,
                category_id=cat["id"],
                segmentation=[[4 + i, 5, 19, 5, 19, 18, 4 + i, 18]],
            )
            for i, cat in enumerate(categories)
        ]
        (root / f"{split}.json").write_text(
            json.dumps(dict(images=images, categories=categories, annotations=anns))
        )
    return path


@pytest.mark.parametrize(
    "name", ["New_PolypDateset", "kvasir-instrument", "Polyp_Benchmark"]
)
def test_pipeline(name, tmp_path):
    cfg = config(name, tmp_path)
    make_split(tmp_path, name, "train")
    with pytest.raises(FileNotFoundError):
        build_data(cfg)
    make_split(tmp_path, name, "val")
    if name == "New_PolypDateset":
        sample = dataset(cfg, "val")
        assert len(sample) == 2
        assert sample[0]["label"][10, 10] == 2
        assert sample[1]["label"].max() == 0
    # No test files exist while selecting a checkpoint.
    checkpoint = train(cfg, accelerator="cpu")
    assert Path(checkpoint).exists()
    source = make_split(tmp_path, name, "test")
    results = evaluate(cfg, checkpoint, accelerator="cpu")[0]
    assert any(k.endswith("foreground_iou") for k in results)
    if name == "Polyp_Benchmark":
        assert {"CVC-300/model_fps", "Kvasir/model_fps"} <= set(results)
    destination = tmp_path / "pred"
    predict(cfg, checkpoint, source, destination, device="cpu")
    for folder in ("masks", "overlay"):
        file = destination / folder / (source.name + ".png")
        assert cv2.imdecode(np.fromfile(file, dtype=np.uint8), -1).shape[:2] == (30, 40)


def test_leakage(tmp_path):
    cfg = config("New_PolypDateset", tmp_path)
    for split in ("train", "val"):
        make_split(tmp_path, "New_PolypDateset", split)
    path = tmp_path / "val.json"
    obj = json.loads(path.read_text())
    obj["images"][0]["case_id"] = "train"
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="Overlapping"):
        build_data(cfg)


def test_group_split(tmp_path):
    from split_epid import write_splits, partition

    images = [dict(id=i, case_id=i // 2, file_name=f"{i}.jpg") for i in range(200)]
    data = dict(images=images, annotations=[dict(id=i, image_id=i) for i in range(200)])
    splits = partition(data, 42)
    assert splits == partition(data, 42)
    assert [len(v["images"]) for v in splits.values()] == [140, 40, 20]
    groups = [{im["case_id"] for im in v["images"]} for v in splits.values()]
    assert sum(map(len, groups)) == len(set.union(*groups)) == 100
    for part in splits.values():
        assert {a["image_id"] for a in part["annotations"]} == {
            im["id"] for im in part["images"]
        }
    source = tmp_path / "all.json"
    source.write_text(json.dumps(data))
    write_splits(source, tmp_path, 42)
    with pytest.raises(FileExistsError):
        write_splits(source, tmp_path, 42)


def test_no_diffusion():
    model = WaveletNet(1, 2, base_channels=2, use_diffusion=False)
    assert not any(isinstance(layer, DiffusionBlock) for layer in model.modules())
    assert model(torch.rand(2, 1, 32, 32), torch.rand(2, 3, 32, 32)).shape == (
        2,
        2,
        32,
        32,
    )
