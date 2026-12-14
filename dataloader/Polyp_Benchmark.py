from pathlib import Path
from .paired import PairedDataset


class Polyp_Benchmark_Dataset(PairedDataset):
    CLASSES = ["background", "Polyp"]

    def __init__(self, cfg, root, split):
        super().__init__(cfg)
        folder = (
            Path(root)
            / {"train": "TrainDataset", "val": "ValDataset", "test": "TestDataset"}[
                split
            ]
        )
        if split == "test":
            for group in sorted(folder.glob("*/images")):
                self.add(group, group.parent / "masks", group.parent.name)
            if not self.items:
                raise FileNotFoundError(f"Expected {folder}/*/images")
        else:
            self.add(folder / "image", folder / "mask", "Polyp_Benchmark")
