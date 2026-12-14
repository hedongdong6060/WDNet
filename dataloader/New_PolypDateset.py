from pathlib import Path
import numpy as np
from torch.utils.data import Dataset

from .paired import sample


class New_PolypDateset(Dataset):
    CLASSES = ["background", "Polyp", "instrument"]

    def __init__(self, cfg, root, split):
        from pycocotools.coco import COCO

        self.cfg = cfg
        self.folder = Path(root) / (cfg["DATASET"].get("image_dir") or split)
        self.coco = COCO(str(Path(root) / f"{split}.json"))
        # getImgIds(catIds=...) would exclude frames missing either foreground class.
        self.ids = sorted(self.coco.getImgIds())
        if not self.ids:
            raise ValueError(f"Empty EPID split: {split}")
        self.keys = {self.coco.imgs[i]["file_name"] for i in self.ids}
        if len(self.keys) != len(self.ids):
            raise ValueError(f"Duplicate EPID filenames in {split}")
        self.cases = {
            str(self.coco.imgs[i]["case_id"])
            for i in self.ids
            if self.coco.imgs[i].get("case_id") is not None
        }
        names = cfg["DATASET"]["category_names"]
        self.mapping = {}
        for cat in self.coco.cats.values():
            name = cat["name"].strip().casefold()
            if name not in names or names[name] not in (1, 2):
                raise ValueError(f"Check DATASET.category_names for {name!r}")
            self.mapping[cat["id"]] = names[name]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        idx = self.ids[index]
        info = self.coco.imgs[idx]
        mask = np.zeros((info["height"], info["width"]), np.uint8)
        anns = self.coco.loadAnns(self.coco.getAnnIds(imgIds=[idx]))
        for ann in anns:
            region = self.coco.annToMask(ann).astype(bool)
            # Instruments are in front of tissue. Order of annotations is irrelevant.
            value = self.mapping[ann["category_id"]]
            mask[region] = np.maximum(mask[region], value)
        return sample(self.cfg, self.folder / info["file_name"], mask, "EPID")
