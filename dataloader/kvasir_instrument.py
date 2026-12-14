from pathlib import Path
from .paired import PairedDataset


class kvasir_instrument_Dataset(PairedDataset):
    CLASSES = ["background", "instrument"]

    def __init__(self, cfg, root, split):
        super().__init__(cfg)
        self.add(
            Path(root) / "images" / split,
            Path(root) / "masks" / split,
            "kvasir-instrument",
        )
