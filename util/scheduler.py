import math
from torch.optim.lr_scheduler import LambdaLR


def warmup_cosine(optimizer, steps, epochs, cfg):
    warmup = min(cfg["warmup_epoch"], max(epochs - 1, 0)) * steps
    total = epochs * steps
    if cfg["lr_warmup"] != "linear":
        raise ValueError("Expected linear warmup")

    def ratio(step):
        if step < warmup:
            start = cfg["warmup_ratio"]
            return start + (1 - start) * step / warmup
        progress = min(1, (step - warmup) / max(total - warmup, 1))
        return 0.5 * (1 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, ratio)
