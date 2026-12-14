import torch


def confusion(pred, target, classes, ignore_index):
    valid = target != ignore_index
    labels = target[valid]
    return torch.bincount(
        labels * classes + pred[valid], minlength=classes**2
    ).reshape(classes, classes)


def scores(hist):
    """Aggregate counts before computing ratios. Absent classes are undefined."""
    hist = hist.double()
    tp = hist.diag()
    total = hist.sum(0) + hist.sum(1)
    iou = tp / (total - tp)
    f1 = 2 * tp / total
    return dict(
        iou=iou,
        f1=f1,
        recall=tp / hist.sum(1),
        accuracy=tp.sum() / hist.sum(),
        foreground_iou=iou[1:].nanmean(),
        foreground_f1=f1[1:].nanmean(),
    )
