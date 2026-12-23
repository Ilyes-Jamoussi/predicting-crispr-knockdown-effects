"""Training objective shared by the networks: the evaluation metric itself."""
import torch


def pearson_loss(pred, target, valid):
    """1 - Pearson correlation of each row over its valid columns."""
    n = valid.sum(1, keepdim=True).clamp(min=2)
    p = (pred - (pred * valid).sum(1, keepdim=True) / n) * valid
    t = (target - (target * valid).sum(1, keepdim=True) / n) * valid
    return 1 - (p * t).sum(1) / torch.sqrt((p ** 2).sum(1) * (t ** 2).sum(1) + 1e-12)
