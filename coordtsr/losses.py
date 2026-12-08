"""Segmentation loss used for main and auxiliary predictions."""
from torch.nn import functional as F


def loss_function(logits, target):
    probability, truth = logits.sigmoid().flatten(1), target.flatten(1)
    dice = (2*(probability*truth).sum(1)+1e-5)/(probability.sum(1)+truth.sum(1)+1e-5)
    return .5*F.binary_cross_entropy_with_logits(logits, target)+(1-dice).mean()
