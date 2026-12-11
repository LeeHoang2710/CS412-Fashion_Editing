import torch
import torch.nn as nn


class DiceLoss(nn.Module):
    """Soft Dice loss on the foreground class, averaged over samples.

    Each sample counts equally whatever its mask size, so a thin belt weighs
    as much as a dress. Pixel-wise cross-entropy, by contrast, is dominated by
    large garments and background.

    Args:
        smooth (float): Added to numerator and denominator; keeps the loss
            defined for empty masks.
        ignore_index (int): Label value excluded from the loss.
    """

    def __init__(self, smooth=1.0, ignore_index=255):
        super().__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, logits, target):
        # logits: (B, 2, H, W); target: (B, H, W) with labels 0 / 1.
        prob = logits.float().softmax(dim=1)[:, 1]
        valid = (target != self.ignore_index).float()
        gt = (target == 1).float() * valid
        prob = prob * valid
        dims = (1, 2)
        inter = (prob * gt).sum(dims)
        denom = prob.sum(dims) + gt.sum(dims)
        dice = (2 * inter + self.smooth) / (denom + self.smooth)
        return (1 - dice).mean()
