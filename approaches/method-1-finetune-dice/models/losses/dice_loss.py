import torch.nn as nn


def dice_loss(seg_logits, target, smooth=1.0):
    """Soft Dice loss on the foreground (edit-region) class.

    Computed per sample and then averaged, so a small region such as a belt
    counts as much as a large one such as a dress.

    Args:
        seg_logits (Tensor): Logits of shape (N, 2, H, W).
        target (Tensor): Labels of shape (N, H, W), 1 for the edit region.
        smooth (float): Keeps the loss defined when both masks are empty.
    """
    fg_prob = seg_logits.softmax(dim=1)[:, 1]
    target = target.float()
    intersection = (fg_prob * target).sum(dim=(1, 2))
    total = fg_prob.sum(dim=(1, 2)) + target.sum(dim=(1, 2))
    dice = (2 * intersection + smooth) / (total + smooth)
    return (1 - dice).mean()


class DiceLoss(nn.Module):

    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, seg_logits, target):
        return dice_loss(seg_logits, target, self.smooth)
