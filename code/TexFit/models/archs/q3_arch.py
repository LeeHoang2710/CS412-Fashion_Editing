"""Full Q3 ERLM head: multi-scale supervision, contours, and PointRend."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def sample_points(feature, coordinates, mode='bilinear'):
    """Sample B x C x H x W at B x N x 2 normalized grid coordinates."""
    grid = coordinates.unsqueeze(2)
    return F.grid_sample(feature, grid, mode=mode, align_corners=False).squeeze(3)


def lovasz_hinge(logits, labels):
    """Binary Lovasz hinge, averaged over images, for IoU supervision."""
    losses = []
    for margin, target in zip(logits.float(), labels.float()):
        target = target.reshape(-1)
        signs = 2 * target - 1
        errors = (1 - margin.reshape(-1) * signs)
        errors_sorted, order = torch.sort(errors, descending=True)
        target_sorted = target[order]
        intersection = target_sorted.sum() - target_sorted.cumsum(0)
        union = target_sorted.sum() + (1 - target_sorted).cumsum(0)
        jaccard = 1 - intersection / union.clamp_min(1)
        gradient = torch.cat((jaccard[:1], jaccard[1:] - jaccard[:-1]))
        losses.append(torch.dot(F.relu(errors_sorted), gradient))
    return torch.stack(losses).mean()


class Q3FullHead(nn.Module):
    """Implements C1, C2, and C3 from the ERLM improvement proposal.

    AttrUNet features are [bottleneck, dec4, dec3, dec2, dec1]. The released
    FCN head remains as a checkpoint-compatible base. The new mask correction
    and PointRend correction start at zero, preserving its initial prediction.
    """

    def __init__(self, text_dim=512, point_count=2048):
        super().__init__()
        self.point_count = point_count
        self.projections = nn.ModuleList([
            nn.Conv2d(channels, 64, kernel_size=1)
            for channels in (512, 256, 128, 64)
        ])
        self.aux_heads = nn.ModuleList([
            nn.Conv2d(channels, 2, kernel_size=1)
            for channels in (128, 256, 512)
        ])
        self.boundary_features = nn.Sequential(
            nn.Conv2d(64, 16, kernel_size=3, padding=1), nn.ReLU(inplace=True))
        self.boundary_logits = nn.Conv2d(16, 1, kernel_size=1)
        self.mask_features = nn.Sequential(
            nn.Conv2d(64 + 16, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True))
        self.mask_correction = nn.Conv2d(64, 2, kernel_size=1)
        self.coarse_correction = nn.Conv2d(64, 2, kernel_size=1)
        self.point_mlp = nn.Sequential(
            nn.Conv1d(1 + 64 + 3 + text_dim, 128, kernel_size=1), nn.ReLU(inplace=True),
            nn.Conv1d(128, 128, kernel_size=1), nn.ReLU(inplace=True),
            nn.Conv1d(128, 1, kernel_size=1),
        )
        nn.init.zeros_(self.mask_correction.weight)
        nn.init.zeros_(self.mask_correction.bias)
        nn.init.zeros_(self.coarse_correction.weight)
        nn.init.zeros_(self.coarse_correction.bias)
        nn.init.zeros_(self.point_mlp[-1].weight)
        nn.init.zeros_(self.point_mlp[-1].bias)

    def forward(self, decoder_features, base_logits):
        """C1 FPN fusion with auxiliary heads, plus C3 contour fusion."""
        full_size = decoder_features[-1].shape[-2:]
        fused = self.projections[-1](decoder_features[-1])
        for projection, feature in zip(self.projections[:-1], decoder_features[1:4]):
            fused = fused + F.interpolate(
                projection(feature), size=full_size, mode='bilinear', align_corners=False)
        contour_features = self.boundary_features(decoder_features[-1])
        contour_logits = self.boundary_logits(contour_features)
        mask_features = self.mask_features(torch.cat((fused, contour_features), dim=1))
        mask_logits = base_logits + self.mask_correction(mask_features)
        coarse_size = (full_size[0] // 4, full_size[1] // 4)
        coarse_features = F.interpolate(fused, size=coarse_size, mode='bilinear',
                                        align_corners=False)
        coarse_logits = F.interpolate(base_logits, size=coarse_size, mode='bilinear',
                                      align_corners=False) + self.coarse_correction(coarse_features)
        aux_logits = [head(feature) for head, feature in
                      zip(self.aux_heads, (decoder_features[3], decoder_features[2],
                                           decoder_features[1]))]
        return mask_logits, coarse_logits, contour_logits, aux_logits

    def point_predictions(self, coarse_logits, fine_features, image, text, coordinates):
        """C2 point MLP on coarse logit, Dec1 detail, RGB, and text."""
        coarse = sample_points(coarse_logits.float(), coordinates)
        margin = coarse[:, 1:2] - coarse[:, 0:1]
        fine = sample_points(fine_features.float(), coordinates)
        rgb = sample_points(image.float() / 255.0, coordinates)
        words = text.float().unsqueeze(2).expand(-1, -1, coordinates.size(1))
        correction = self.point_mlp(torch.cat((margin, fine, rgb, words), dim=1))
        return margin + correction

    def training_points(self, coarse, contour_logits, fine_features, image,
                        text, target):
        """Sample 3N candidates, keep 75% uncertain/contour points, add random points."""
        batch = coarse.size(0)
        count = self.point_count
        candidates = torch.rand(batch, 3 * count, 2, device=coarse.device) * 2 - 1
        with torch.no_grad():
            sampled = sample_points(coarse.detach().float(), candidates)
            uncertainty = -(sampled[:, 1] - sampled[:, 0]).abs()
            contour = sample_points(contour_logits.detach().float(), candidates).sigmoid()[:, 0]
            scores = uncertainty + 0.5 * contour
            hard_count = int(count * 0.75)
            indices = scores.topk(hard_count, dim=1).indices
            hard = candidates.gather(1, indices.unsqueeze(2).expand(-1, -1, 2))
            random_points = torch.rand(batch, count - hard_count, 2,
                                       device=coarse.device) * 2 - 1
            coordinates = torch.cat((hard, random_points), dim=1)
        point_logits = self.point_predictions(coarse, fine_features, image, text, coordinates)
        labels = sample_points(target.float().unsqueeze(1), coordinates,
                               mode='nearest')
        return F.binary_cross_entropy_with_logits(point_logits.float(), labels)

    @torch.no_grad()
    def refine_inference(self, mask_logits, coarse, fine_features, image, text):
        """Two PointRend subdivisions: 1/4 -> 1/2 -> full resolution."""
        full_size = mask_logits.shape[-2:]
        refined = coarse
        for size in ((full_size[0] // 2, full_size[1] // 2), full_size):
            refined = F.interpolate(refined, size=size, mode='bilinear',
                                    align_corners=False)
            batch, _, height, width = refined.shape
            uncertainty = -(refined[:, 1] - refined[:, 0]).abs().flatten(1)
            indices = uncertainty.topk(min(self.point_count, height * width), dim=1).indices
            x = (indices % width).float()
            y = torch.div(indices, width, rounding_mode='floor').float()
            coordinates = torch.stack(((x + 0.5) * 2 / width - 1,
                                       (y + 0.5) * 2 / height - 1), dim=2)
            point_margin = self.point_predictions(
                refined, fine_features, image, text, coordinates).squeeze(1)
            current_margin = (refined[:, 1] - refined[:, 0]).flatten(1).gather(1, indices)
            correction = point_margin - current_margin
            foreground = refined[:, 1].flatten(1).scatter_add(1, indices, correction)
            refined = torch.stack((refined[:, 0], foreground.view(batch, height, width)), dim=1)
        # Preserve the full-resolution C1 mask when the point MLP is still zero.
        unrefined = F.interpolate(coarse, size=(full_size[0] // 2,
                                               full_size[1] // 2),
                                  mode='bilinear', align_corners=False)
        unrefined = F.interpolate(unrefined, size=full_size, mode='bilinear',
                                  align_corners=False)
        return mask_logits + (refined - unrefined)
