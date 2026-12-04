import logging
import math
from collections import OrderedDict
from contextlib import nullcontext

import mmcv
import numpy as np
import torch
import torch.nn.functional as F
import clip
import os

from models.archs.fcn_arch import FCNHead, BoundaryRefinementHead
from models.archs.q3_arch import Q3FullHead, lovasz_hinge
from models.archs.unet_arch import AttrUNet
from models.losses.accuracy import accuracy
from models.losses.cross_entropy_loss import CrossEntropyLoss

logger = logging.getLogger('base')


class ERLM():
    """Editing Region Generation model.
    """

    def __init__(self, opt):
        self.opt = opt
        # The original release assumes an NVIDIA CUDA device.  Prefer MPS on
        # Apple Silicon when available, otherwise fall back to CPU.
        if torch.backends.mps.is_available():
            self.device = torch.device('mps')
        elif torch.cuda.is_available():
            self.device = torch.device('cuda')
        else:
            self.device = torch.device('cpu')
        self.is_train = opt['is_train']

        clip_model, _ = clip.load('ViT-B/32', device=torch.device("cpu"))
        self.clip = clip_model.to(self.device)
        self.clip.eval()
        for parameter in self.clip.parameters():
            parameter.requires_grad_(False)
        self.encoder = AttrUNet(
            in_channels=opt['encoder_in_channels'], attr_embedding=opt['text_embedding_dim']).to(self.device)
        self.decoder = FCNHead(
            in_channels=opt['fc_in_channels'],
            in_index=opt['fc_in_index'],
            channels=opt['fc_channels'],
            num_convs=opt['fc_num_convs'],
            concat_input=opt['fc_concat_input'],
            dropout_ratio=opt['fc_dropout_ratio'],
            num_classes=opt['fc_num_classes'],
            align_corners=opt['fc_align_corners'],
        ).to(self.device)
        self.freeze_base = bool(opt.get('freeze_base', False))
        self.refinement_head = (
            BoundaryRefinementHead().to(self.device)
            if opt.get('use_boundary_refinement', False) else None)
        self.bag_only_refinement = bool(opt.get('bag_only_refinement', False))
        if self.bag_only_refinement and self.refinement_head is None:
            raise ValueError('bag_only_refinement requires use_boundary_refinement')
        self.q3_head = (Q3FullHead(text_dim=opt['text_embedding_dim']).to(self.device)
                        if opt.get('use_q3_full', False) else None)
        if self.refinement_head is not None and self.q3_head is not None:
            raise ValueError('Boundary-only and full Q3 heads cannot be enabled together.')
        if self.freeze_base:
            if self.refinement_head is None:
                raise ValueError('freeze_base requires use_boundary_refinement')
            for parameter in self.encoder.parameters():
                parameter.requires_grad_(False)
            for parameter in self.decoder.parameters():
                parameter.requires_grad_(False)

        self.init_training_settings()
        self.palette = [[0, 0, 0], [255, 255, 255]]

    def init_training_settings(self):
        optim_params = []

        for v in self.encoder.parameters():
            if v.requires_grad:
                optim_params.append(v)
        for v in self.decoder.parameters():
            if v.requires_grad:
                optim_params.append(v)
        if self.refinement_head is not None:
            optim_params.extend(self.refinement_head.parameters())
        param_groups = [{'params': optim_params, 'lr_scale': 1.0}]
        if self.q3_head is not None:
            param_groups.append({'params': self.q3_head.parameters(), 'lr_scale': 10.0})
        # set up optimizers
        self.optimizer = torch.optim.Adam(
            param_groups,
            self.opt['lr'],
            weight_decay=self.opt['weight_decay'])
        self.log_dict = OrderedDict()
        self.entropy_loss = CrossEntropyLoss().to(self.device)
        self.dice_weight = float(self.opt.get('dice_weight') or 0)
        self.boundary_weight = float(self.opt.get('boundary_weight') or 0)
        self.lovasz_weight = float(self.opt.get('lovasz_weight') or 0)
        self.point_weight = float(self.opt.get('point_weight') or 0)
        self.use_amp = bool(self.opt.get('amp')) and self.device.type == 'cuda'
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)

    def predict_logits(self, image, text_embedding, categories=None):
        with torch.no_grad() if self.freeze_base else nullcontext():
            features = self.encoder(image, text_embedding)
            logits = self.decoder(features)
        self.contour_logits = None
        if self.refinement_head is not None:
            if self.bag_only_refinement and (
                    categories is None or len(categories) != image.size(0)):
                raise ValueError('Bag refinement requires one category per image.')
            if self.bag_only_refinement:
                self.base_logits = logits.detach()
            correction, self.contour_logits = self.refinement_head(
                image, features[-1], logits)
            if self.bag_only_refinement:
                bag_gate = logits.new_tensor(
                    [category == 'bag' for category in categories]
                ).view(-1, 1, 1, 1)
                correction = correction * bag_gate
            logits = logits + correction
        self.q3_aux_logits = None
        self.q3_coarse_logits = None
        if self.q3_head is not None:
            logits, self.q3_coarse_logits, self.contour_logits, self.q3_aux_logits = (
                self.q3_head(features, logits))
            self.q3_fine_features = features[-1]
            if not self.q3_head.training or not torch.is_grad_enabled():
                logits = self.q3_head.refine_inference(
                    logits, self.q3_coarse_logits, features[-1], image, text_embedding)
        return logits

    def segmentation_loss(self, logits, mask):
        ce = F.cross_entropy(logits, mask)
        loss = ce
        metrics = {'loss_ce': ce.detach()}
        if self.bag_only_refinement:
            false_positive = (self.base_logits.argmax(dim=1) == 1) & (mask == 0)
            if false_positive.any():
                spill = F.cross_entropy(logits, mask, reduction='none')
                spill = spill[false_positive].mean()
                loss = loss + 0.5 * spill
                metrics['loss_spill'] = spill.detach()
        if self.dice_weight:
            foreground = logits.float().softmax(dim=1)[:, 1]
            target = mask.float()
            intersection = (foreground * target).sum(dim=(1, 2))
            denominator = foreground.sum(dim=(1, 2)) + target.sum(dim=(1, 2))
            dice = 1 - ((2 * intersection + 1) / (denominator + 1)).mean()
            loss = loss + self.dice_weight * dice
            metrics['loss_dice'] = dice.detach()
        if self.q3_head is not None and self.lovasz_weight:
            margin = logits[:, 1] - logits[:, 0]
            lovasz = lovasz_hinge(margin, mask)
            loss = loss + self.lovasz_weight * lovasz
            metrics['loss_lovasz'] = lovasz.detach()
        if self.boundary_weight:
            target = mask.float().unsqueeze(1)
            dilated = F.max_pool2d(target, 7, stride=1, padding=3)
            eroded = -F.max_pool2d(-target, 7, stride=1, padding=3)
            boundary = (dilated - eroded).clamp(0, 1)
            if self.contour_logits is None:
                raise ValueError('Boundary loss requires the contour branch.')
            positives = boundary.sum().clamp_min(1)
            negatives = boundary.numel() - positives
            pos_weight = (negatives / positives).clamp(min=1, max=20)
            contour_loss = F.binary_cross_entropy_with_logits(
                self.contour_logits.float(), boundary, pos_weight=pos_weight)
            if self.q3_head is not None:
                probability = self.contour_logits.float().sigmoid()
                intersection = (probability * boundary).sum(dim=(1, 2, 3))
                denominator = (probability + boundary).sum(dim=(1, 2, 3))
                edge_dice = 1 - ((2 * intersection + 1) / (denominator + 1)).mean()
                contour_loss = contour_loss + edge_dice
                metrics['loss_edge_dice'] = edge_dice.detach()
            loss = loss + self.boundary_weight * contour_loss
            metrics['loss_contour'] = contour_loss.detach()
        if self.q3_head is not None:
            coarse_target = F.interpolate(mask.float().unsqueeze(1),
                                          size=self.q3_coarse_logits.shape[-2:],
                                          mode='nearest').squeeze(1).long()
            coarse_loss = F.cross_entropy(self.q3_coarse_logits, coarse_target)
            loss = loss + 0.4 * coarse_loss
            metrics['loss_coarse'] = coarse_loss.detach()
            for index, (aux, weight) in enumerate(
                    zip(self.q3_aux_logits, (0.4, 0.2, 0.1)), start=2):
                downsampled = F.interpolate(mask.float().unsqueeze(1),
                                            size=aux.shape[-2:], mode='nearest').squeeze(1).long()
                aux_loss = F.cross_entropy(aux, downsampled)
                loss = loss + weight * aux_loss
                metrics[f'loss_aux{index}'] = aux_loss.detach()
            point_loss = self.q3_head.training_points(
                self.q3_coarse_logits, self.contour_logits, self.q3_fine_features,
                self.image, self.text, mask)
            loss = loss + self.point_weight * point_loss
            metrics['loss_point'] = point_loss.detach()
        metrics['loss_total'] = loss.detach()
        return loss, metrics

    def feed_data(self, data):
        self.image = data['image'].to(self.device)
        self.mask = data['mask'].to(self.device)
        self.categories = data['category']
        text = data['text']
        text_inputs = torch.cat([clip.tokenize(text)]).to(self.device)
        with torch.no_grad():
            self.text = self.clip.encode_text(text_inputs)

    def optimize_parameters(self):
        if self.freeze_base:
            self.encoder.eval()
            self.decoder.eval()
        else:
            self.encoder.train()
            self.decoder.train()
        if self.refinement_head is not None:
            self.refinement_head.train()
        if self.q3_head is not None:
            self.q3_head.train()

        self.optimizer.zero_grad()
        with torch.cuda.amp.autocast(enabled=self.use_amp):
            self.seg_logits = self.predict_logits(self.image, self.text, self.categories)
            loss, metrics = self.segmentation_loss(self.seg_logits, self.mask)
        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.log_dict.update(metrics)
        self.seg_logits = None
        self.contour_logits = None
        self.q3_aux_logits = None
        self.q3_coarse_logits = None
        self.q3_fine_features = None
        if self.bag_only_refinement:
            self.base_logits = None

    def inference(self, data_loader, save_dir):
        self.encoder.eval()
        self.decoder.eval()
        if self.refinement_head is not None:
            self.refinement_head.eval()
        if self.q3_head is not None:
            self.q3_head.eval()

        acc = 0
        num = 0

        for _, data in enumerate(data_loader):
            image = data['image'].to(self.device)
            text = data['text']
            text_inputs = torch.cat([clip.tokenize(text)]).to(self.device)
            mask = data['mask'].to(self.device)
            img_name = data['img_name']

            num += image.size(0)
            with torch.no_grad():
                text_embedding = self.clip.encode_text(text_inputs)
                seg_logits = self.predict_logits(image, text_embedding, data['category'])
            seg_pred = seg_logits.argmax(dim=1)
            acc += accuracy(seg_logits, mask)
            palette_label = self.palette_result(mask.cpu().numpy())
            palette_pred = self.palette_result(seg_pred.cpu().numpy())
            image_numpy = image[0].cpu().numpy().astype(np.uint8).transpose(1, 2, 0)
            image_numpy = image_numpy[..., ::-1]
            concat_result = np.concatenate(
                (image_numpy, palette_pred, palette_label), axis=1)
            img_name_base, img_name_ext = os.path.splitext(img_name[0])
            mmcv.imwrite(concat_result, f'{save_dir}/{img_name_base}_{text[0]}{img_name_ext}')

        if not self.freeze_base:
            self.encoder.train()
            self.decoder.train()
        if self.refinement_head is not None:
            self.refinement_head.train()
        if self.q3_head is not None:
            self.q3_head.train()
        return (acc / num).item()

    def evaluate_iou(self, data_loader):
        """Evaluate pair IoU without saving thousands of preview images."""
        self.encoder.eval()
        self.decoder.eval()
        if self.refinement_head is not None:
            self.refinement_head.eval()
        if self.q3_head is not None:
            self.q3_head.eval()
        category_scores = {}
        total_iou = 0.0
        count = 0
        with torch.no_grad():
            for data in data_loader:
                image = data['image'].to(self.device)
                mask = data['mask'].to(self.device).bool()
                tokens = clip.tokenize(data['text']).to(self.device)
                logits = self.predict_logits(image, self.clip.encode_text(tokens),
                                             data['category'])
                pred = logits.argmax(dim=1).bool()
                intersection = (pred & mask).flatten(1).sum(dim=1)
                union = (pred | mask).flatten(1).sum(dim=1)
                ious = torch.where(union > 0, intersection.float() / union, 1.0)
                for category, iou in zip(data['category'], ious.tolist()):
                    total_iou += iou
                    count += 1
                    category_scores.setdefault(category, []).append(iou)
        small = [category_scores[c] for c in ('belt', 'bag', 'glasses', 'sunglasses')
                 if c in category_scores]
        return {
            'pair_iou': total_iou / count,
            'category_iou': sum(sum(v) / len(v) for v in category_scores.values()) / len(category_scores),
            'small_iou': sum(sum(v) / len(v) for v in small) / len(small) if small else 0.0,
            'weak_category_iou': {
                category: sum(category_scores[category]) / len(category_scores[category])
                for category in ('belt', 'bag', 'glasses', 'sunglasses')
                if category in category_scores
            },
        }

    def get_current_log(self):
        return self.log_dict

    def update_learning_rate(self, epoch):
        """Update learning rate.

        Args:
            current_iter (int): Current iteration.
            warmup_iter (int): Warmup iter numbers. -1 for no warmup.
                Default: -1.
        """
        lr = self.optimizer.param_groups[0]['lr']

        if self.opt['lr_decay'] == 'step':
            lr = self.opt['lr'] * (
                self.opt['gamma']**(epoch // self.opt['step']))
        elif self.opt['lr_decay'] == 'cos':
            lr = self.opt['lr'] * (
                1 + math.cos(math.pi * epoch / self.opt['num_epochs'])) / 2
        elif self.opt['lr_decay'] == 'linear':
            lr = self.opt['lr'] * (1 - epoch / self.opt['num_epochs'])
        elif self.opt['lr_decay'] == 'linear2exp':
            if epoch < self.opt['turning_point'] + 1:
                # learning rate decay as 95%
                # at the turning point (1 / 95% = 1.0526)
                lr = self.opt['lr'] * (
                    1 - epoch / int(self.opt['turning_point'] * 1.0526))
            else:
                lr *= self.opt['gamma']
        elif self.opt['lr_decay'] == 'schedule':
            if epoch in self.opt['schedule']:
                lr *= self.opt['gamma']
        else:
            raise ValueError('Unknown lr mode {}'.format(self.opt['lr_decay']))
        # set learning rate
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr * param_group.get('lr_scale', 1.0)

        return lr

    def save_network(self, save_path):
        """Save networks.
        """

        save_dict = {}
        save_dict['encoder'] = self.encoder.state_dict()
        save_dict['decoder'] = self.decoder.state_dict()
        if self.refinement_head is not None:
            save_dict['refinement_head'] = self.refinement_head.state_dict()
            save_dict['refinement_type'] = (
                'bag_refinement' if self.bag_only_refinement else 'boundary')
        if self.q3_head is not None:
            save_dict['q3_head'] = self.q3_head.state_dict()

        torch.save(save_dict, save_path)

    def load_network(self):
        checkpoint = torch.load(
            self.opt['pretrained_model_path'], map_location=self.device)

        self.encoder.load_state_dict(
            checkpoint['encoder'], strict=True)
        self.encoder.eval()

        self.decoder.load_state_dict(
            checkpoint['decoder'], strict=True)
        self.decoder.eval()
        if self.refinement_head is not None:
            if 'refinement_head' in checkpoint:
                expected_type = ('bag_refinement' if self.bag_only_refinement
                                 else 'boundary')
                if checkpoint.get('refinement_type') != expected_type:
                    raise ValueError(f'Checkpoint refiner is not {expected_type}.')
                self.refinement_head.load_state_dict(checkpoint['refinement_head'])
            self.refinement_head.eval()
        elif 'refinement_head' in checkpoint:
            raise ValueError('Checkpoint has a refinement head; enable use_boundary_refinement.')
        if self.q3_head is not None:
            if 'q3_head' in checkpoint:
                self.q3_head.load_state_dict(checkpoint['q3_head'])
            self.q3_head.eval()
        elif 'q3_head' in checkpoint:
            raise ValueError('Checkpoint has a full Q3 head; enable use_q3_full.')

    def palette_result(self, result):
        seg = result[0]
        palette = np.array(self.palette)
        assert palette.shape[1] == 3
        assert len(palette.shape) == 2
        color_seg = np.zeros((seg.shape[0], seg.shape[1], 3), dtype=np.uint8)
        for label, color in enumerate(palette):
            color_seg[seg == label, :] = color
        # convert to BGR
        color_seg = color_seg[..., ::-1]
        return color_seg
