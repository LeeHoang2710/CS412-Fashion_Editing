"""Checkpoint fine-tuning and small-object ERLM ablations for one Colab GPU."""

import argparse
import json
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from tqdm.auto import tqdm

from dataset.dfmm_spotlight import DFMMSpotlight
from models import create_model
from utils.options import dict_to_nonedict, parse


WEAK_CATEGORIES = frozenset(('belt', 'bag', 'glasses', 'sunglasses'))


def image_level_split(dataset, fraction, seed):
    """Keep every (image, mask, text) pair from an image on one side."""
    image_names = sorted(set(dataset._image_fnames))
    if len(image_names) < 2:
        raise ValueError('At least two distinct images are required.')
    random.Random(seed).shuffle(image_names)
    val_count = max(1, min(len(image_names) - 1, round(len(image_names) * fraction)))
    val_images = set(image_names[:val_count])
    train_indices = [i for i, name in enumerate(dataset._image_fnames) if name not in val_images]
    val_indices = [i for i, name in enumerate(dataset._image_fnames) if name in val_images]
    return train_indices, val_indices


def make_sampler(dataset, indices, boost, seed):
    weights = [boost if dataset._cloth_texts[i]['type'] in WEAK_CATEGORIES else 1.0
               for i in indices]
    generator = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(weights, num_samples=len(indices),
                                 replacement=True, generator=generator)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data_root', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--variant', choices=('baseline', 'loss', 'multiscale'),
                        default='multiscale')
    parser.add_argument('--output_dir', type=Path, default=Path('experiments/erlm_colab'))
    parser.add_argument('--opt', default='configs/region_gen.yml')
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--val_fraction', type=float, default=0.05)
    parser.add_argument('--train_fraction', type=float, default=1.0,
                        help='Image-level fraction of the remaining training split for a quick pilot.')
    parser.add_argument('--weak_boost', type=float, default=3.0)
    parser.add_argument('--seed', type=int, default=2023)
    parser.add_argument('--text_mode', choices=('category_random', 'original'),
                        default='category_random')
    args = parser.parse_args()
    if not 0 < args.val_fraction < 1:
        parser.error('--val_fraction must be between 0 and 1')
    if not 0 < args.train_fraction <= 1:
        parser.error('--train_fraction must be in (0, 1]')
    if args.epochs < 1 or args.batch_size < 1 or args.weak_boost < 1:
        parser.error('epochs and batch size must be positive; weak boost must be at least 1')
    if not args.checkpoint.is_file():
        parser.error(f'Checkpoint not found: {args.checkpoint}')
    for part in ('train_images', 'mask', 'mask_ann/train_ann_file.jsonl'):
        if not (args.data_root / part).exists():
            parser.error(f'Dataset part not found: {args.data_root / part}')

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    opt = parse(args.opt, is_train=True)
    opt.update({
        'pretrained_model_path': str(args.checkpoint),
        'use_multiscale_refinement': args.variant == 'multiscale',
        'dice_weight': 0.5 if args.variant != 'baseline' else 0.0,
        'boundary_weight': 0.2 if args.variant != 'baseline' else 0.0,
        'amp': True,
        'lr': args.lr,
        'lr_decay': 'cos',
        'num_epochs': args.epochs,
    })

    annotations = args.data_root / 'mask_ann/train_ann_file.jsonl'
    dataset_args = dict(mask_dir=str(args.data_root / 'mask'),
                        img_dir=str(args.data_root / 'train_images'),
                        ann_file=str(annotations))
    train_dataset = DFMMSpotlight(**dataset_args, text_mode=args.text_mode)
    val_dataset = DFMMSpotlight(**dataset_args, text_mode='original')
    train_indices, val_indices = image_level_split(train_dataset, args.val_fraction, args.seed)
    if args.train_fraction < 1:
        train_images = sorted(set(train_dataset._image_fnames[i] for i in train_indices))
        random.Random(args.seed + 1).shuffle(train_images)
        keep = set(train_images[:max(1, round(len(train_images) * args.train_fraction))])
        train_indices = [i for i in train_indices if train_dataset._image_fnames[i] in keep]
    sampler = (make_sampler(train_dataset, train_indices, args.weak_boost, args.seed)
               if args.variant != 'baseline' else None)
    loader_args = dict(num_workers=args.num_workers, pin_memory=torch.cuda.is_available())
    train_loader = DataLoader(
        Subset(train_dataset, train_indices), batch_size=args.batch_size,
        sampler=sampler, shuffle=sampler is None, drop_last=True, **loader_args)
    val_loader = DataLoader(
        Subset(val_dataset, val_indices), batch_size=args.batch_size,
        shuffle=False, **loader_args)

    model = create_model(dict_to_nonedict(opt))
    model.load_network()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = args.output_dir / args.variant
    run_dir.mkdir(parents=True, exist_ok=True)
    split_info = {
        'seed': args.seed,
        'train_fraction': args.train_fraction,
        'train_pairs': len(train_indices),
        'val_pairs': len(val_indices),
        'train_images': len(set(train_dataset._image_fnames[i] for i in train_indices)),
        'val_images': len(set(train_dataset._image_fnames[i] for i in val_indices)),
    }
    (run_dir / 'split.json').write_text(json.dumps(split_info, indent=2))
    print(json.dumps({'variant': args.variant, 'device': str(model.device), **split_info}), flush=True)

    best_category_iou = -1.0
    history = []
    for epoch in range(args.epochs):
        lr = model.update_learning_rate(epoch)
        train_progress = tqdm(
            train_loader, desc=f'{args.variant} train {epoch + 1}/{args.epochs}',
            unit='batch', dynamic_ncols=True)
        for step, batch in enumerate(train_progress, start=1):
            model.feed_data(batch)
            model.optimize_parameters()
            if step == 1 or step % 25 == 0 or step == len(train_loader):
                losses = model.get_current_log()
                train_progress.set_postfix(
                    {name.removeprefix('loss_'): f'{float(value):.4f}'
                     for name, value in losses.items()}, refresh=False)
        val_progress = tqdm(
            val_loader, desc=f'{args.variant} val {epoch + 1}/{args.epochs}',
            unit='batch', dynamic_ncols=True, leave=False)
        metrics = model.evaluate_iou(val_progress)
        record = {'epoch': epoch + 1, 'lr': lr, **metrics}
        history.append(record)
        print(json.dumps(record), flush=True)
        # Every category has equal weight for checkpoint choice.
        if metrics['category_iou'] > best_category_iou:
            best_category_iou = metrics['category_iou']
            model.save_network(str(run_dir / 'best.pth'))
            (run_dir / 'best_metrics.json').write_text(json.dumps(record, indent=2))
        (run_dir / 'history.json').write_text(json.dumps(history, indent=2))


if __name__ == '__main__':
    main()
