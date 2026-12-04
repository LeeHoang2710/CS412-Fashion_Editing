"""Train baseline, focused refiners, or proposal-faithful full Q3 ERLM."""

import argparse
import json
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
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


def targeted_indices(dataset, indices, seed):
    """Use every weak-category pair plus equally many ordinary pairs."""
    weak = [i for i in indices if dataset._cloth_texts[i]['type'] in WEAK_CATEGORIES]
    ordinary = [i for i in indices if dataset._cloth_texts[i]['type'] not in WEAK_CATEGORIES]
    if not weak or not ordinary:
        raise ValueError('Targeted training needs weak and ordinary garment pairs.')
    replay = random.Random(seed + 2).sample(ordinary, min(len(weak), len(ordinary)))
    return sorted(weak + replay), len(weak)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data_root', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--variant', choices=('baseline', 'boundary', 'bag_refinement', 'q3_full'),
                        default='boundary')
    parser.add_argument('--output_dir', type=Path, default=Path('experiments/erlm_colab'))
    parser.add_argument('--opt', default='configs/region_gen.yml')
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--lr', type=float, default=None,
                        help='Default: 1e-5 for baseline/full Q3, 1e-4 for frozen-base refiners.')
    parser.add_argument('--val_fraction', type=float, default=0.05)
    parser.add_argument('--train_fraction', type=float, default=1.0,
                        help='Image-level fraction of the remaining training split for a quick pilot.')
    parser.add_argument('--target_only', action='store_true',
                        help='For q3_full, train only belt, bag, glasses, and sunglasses pairs.')
    parser.add_argument('--seed', type=int, default=2023)
    parser.add_argument('--text_mode', choices=('category_random', 'original'),
                        default='category_random')
    args = parser.parse_args()
    if not 0 < args.val_fraction < 1:
        parser.error('--val_fraction must be between 0 and 1')
    if not 0 < args.train_fraction <= 1:
        parser.error('--train_fraction must be in (0, 1]')
    if args.epochs < 1 or args.batch_size < 1:
        parser.error('epochs and batch size must be positive')
    if args.lr is not None and args.lr <= 0:
        parser.error('--lr must be positive')
    if args.target_only and args.variant != 'q3_full':
        parser.error('--target_only requires --variant q3_full')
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
        'use_boundary_refinement': args.variant in ('boundary', 'bag_refinement'),
        'bag_only_refinement': args.variant == 'bag_refinement',
        'use_q3_full': args.variant == 'q3_full',
        'freeze_base': args.variant in ('boundary', 'bag_refinement'),
        'dice_weight': 0.5 if args.variant in ('boundary', 'bag_refinement') else 0.0,
        'boundary_weight': 0.2 if args.variant in ('boundary', 'bag_refinement', 'q3_full') else 0.0,
        'lovasz_weight': 0.2 if args.variant == 'q3_full' else 0.0,
        'point_weight': 1.0 if args.variant == 'q3_full' else 0.0,
        'amp': True,
        'lr': args.lr if args.lr is not None else (
            1e-4 if args.variant in ('boundary', 'bag_refinement') else 1e-5),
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
    weak_pairs = None
    if args.variant == 'boundary':
        train_indices, weak_pairs = targeted_indices(train_dataset, train_indices, args.seed)
    elif args.variant == 'bag_refinement':
        train_indices = [i for i in train_indices
                         if train_dataset._cloth_texts[i]['type'] == 'bag']
        weak_pairs = len(train_indices)
    elif args.target_only:
        train_indices = [i for i in train_indices
                         if train_dataset._cloth_texts[i]['type'] in WEAK_CATEGORIES]
        weak_pairs = len(train_indices)
    if args.variant == 'bag_refinement':
        val_indices = [i for i in val_indices
                       if val_dataset._cloth_texts[i]['type'] == 'bag']
        if not val_indices:
            parser.error('No bag pairs in the validation split; change --seed')
    if len(train_indices) < args.batch_size:
        parser.error('Training subset has fewer pairs than --batch_size')
    loader_args = dict(num_workers=args.num_workers, pin_memory=torch.cuda.is_available())
    train_loader = DataLoader(
        Subset(train_dataset, train_indices), batch_size=args.batch_size,
        shuffle=True, drop_last=True,
        generator=torch.Generator().manual_seed(args.seed), **loader_args)
    val_loader = DataLoader(
        Subset(val_dataset, val_indices), batch_size=args.batch_size,
        shuffle=False, **loader_args)

    model = create_model(dict_to_nonedict(opt))
    model.load_network()
    trainable_parameters = sum(
        parameter.numel()
        for module in (model.encoder, model.decoder, model.refinement_head, model.q3_head)
        if module is not None
        for parameter in module.parameters() if parameter.requires_grad)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = args.output_dir / args.variant
    run_dir.mkdir(parents=True, exist_ok=True)
    split_info = {
        'seed': args.seed,
        'train_fraction': args.train_fraction,
        'target_only': args.target_only,
        'target_categories': sorted(WEAK_CATEGORIES) if args.target_only else None,
        'train_category': 'bag' if args.variant == 'bag_refinement' else None,
        'weak_pairs': weak_pairs,
        'trainable_parameters': trainable_parameters,
        'train_pairs': len(train_indices),
        'val_pairs': len(val_indices),
        'train_images': len(set(train_dataset._image_fnames[i] for i in train_indices)),
        'val_images': len(set(train_dataset._image_fnames[i] for i in val_indices)),
    }
    (run_dir / 'split.json').write_text(json.dumps(split_info, indent=2))
    print(json.dumps({'variant': args.variant, 'device': str(model.device), **split_info}), flush=True)

    best_score = -1.0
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
        selection_metric = ('bag_iou' if args.variant == 'bag_refinement' else
                            'small_iou' if args.variant in ('boundary', 'q3_full') else
                            'category_iou')
        record = {'epoch': epoch + 1, 'lr': lr,
                  'selection_metric': selection_metric, **metrics}
        if args.variant == 'bag_refinement':
            record['bag_iou'] = metrics['weak_category_iou']['bag']
        history.append(record)
        print(json.dumps(record), flush=True)
        # The targeted refiner is selected on the weakness it is meant to fix.
        score = record[selection_metric]
        if score > best_score:
            best_score = score
            model.save_network(str(run_dir / 'best.pth'))
            (run_dir / 'best_metrics.json').write_text(json.dumps(record, indent=2))
        (run_dir / 'history.json').write_text(json.dumps(history, indent=2))


if __name__ == '__main__':
    main()
