"""Evaluate ERLM localization under semantically equivalent prompt variants."""

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import clip
import cv2
import numpy as np
import torch
from PIL import Image

from models import create_model
from utils.options import dict_to_nonedict, parse


CLOTH_TYPES = [
    'tank top', 'tank shirt', 'T-shirt', 'shirt', 'sweater', 'upper clothing',
    'pants', 'shorts', 'trousers', 'skirt', 'lower clothing', 'outer clothing',
    'dress', 'rompers', 'belt', 'sunglasses', 'glasses', 'bag',
]


def load_image(path):
    with Image.open(path) as image:
        width, height = image.size
        image = image.resize((width // 2, height // 2), Image.Resampling.NEAREST)
        return np.asarray(image).transpose(2, 0, 1).astype(np.float32)


def category_from_text(text):
    lowered = text.lower()
    for category in sorted(CLOTH_TYPES, key=len, reverse=True):
        if category.lower() in lowered:
            return category
    return None


def prompt_variants(text, category):
    # These variants keep the target object fixed but alter wording and specificity.
    return {
        'exact_dataset_prompt': text,
        'category_only': category,
        'article_category': f'a {category}',
        'natural_instruction': f'change the {category} to a different {category}',
    }


def scores(gt, pred):
    intersection = np.logical_and(gt, pred).sum()
    union = np.logical_or(gt, pred).sum()
    # Three-pixel inner boundary band at the 256x512 evaluation resolution.
    kernel = np.ones((7, 7), dtype=np.uint8)
    gt_edge = gt & ~cv2.erode(gt.astype(np.uint8), kernel).astype(bool)
    pred_edge = pred & ~cv2.erode(pred.astype(np.uint8), kernel).astype(bool)
    edge_union = np.logical_or(gt_edge, pred_edge).sum()
    return {
        'iou': float(intersection / union) if union else 1.0,
        'boundary_iou': float(np.logical_and(gt_edge, pred_edge).sum() / edge_union)
        if edge_union else 1.0,
        'precision': float(intersection / pred.sum()) if pred.sum() else 0.0,
        'recall': float(intersection / gt.sum()) if gt.sum() else 0.0,
        'pred_area_fraction': float(pred.mean()),
        'gt_area_fraction': float(gt.mean()),
    }


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elif device.type == 'mps' and hasattr(torch.mps, 'synchronize'):
        torch.mps.synchronize()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ann_file', required=True)
    parser.add_argument('--image_dir', required=True)
    parser.add_argument('--mask_dir', required=True)
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--erlm_model_path', required=True)
    parser.add_argument('--opt', default='./configs/region_gen.yml')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--max_images', type=int, default=0)
    parser.add_argument('--variant_names', default='exact_dataset_prompt,category_only,natural_instruction')
    parser.add_argument('--boundary_refinement', action='store_true',
                        help='Enable the boundary refiner when evaluating its checkpoint.')
    parser.add_argument('--bag_refinement', action='store_true',
                        help='Enable the bag-only refiner; other categories use original ERLM logits.')
    parser.add_argument('--q3_full', action='store_true',
                        help='Enable C1+C2+C3 and PointRend for a full-Q3 checkpoint.')
    args = parser.parse_args()
    requested_variants = [name.strip() for name in args.variant_names.split(',') if name.strip()]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    annotations = [json.loads(line) for line in Path(args.ann_file).read_text().splitlines() if line.strip()]

    records = []
    for row in annotations:
        category = category_from_text(row['text'])
        if category is None:
            continue
        records.append({
            'image': row['image'],
            'mask': row['mask'],
            'source_prompt': row['text'],
            'category': category,
            'variants': prompt_variants(row['text'], category),
        })
        if args.max_images and len(records) >= args.max_images:
            break

    opt = parse(args.opt, is_train=True)
    opt['pretrained_model_path'] = args.erlm_model_path
    opt['use_boundary_refinement'] = args.boundary_refinement or args.bag_refinement
    opt['bag_only_refinement'] = args.bag_refinement
    opt['use_q3_full'] = args.q3_full
    model = create_model(dict_to_nonedict(opt))
    model.load_network()
    model.encoder.eval()
    model.decoder.eval()
    device = model.device

    result_path = output_dir / 'prompt-robustness-results.jsonl'
    accum = defaultdict(list)
    category_accum = defaultdict(lambda: defaultdict(list))
    variant_seconds = defaultdict(float)
    variant_counts = defaultdict(int)

    with result_path.open('w') as handle:
        for start in range(0, len(records), args.batch_size):
            batch_records = records[start:start + args.batch_size]
            images = []
            gt_masks = []
            for row in batch_records:
                image = load_image(str(Path(args.image_dir) / row['image']))
                images.append(torch.from_numpy(image))
                gt = np.asarray(Image.open(Path(args.mask_dir) / row['mask']).convert('L').resize((256, 512), Image.Resampling.NEAREST)) > 0
                gt_masks.append(gt)
            image_tensor = torch.stack(images).to(device)

            for variant_name in requested_variants:
                synchronize(device)
                started = time.perf_counter()
                texts = [row['variants'][variant_name] for row in batch_records]
                text_inputs = clip.tokenize(texts).to(device)
                with torch.no_grad():
                    text_embedding = model.clip.encode_text(text_inputs)
                    seg_logits = model.predict_logits(
                        image_tensor, text_embedding,
                        [row['category'] for row in batch_records])
                predictions = seg_logits.argmax(dim=1).cpu().numpy() > 0
                synchronize(device)
                variant_seconds[variant_name] += time.perf_counter() - started
                variant_counts[variant_name] += len(batch_records)

                for row, gt, pred in zip(batch_records, gt_masks, predictions):
                    metric = scores(gt, pred)
                    result = {
                        'image': row['image'],
                        'mask': row['mask'],
                        'category': row['category'],
                        'source_prompt': row['source_prompt'],
                        'variant': variant_name,
                        'prompt': row['variants'][variant_name],
                        **metric,
                    }
                    handle.write(json.dumps(result) + '\n')
                    accum[variant_name].append(metric)
                    category_accum[variant_name][row['category']].append(metric)
            handle.flush()
            print(f'processed {min(start + args.batch_size, len(records))}/{len(records)}', flush=True)

    def mean_metrics(values):
        keys = values[0].keys()
        return {key: round(float(np.mean([item[key] for item in values])), 5) for key in keys}

    summary = {
        'num_annotation_rows': len(records),
        'device': str(device),
        'overall': {variant: mean_metrics(values) for variant, values in accum.items()},
        'by_category': {
            variant: {category: mean_metrics(values) for category, values in categories.items()}
            for variant, categories in category_accum.items()
        },
    }
    summary['latency_ms_per_pair'] = {
        variant: round(1000 * variant_seconds[variant] / variant_counts[variant], 3)
        for variant in requested_variants if variant_counts[variant]
    }
    summary['erlm_parameters'] = sum(
        parameter.numel() for module in (model.encoder, model.decoder,
                                         model.refinement_head, model.q3_head)
        if module is not None for parameter in module.parameters())
    summary['category_mean_iou'] = {
        variant: round(float(np.mean([values['iou'] for values in categories.values()])), 5)
        for variant, categories in summary['by_category'].items()
    }
    summary['small_category_mean_iou'] = {}
    for variant, categories in summary['by_category'].items():
        values = [categories[category]['iou']
                  for category in ('belt', 'bag', 'glasses', 'sunglasses')
                  if category in categories]
        summary['small_category_mean_iou'][variant] = (
            round(float(np.mean(values)), 5) if values else None)
    (output_dir / 'prompt-robustness-summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
