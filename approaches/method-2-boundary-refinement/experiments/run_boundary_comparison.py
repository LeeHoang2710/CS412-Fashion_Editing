"""Evaluate released ERLM, train the boundary head, then compare on one test set.

Run from code/TexFit. Test annotations are used only before/after training,
never to choose the training checkpoint.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EVALUATOR = ROOT / 'experiments/evaluate_prompt_robustness.py'
TRAINER = ROOT / 'train-erlm-colab.py'
SUMMARY_NAME = 'prompt-robustness-summary.json'
VARIANT = 'exact_dataset_prompt'
WEAK_CATEGORIES = ('belt', 'bag', 'glasses', 'sunglasses')
METRICS = ('iou', 'boundary_iou', 'precision', 'recall',
           'pred_area_fraction', 'gt_area_fraction')


def run(command):
    print('\n$ ' + ' '.join(map(str, command)), flush=True)
    subprocess.run([str(part) for part in command], cwd=ROOT, check=True)


def selected(summary, category=None):
    if category is None:
        return summary['overall'][VARIANT]
    return summary['by_category'][VARIANT].get(category, {})


def mean_category_metric(summary, metric, categories=None):
    values = summary['by_category'][VARIANT]
    names = categories if categories is not None else values.keys()
    found = [values[name][metric] for name in names if name in values]
    return sum(found) / len(found) if found else None


def make_report(before, after, best, output_dir):
    if before['num_annotation_rows'] != after['num_annotation_rows']:
        raise ValueError('Before and after evaluated different numbers of test pairs.')
    rows = []

    def add(label, old, new, unit='percent'):
        rows.append({'metric': label, 'baseline': old, 'finetuned': new,
                     'change': None if old is None or new is None else new - old,
                     'unit': unit})

    for metric in METRICS:
        add(f'All pairs: {metric}', selected(before)[metric], selected(after)[metric])
    for metric in ('iou', 'boundary_iou'):
        add(f'All categories mean: {metric}',
            mean_category_metric(before, metric), mean_category_metric(after, metric))
        add(f'Weak categories mean: {metric}',
            mean_category_metric(before, metric, WEAK_CATEGORIES),
            mean_category_metric(after, metric, WEAK_CATEGORIES))
    category_names = sorted(set(before['by_category'][VARIANT]) |
                            set(after['by_category'][VARIANT]))
    for category in category_names:
        for metric in ('iou', 'boundary_iou'):
            add(f'{category}: {metric}', selected(before, category).get(metric),
                selected(after, category).get(metric))
    add('Latency: ms per pair', before['latency_ms_per_pair'][VARIANT],
        after['latency_ms_per_pair'][VARIANT], unit='ms')

    report = {
        'comparison': 'released ERLM checkpoint vs selected boundary checkpoint',
        'evaluation_split': 'official test annotations',
        'prompt': VARIANT,
        'test_pairs': before['num_annotation_rows'],
        'best_training_epoch': best['epoch'],
        'best_validation_metrics': best,
        'rows': rows,
        'before_summary': before,
        'after_summary': after,
    }
    (output_dir / 'comparison.json').write_text(json.dumps(report, indent=2) + '\n')

    def display(value, unit):
        if value is None:
            return '—'
        return f'{value * 100:.2f}%' if unit == 'percent' else f'{value:.2f}'

    def delta(value, unit):
        if value is None:
            return '—'
        return f'{value * 100:+.2f} pp' if unit == 'percent' else f'{value:+.2f} ms'

    lines = [
        '# Boundary refiner: before and after', '',
        f'Evaluation: {report["test_pairs"]} pairs from the same official test annotations; '
        'exact dataset prompts in both runs.',
        f'Training checkpoint: best validation small-category IoU at epoch {best["epoch"]}. '
        'The test set did not select the checkpoint.', '',
        '| Metric | Baseline (released, before training) | Boundary fine-tuned | Change |',
        '| --- | ---: | ---: | ---: |',
    ]
    for row in rows:
        lines.append(f'| {row["metric"]} | {display(row["baseline"], row["unit"])} | '
                     f'{display(row["finetuned"], row["unit"])} | '
                     f'{delta(row["change"], row["unit"])} |')
    lines += ['', 'The per-pair predictions and complete summaries are in the '
              '`before/` and `after/` directories.']
    (output_dir / 'comparison.md').write_text('\n'.join(lines) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data_root', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path,
                        help='Released region_generation_epoch60.pth, never a fine-tuned checkpoint.')
    parser.add_argument('--output_dir', required=True, type=Path)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--seed', type=int, default=2023)
    parser.add_argument('--opt', default='configs/region_gen.yml')
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error('epochs and batch size must be positive')
    if not args.checkpoint.is_file():
        parser.error(f'Released checkpoint not found: {args.checkpoint}')
    for part in ('train_images', 'test_images', 'mask',
                 'mask_ann/train_ann_file.jsonl', 'mask_ann/test_ann_file.jsonl'):
        if not (args.data_root / part).exists():
            parser.error(f'Dataset part not found: {args.data_root / part}')

    before_dir = args.output_dir / 'before'
    after_dir = args.output_dir / 'after'
    train_dir = args.output_dir / 'training'
    test_args = ['--ann_file', args.data_root / 'mask_ann/test_ann_file.jsonl',
                 '--image_dir', args.data_root / 'test_images',
                 '--mask_dir', args.data_root / 'mask',
                 '--variant_names', VARIANT, '--batch_size', args.batch_size,
                 '--opt', args.opt]

    print('STEP 1/3: released checkpoint, before any fine-tuning', flush=True)
    run([sys.executable, EVALUATOR, *test_args, '--erlm_model_path', args.checkpoint,
         '--output_dir', before_dir])
    print('STEP 2/3: train boundary refiner', flush=True)
    run([sys.executable, TRAINER, '--data_root', args.data_root,
         '--checkpoint', args.checkpoint, '--variant', 'boundary',
         '--output_dir', train_dir, '--epochs', args.epochs,
         '--batch_size', args.batch_size, '--num_workers', args.num_workers,
         '--seed', args.seed, '--text_mode', 'original', '--opt', args.opt])
    boundary_dir = train_dir / 'boundary'
    best_path = boundary_dir / 'best.pth'
    if not best_path.is_file():
        raise FileNotFoundError(f'Training did not produce {best_path}')
    print('STEP 3/3: selected boundary checkpoint, same test data', flush=True)
    run([sys.executable, EVALUATOR, *test_args, '--erlm_model_path', best_path,
         '--output_dir', after_dir, '--boundary_refinement'])

    before = json.loads((before_dir / SUMMARY_NAME).read_text())
    after = json.loads((after_dir / SUMMARY_NAME).read_text())
    best = json.loads((boundary_dir / 'best_metrics.json').read_text())
    make_report(before, after, best, args.output_dir)
    print(f'Report: {args.output_dir / "comparison.md"}', flush=True)


if __name__ == '__main__':
    main()
