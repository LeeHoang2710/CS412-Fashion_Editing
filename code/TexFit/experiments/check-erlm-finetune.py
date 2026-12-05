"""Checks for the ERLM fine-tuning changes (Dice loss, flip, fine-tune run, resume).

Run from code/TexFit:
    python experiments/check-erlm-finetune.py --data_dir ../../data/DFMM-Spotlight
"""

import argparse
import itertools
import subprocess
import sys
import tempfile
from pathlib import Path

import jsonlines
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset.dfmm_spotlight import DFMMSpotlight  # noqa: E402
from models.losses.dice_loss import dice_loss  # noqa: E402

CHECKPOINT = 'checkpoints/region_generation_epoch60.pth'


def check_dice_loss():
    target = torch.zeros(2, 8, 8, dtype=torch.long)
    target[:, 2:5, 2:5] = 1
    perfect_logits = torch.stack([(1 - target) * 20.0, target * 20.0], dim=1)
    inverted_logits = perfect_logits.flip(1)
    assert dice_loss(perfect_logits, target) < 1e-3
    assert dice_loss(inverted_logits, target) > 0.9

    logits = torch.zeros(2, 2, 8, 8, requires_grad=True)
    dice_loss(logits, target).backward()
    assert logits.grad.abs().sum() > 0

    # A small missed region costs as much as a large one (per-sample average).
    small, large = torch.zeros(1, 8, 8, dtype=torch.long), torch.zeros(1, 8, 8, dtype=torch.long)
    small[:, 0, :4] = 1
    large[:, :4, :] = 1
    background_logits = torch.stack([torch.full((1, 8, 8), 20.0), torch.zeros(1, 8, 8)], dim=1)
    assert dice_loss(background_logits, small) > 0.5
    assert dice_loss(background_logits, large) > 0.5
    print('ok  dice loss')


def check_flip(data_dir):
    kwargs = dict(mask_dir=f'{data_dir}/mask', img_dir=f'{data_dir}/train_images',
                  ann_file=f'{data_dir}/mask_ann/train_ann_file.jsonl')
    plain = DFMMSpotlight(**kwargs)[0]
    flipped = DFMMSpotlight(flip_prob=1.0, **kwargs)[0]
    assert torch.equal(flipped['image'], plain['image'].flip(2))
    assert torch.equal(flipped['mask'], plain['mask'].flip(1))
    assert not torch.equal(flipped['mask'], plain['mask'])
    assert torch.equal(DFMMSpotlight(flip_prob=0.0, **kwargs)[0]['image'], plain['image'])
    print('ok  horizontal flip moves image and mask together')


def run_tiny_training(data_dir, work_dir, num_epochs):
    """Runs train_erlm.py with resume on, on 8 pairs, and returns its output."""
    ann_file = Path(work_dir) / 'tiny_train_ann.jsonl'
    with jsonlines.open(f'{data_dir}/mask_ann/train_ann_file.jsonl') as reader:
        rows = list(itertools.islice(reader, 8))
    with jsonlines.open(ann_file, 'w') as writer:
        writer.write_all(rows)

    with open('configs/region-gen-finetune.yml') as f:
        opt = yaml.safe_load(f)
    opt.update(
        name='check-finetune', num_workers=0, num_epochs=num_epochs, print_freq=1,
        resume=True, mask_dir=f'{data_dir}/mask', train_img_dir=f'{data_dir}/train_images',
        test_img_dir=f'{data_dir}/test_images', train_ann_file=str(ann_file),
        test_ann_file=str(ann_file), experiments_root=str(Path(work_dir) / 'run'))
    config_path = Path(work_dir) / 'config.yml'
    config_path.write_text(yaml.safe_dump(opt))

    result = subprocess.run([sys.executable, 'train_erlm.py', '--opt', str(config_path)],
                            capture_output=True, text=True)
    log = result.stdout + result.stderr
    assert result.returncode == 0, log[-3000:]
    return log


def check_finetune_run(data_dir, work_dir):
    """2 epochs in an empty run folder: resume finds nothing and starts from the checkpoint."""
    log = run_tiny_training(data_dir, work_dir, num_epochs=2)
    experiments_root = Path(work_dir) / 'run'
    assert 'Loaded pretrained model' in log, log[-3000:]
    assert 'Resumed' not in log, log[-3000:]
    assert 'loss_dice' in log, log[-3000:]

    models_dir = experiments_root / 'models'
    saved = sorted(p.name for p in models_dir.glob('*.pth'))
    assert saved == ['region_generation_epoch0.pth', 'region_generation_epoch1.pth'], saved

    # The fine-tuned weights start from the checkpoint and then move away from it
    # only slightly (BatchNorm running statistics are buffers and are skipped).
    start = torch.load(CHECKPOINT, map_location='cpu')['encoder']
    tuned = torch.load(models_dir / 'region_generation_epoch1.pth', map_location='cpu')['encoder']
    assert tuned.keys() == start.keys()
    diffs = [(tuned[k].float() - start[k].float()).abs().max().item()
             for k in start if start[k].is_floating_point() and 'running_' not in k]
    assert 0 < max(diffs) < 0.1, max(diffs)
    print('ok  fine-tune run loads the checkpoint, trains with Dice and saves every epoch')


def check_resume(data_dir, work_dir):
    """Runs the same folder again with 3 epochs: it continues at epoch 2 only."""
    models_dir = Path(work_dir) / 'run' / 'models'
    before = {p.name: p.stat().st_mtime_ns for p in models_dir.glob('*.pth')}
    epoch1 = torch.load(models_dir / 'region_generation_epoch1.pth', map_location='cpu')['encoder']

    log = run_tiny_training(data_dir, work_dir, num_epochs=3)
    assert 'Resumed after epoch 1, continuing at epoch 2.' in log, log[-3000:]
    assert 'Loaded pretrained model' not in log, log[-3000:]
    assert 'epoch:  0' not in log and 'epoch:  1' not in log, log[-3000:]
    # cosine schedule at epoch 2 of 3: 1e-5 * (1 + cos(2 pi / 3)) / 2
    assert 'epoch:  2' in log and 'lr:(2.500e-06,)' in log, log[-3000:]

    saved = sorted(p.name for p in models_dir.glob('*.pth'))
    assert saved == [f'region_generation_epoch{i}.pth' for i in range(3)], saved
    assert all(models_dir.joinpath(n).stat().st_mtime_ns == t for n, t in before.items())
    state = torch.load(Path(work_dir) / 'run' / 'training-state.pth', map_location='cpu')
    assert state['epoch'] == 2 and state['optimizer']['state'], state['epoch']

    # epoch 2 trains on from the epoch-1 weights, not from the official checkpoint
    epoch2 = torch.load(models_dir / 'region_generation_epoch2.pth', map_location='cpu')['encoder']
    diffs = [(epoch2[k].float() - epoch1[k].float()).abs().max().item()
             for k in epoch1 if epoch1[k].is_floating_point() and 'running_' not in k]
    assert 0 < max(diffs) < 0.01, max(diffs)

    # the log file keeps the first run's lines and appends the resumed run
    log_file = (Path(work_dir) / 'run' / 'train_check-finetune.log').read_text()
    assert 'Loaded pretrained model' in log_file and 'Resumed after epoch 1' in log_file
    print('ok  resume continues after the last saved epoch with its weights, optimizer and lr')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default='../../data/DFMM-Spotlight')
    args = parser.parse_args()

    check_dice_loss()
    check_flip(args.data_dir)
    with tempfile.TemporaryDirectory() as work_dir:
        check_finetune_run(args.data_dir, work_dir)
        check_resume(args.data_dir, work_dir)
    print('all checks passed')


if __name__ == '__main__':
    main()
