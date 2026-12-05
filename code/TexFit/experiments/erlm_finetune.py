"""Fine-tuning loop, mask metrics and logging for ERLM.

Used by `experiments/colab-erlm-train.ipynb`. Run from `code/TexFit`.

Metrics follow `evaluate_prompt_robustness.py` (same image/mask loading, same
IoU / precision / recall rules, same category parsing), plus Dice, Boundary
IoU, category-mean IoU and small-object IoU from the improvement proposal.
"""

import csv
import json
import logging
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import clip
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from dataset.dfmm_spotlight import DFMMSpotlight
from evaluate_prompt_robustness import category_from_text, prompt_variants

SMALL_CATEGORIES = ('belt', 'bag', 'glasses', 'sunglasses')
METRIC_KEYS = ('iou', 'precision', 'recall', 'dice', 'boundary_iou')


# --------------------------------------------------------------------------
# Reproducibility, data
# --------------------------------------------------------------------------

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def split_by_image(dataset, val_fraction, seed):
    """Hold out a fraction of the training *images* (all their pairs)."""
    images = sorted(set(dataset._image_fnames))
    random.Random(seed).shuffle(images)
    val_images = set(images[:round(len(images) * val_fraction)])
    train_idx, val_idx = [], []
    for i, fname in enumerate(dataset._image_fnames):
        (val_idx if fname in val_images else train_idx).append(i)
    return train_idx, val_idx


def build_loaders(opt, val_fraction=0.05, seed=2023, eval_batch_size=16,
                  max_train_pairs=None, max_val_pairs=None):
    """Train / validation (held-out train images) / test loaders.

    Training text follows `opt['own_text_prob']`; validation and test always
    use each pair's own sentence, as the evaluation script does.
    """
    common = dict(mask_dir=opt['mask_dir'], downsample_factor=2)
    train_full = DFMMSpotlight(
        img_dir=opt['train_img_dir'], ann_file=opt['train_ann_file'],
        own_text_prob=opt['own_text_prob'] or 0.0, **common)
    val_full = DFMMSpotlight(
        img_dir=opt['train_img_dir'], ann_file=opt['train_ann_file'],
        own_text_prob=1.0, **common)
    test_set = DFMMSpotlight(
        img_dir=opt['test_img_dir'], ann_file=opt['test_ann_file'],
        own_text_prob=1.0, **common)

    train_idx, val_idx = split_by_image(train_full, val_fraction, seed)
    if max_train_pairs:
        train_idx = random.Random(seed).sample(
            train_idx, min(max_train_pairs, len(train_idx)))
    if max_val_pairs:
        val_idx = val_idx[:max_val_pairs]
    train_set = Subset(train_full, train_idx)
    val_set = Subset(val_full, val_idx)

    workers = opt['num_workers'] or 2
    loaders = {
        'train': DataLoader(train_set, batch_size=opt['batch_size'],
                            shuffle=True, num_workers=workers, drop_last=True,
                            pin_memory=True, persistent_workers=workers > 0),
        'val': DataLoader(val_set, batch_size=eval_batch_size, shuffle=False,
                          num_workers=workers, pin_memory=True),
        'test': DataLoader(test_set, batch_size=eval_batch_size,
                           shuffle=False, num_workers=workers,
                           pin_memory=True),
    }
    return loaders


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def _erode(mask, radius):
    """Binary erosion of a (B, H, W) float mask with a square kernel."""
    inverted = 1 - mask[:, None]
    # max_pool pads with -inf, so pixels outside the image never erode.
    return 1 - F.max_pool2d(inverted, 2 * radius + 1, stride=1,
                            padding=radius)[:, 0]


def mask_metrics(pred, gt, boundary_px=3):
    """Per-sample metrics for boolean (B, H, W) masks; returns dict of (B,).

    IoU / precision / recall use the same empty-mask rules as
    `evaluate_prompt_robustness.scores`. Boundary IoU is Cheng et al. 2021:
    IoU of the mask pixels within `boundary_px` of each contour.
    """
    p, g = pred.float(), gt.float()
    dims = (1, 2)
    inter = (p * g).sum(dims)
    p_sum, g_sum = p.sum(dims), g.sum(dims)
    union = p_sum + g_sum - inter
    one, zero = torch.ones_like(inter), torch.zeros_like(inter)

    p_band = p - _erode(p, boundary_px)
    g_band = g - _erode(g, boundary_px)
    b_inter = (p_band * g_band).sum(dims)
    b_union = p_band.sum(dims) + g_band.sum(dims) - b_inter

    return {
        'iou': torch.where(union > 0, inter / union.clamp(min=1), one),
        'precision': torch.where(p_sum > 0, inter / p_sum.clamp(min=1), zero),
        'recall': torch.where(g_sum > 0, inter / g_sum.clamp(min=1), zero),
        'dice': torch.where(p_sum + g_sum > 0,
                            2 * inter / (p_sum + g_sum).clamp(min=1), one),
        'boundary_iou': torch.where(b_union > 0,
                                    b_inter / b_union.clamp(min=1), one),
        'pred_area_fraction': p.mean(dims),
        'gt_area_fraction': g.mean(dims),
    }


@torch.no_grad()
def predict(model, image, texts):
    """Logits (B, 2, H, W) for an image batch and a list of prompts."""
    tokens = clip.tokenize(texts, truncate=True).to(model.device)
    text_embedding = model.clip.encode_text(tokens)
    return model.decoder(model.encoder(image, text_embedding))


@torch.no_grad()
def evaluate(model, loader, variant='exact_dataset_prompt', boundary_px=3,
             max_batches=None, desc='eval'):
    """Evaluate in fp32; returns (per-pair records, mean cross-entropy)."""
    from tqdm.auto import tqdm

    was_training = model.encoder.training
    model.encoder.eval()
    model.decoder.eval()
    records, loss_sum, count = [], 0.0, 0
    total = len(loader) if max_batches is None else min(max_batches,
                                                        len(loader))
    for b, data in enumerate(tqdm(loader, total=total, desc=desc,
                                  leave=False)):
        if max_batches is not None and b >= max_batches:
            break
        image = data['image'].to(model.device)
        mask = data['mask'].to(model.device)
        own_texts = list(data['text'])
        categories = [category_from_text(t) for t in own_texts]
        texts = [prompt_variants(t, c)[variant] if c else t
                 for t, c in zip(own_texts, categories)]

        logits = predict(model, image, texts)
        loss_sum += F.cross_entropy(logits.float(), mask,
                                    reduction='mean').item() * image.size(0)
        count += image.size(0)

        metrics = mask_metrics(logits.argmax(dim=1) > 0, mask > 0,
                               boundary_px)
        metrics = {k: v.cpu().tolist() for k, v in metrics.items()}
        for i in range(image.size(0)):
            records.append({
                'image': data['img_name'][i],
                'mask': data['mask_name'][i],
                'category': categories[i],
                'prompt': texts[i],
                'variant': variant,
                **{k: metrics[k][i] for k in metrics},
            })
    if was_training:
        model.encoder.train()
        model.decoder.train()
    return records, loss_sum / max(count, 1)


def summarize(records):
    """Overall pair means plus category-level aggregates.

    Rows without a recognised category are skipped, as in the eval script.
    """
    rows = [r for r in records if r['category']]
    by_category = defaultdict(list)
    for r in rows:
        by_category[r['category']].append(r)

    def mean_of(items, key):
        return float(np.mean([item[key] for item in items])) if items else \
            float('nan')

    per_category = {
        cat: {**{k: mean_of(items, k) for k in METRIC_KEYS},
              'n': len(items)}
        for cat, items in sorted(by_category.items())
    }
    overall = {k: mean_of(rows, k) for k in METRIC_KEYS}
    overall['cat_miou'] = float(np.mean(
        [v['iou'] for v in per_category.values()]))
    small = [per_category[c]['iou'] for c in SMALL_CATEGORIES
             if c in per_category]
    overall['small_iou'] = float(np.mean(small)) if small else float('nan')
    overall['n_pairs'] = len(rows)
    return overall, per_category


# --------------------------------------------------------------------------
# Logging and checkpoints
# --------------------------------------------------------------------------

def setup_logger(run_dir):
    logger = logging.getLogger('erlm-ft')
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in list(logger.handlers):  # re-running a notebook cell
        logger.removeHandler(handler)
        handler.close()
    fmt = logging.Formatter('%(asctime)s %(message)s', '%H:%M:%S')
    for handler in (logging.StreamHandler(sys.stdout),
                    logging.FileHandler(Path(run_dir) / 'train.log')):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger


def _append_csv(path, row):
    path = Path(path)
    new_file = not path.exists()
    with path.open('a', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def _drop_rows_after(path, last_epoch):
    """On resume, remove log rows written after the last saved epoch."""
    path = Path(path)
    if not path.exists():
        return
    with path.open(newline='') as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        rows = [r for r in reader if int(r['epoch']) <= last_epoch]
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _make_tb_writer(run_dir):
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        return None
    return SummaryWriter(log_dir=str(Path(run_dir) / 'tb'))


def save_state(model, path, epoch, best, history):
    torch.save({
        'encoder': model.encoder.state_dict(),
        'decoder': model.decoder.state_dict(),
        'optimizer': model.optimizer.state_dict(),
        'scaler': model.scaler.state_dict(),
        'epoch': epoch,
        'best': best,
        'history': history,
    }, path)


def load_state(model, path):
    state = torch.load(path, map_location=model.device)
    model.encoder.load_state_dict(state['encoder'])
    model.decoder.load_state_dict(state['decoder'])
    model.optimizer.load_state_dict(state['optimizer'])
    model.scaler.load_state_dict(state['scaler'])
    return state


def format_metrics(m):
    return (f"IoU {m['iou']:.4f} | cat mIoU {m['cat_miou']:.4f} | "
            f"small {m['small_iou']:.4f} | bIoU {m['boundary_iou']:.4f} | "
            f"P {m['precision']:.4f} R {m['recall']:.4f} "
            f"Dice {m['dice']:.4f}")


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------

def train(model, loaders, run_dir, num_epochs, select_metric='iou',
          log_every=50, max_steps_per_epoch=None, val_max_batches=None,
          resume=True):
    """Fine-tune with per-step and per-epoch logging.

    Files written to `run_dir`:
      train.log          console log
      steps.csv          loss, grad norm, lr, speed every `log_every` steps
      epochs.csv         validation metrics per epoch (epoch 0 = start point)
      val-per-category/  per-category validation metrics per epoch (json)
      tb/                TensorBoard events
      best.pth           best epoch by `select_metric` (eval-script format)
      last-state.pth     weights + optimizer, for resuming after a disconnect
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / 'val-per-category').mkdir(exist_ok=True)
    logger = setup_logger(run_dir)
    tb = _make_tb_writer(run_dir)
    state_path = run_dir / 'last-state.pth'

    history, best, start_epoch = [], {'epoch': None, 'value': -1.0}, 1
    if resume and state_path.exists():
        state = load_state(model, state_path)
        history, best = state['history'], state['best']
        start_epoch = state['epoch'] + 1
        for name in ('steps.csv', 'epochs.csv'):
            _drop_rows_after(run_dir / name, state['epoch'])
        logger.info(f'Resumed from {state_path} (epoch {state["epoch"]}).')
    else:
        # Fresh start: drop logs of an earlier attempt that never saved.
        for name in ('steps.csv', 'epochs.csv'):
            (run_dir / name).unlink(missing_ok=True)

    def run_validation(epoch, train_loss):
        records, val_loss = evaluate(model, loaders['val'],
                                     max_batches=val_max_batches,
                                     desc=f'val e{epoch}')
        overall, per_category = summarize(records)
        row = {'epoch': epoch, 'train_loss': train_loss,
               'val_loss': val_loss, **overall,
               'lr': model.optimizer.param_groups[0]['lr']}
        history.append(row)
        _append_csv(run_dir / 'epochs.csv', row)
        (run_dir / 'val-per-category' / f'epoch-{epoch:03d}.json').write_text(
            json.dumps(per_category, indent=2))
        if tb:
            for k in ('val_loss', 'cat_miou', 'small_iou', *METRIC_KEYS):
                tb.add_scalar(f'val/{k}', row[k], epoch)
            for cat, values in per_category.items():
                tb.add_scalar(f'val_category_iou/{cat}', values['iou'], epoch)
            tb.flush()
        logger.info(f'[epoch {epoch}] val loss {val_loss:.4f} | '
                    f'{format_metrics(overall)}')
        return row

    if start_epoch == 1 and not history:
        logger.info(f'Train pairs {len(loaders["train"].dataset)}, '
                    f'val pairs {len(loaders["val"].dataset)}, '
                    f'AMP {model.use_amp}, device {model.device}.')
        row = run_validation(0, float('nan'))
        best = {'epoch': 0, 'value': row[select_metric]}
        model.save_network(str(run_dir / 'best.pth'))

    from tqdm.auto import tqdm
    steps_per_epoch = len(loaders['train'])
    if max_steps_per_epoch:
        steps_per_epoch = min(steps_per_epoch, max_steps_per_epoch)

    for epoch in range(start_epoch, num_epochs + 1):
        lr = model.update_learning_rate(epoch - 1)
        model.encoder.train()
        model.decoder.train()
        losses, window, t0 = [], [], time.time()
        bar = tqdm(total=steps_per_epoch, desc=f'train e{epoch}')
        for step, data in enumerate(loaders['train'], start=1):
            if step > steps_per_epoch:
                break
            model.feed_data(data)
            model.optimize_parameters()
            loss = model.log_dict['loss_total'].item()
            if not np.isfinite(loss):
                logger.warning(f'non-finite loss at epoch {epoch} step {step}')
            losses.append(loss)
            window.append(loss)
            bar.update(1)
            bar.set_postfix(loss=f'{np.mean(window[-log_every:]):.4f}')

            if step % log_every == 0 or step == steps_per_epoch:
                global_step = (epoch - 1) * steps_per_epoch + step
                grad_norm = model.log_dict.get('grad_norm')
                row = {
                    'epoch': epoch, 'step': step, 'global_step': global_step,
                    'loss': float(np.mean(window)),
                    'grad_norm': float(grad_norm) if grad_norm is not None
                    else float('nan'),
                    'lr': lr,
                    'sec_per_step': (time.time() - t0) / len(window),
                    'amp_scale': model.scaler.get_scale() if model.use_amp
                    else 1.0,
                }
                _append_csv(run_dir / 'steps.csv', row)
                if tb:
                    tb.add_scalar('train/loss', row['loss'], global_step)
                    tb.add_scalar('train/grad_norm', row['grad_norm'],
                                  global_step)
                    tb.add_scalar('train/lr', lr, global_step)
                window, t0 = [], time.time()
        bar.close()

        train_loss = float(np.mean(losses))
        row = run_validation(epoch, train_loss)
        if row[select_metric] > best['value']:
            best = {'epoch': epoch, 'value': row[select_metric]}
            model.save_network(str(run_dir / 'best.pth'))
            logger.info(f'  new best {select_metric} = {best["value"]:.4f}')
        save_state(model, state_path, epoch, best, history)

    logger.info(f'Done. Best {select_metric} {best["value"]:.4f} '
                f'at epoch {best["epoch"]} -> {run_dir / "best.pth"}')
    if tb:
        tb.close()
    return history, best


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------

def plot_training(run_dir, baseline_val=None):
    """Loss and validation-metric curves from steps.csv and epochs.csv."""
    import matplotlib.pyplot as plt
    import pandas as pd

    run_dir = Path(run_dir)
    steps = pd.read_csv(run_dir / 'steps.csv')
    epochs = pd.read_csv(run_dir / 'epochs.csv')

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.2))
    axes[0].plot(steps['global_step'], steps['loss'], lw=1)
    axes[0].set(title='train loss (window mean)', xlabel='step',
                yscale='log')
    axes[1].plot(epochs['epoch'], epochs['val_loss'], 'o-', label='val')
    trained = epochs[epochs['epoch'] > 0]
    axes[1].plot(trained['epoch'], trained['train_loss'], 's--',
                 label='train')
    axes[1].set(title='cross-entropy per epoch', xlabel='epoch')
    axes[1].legend()
    for key in ('iou', 'cat_miou', 'small_iou', 'boundary_iou'):
        axes[2].plot(epochs['epoch'], epochs[key], 'o-', label=key)
    axes[2].set(title='validation metrics (epoch 0 = checkpoint)',
                xlabel='epoch')
    axes[2].legend()
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(run_dir / 'training-curves.png', dpi=120)
    return fig


def show_worst(model, dataset, records, k=6, category=None):
    """Image / ground truth / prediction for the k lowest-IoU pairs."""
    import matplotlib.pyplot as plt

    base = dataset.dataset if isinstance(dataset, Subset) else dataset
    indices = dataset.indices if isinstance(dataset, Subset) else \
        range(len(base))
    index_of = {base._mask_fnames[i]: pos for pos, i in enumerate(indices)}

    rows = [r for r in records if category is None or
            r['category'] == category]
    rows = sorted(rows, key=lambda r: r['iou'])[:k]
    fig, axes = plt.subplots(len(rows), 3, figsize=(7, 3.4 * len(rows)),
                             squeeze=False)
    for ax_row, r in zip(axes, rows):
        sample = dataset[index_of[r['mask']]]
        image = sample['image'][None].to(model.device)
        logits = predict(model, image, [r['prompt']])
        pred = logits.argmax(dim=1)[0].cpu().numpy()
        rgb = sample['image'].numpy().transpose(1, 2, 0).astype(np.uint8)
        ax_row[0].imshow(rgb)
        ax_row[0].set_title(f"{r['category']} IoU {r['iou']:.2f}",
                            fontsize=9)
        ax_row[1].imshow(sample['mask'].numpy(), cmap='gray')
        ax_row[1].set_title('ground truth', fontsize=9)
        ax_row[2].imshow(rgb)
        ax_row[2].imshow(np.ma.masked_where(pred == 0, pred), cmap='autumn',
                         alpha=0.5, vmin=0, vmax=1)
        ax_row[2].set_title('prediction', fontsize=9)
        for ax in ax_row:
            ax.axis('off')
        ax_row[0].text(0, -0.02, r['prompt'][:60], fontsize=7,
                       transform=ax_row[0].transAxes, va='top')
    fig.tight_layout()
    return fig
