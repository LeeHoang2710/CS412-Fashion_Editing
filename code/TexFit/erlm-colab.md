# ERLM experiments on Google Colab

## Current direction: small and thin object boundaries (`boundary`)

The general ERLM weakness is localization of small, thin regions and their
contours across garment types. Use the lightweight `boundary` variant below as
the next controlled experiment. It freezes the released ERLM and trains only
a small correction and contour head. Training uses belt, bag, glasses, and
sunglasses pairs plus an equal number of ordinary garments, rather than all
20,317 training pairs. This tests one weakness while retaining examples of
other garments. Stage II remains fixed.

The target-only full-Q3 run lowered small-category and boundary IoU in the
reported test comparison. Treat it as a negative experiment, not as an
improvement claim. The `boundary` variant is a different, smaller hypothesis;
its benefit still needs to be measured against the released ERLM and the
ordinary fine-tuning control.

## Earlier full Q3 edges experiment (`q3_full`)

This earlier ERLM experiment implements all three core Q3 modules from the
proposal. It loads the released ERLM checkpoint and fine-tunes Stage I; the
TexFit diffusion model in Stage II stays fixed.

1. **C1, multi-scale head:** combine Dec1-Dec4 features for the mask and add
   deep supervision to Dec2-Dec4. This gives the mask both fine detail and
   wider garment context.
2. **C2, PointRend:** start from a 1/4-resolution mask and re-predict 2,048
   uncertain points at each of two upsampling steps. The point MLP reads the
   coarse mask, Dec1 feature, RGB, and prompt embedding.
3. **C3, boundary branch:** predict a three-pixel garment contour, feed its
   features into the mask head, use its prediction when sampling training
   points, and train with Lovasz, contour BCE + Dice, point, and auxiliary
   losses. This explicitly targets edges and thin items.

Use `--variant q3_full` in Colab. Follow [q3-full-colab.md](q3-full-colab.md)
for the exact pilot, training, and evaluation commands. The optional native
512x1024 PointRend step is not enabled.

## Lightweight boundary method

The `boundary` variant is separate from `q3_full`. The shared Colab setup on
this page applies to both variants.

This experiment focuses on one Q3 direction: an explicit boundary refiner.
The released ERLM encoder and classifier are frozen. A small new head reads
their mask prediction, final decoder features, and RGB; it predicts a mask
correction and a garment contour. Its mask correction starts at zero, so the
initial prediction is exactly the released checkpoint's prediction.

Only the new head is trained. The training set uses every belt, bag, glasses,
and sunglasses pair (about 2,062 before the validation split) plus an equal
number of ordinary garment pairs. This cuts the number of training batches
and directs learning toward the weak categories. The loss is cross-entropy
plus Dice for the mask and a weighted contour loss for the boundary branch.
The refiner has 29,251 trainable parameters; the frozen ERLM encoder and
classifier have about 38.1 million parameters. Their forward pass is still
needed, but their backward pass is skipped.
This is an adaptation of Q3's boundary-branch idea, not PointRend.

An optional fine-tuning control is different from the before-training
baseline. For a true before/after comparison, evaluate the **released ERLM
checkpoint before training** and the selected boundary checkpoint on the same
official test annotations:

| Variant | Model and training change |
| --- | --- |
| `baseline` control | Original model, fine-tuned with cross-entropy on the full training split; this is not the before-training result |
| `boundary` | Frozen original model plus the targeted boundary refiner |

The `baseline` control selects `best.pth` by validation category-mean IoU; the
`boundary` run selects it by validation small-category IoU. Both also report
overall IoU so a small-object gain can be checked against general regression.
The official test annotations are not used for checkpoint selection.

## Prepare Colab

The dataset on this Mac is at
`/Users/builehoang/Documents/TexFit-PreciseFit/data/DFMM-Spotlight/DFMM-Spotlight`.
That inner `DFMM-Spotlight` folder directly contains `train_images/`,
`test_images/`, `mask/`, and `mask_ann/`. The released ERLM checkpoint is at
`/Users/builehoang/Documents/TexFit-PreciseFit/code/TexFit/checkpoints/region_generation_epoch60.pth`.

Use a GPU runtime. This repository is private, so a plain `git clone` in
Colab fails with `could not read Username`. Create a new GitHub PAT with
read access to the repository, then run this cell. It asks for the token
through a hidden prompt and keeps the Git remote URL free of credentials.
It clones `Hoang` once or pulls from `Hoang` when the checkout already exists:

```python
import os
import subprocess
import tempfile
from getpass import getpass
from pathlib import Path

repo = Path('/content/CS412-Fashion_Editing')
pat = getpass('GitHub PAT (input hidden): ')
with tempfile.TemporaryDirectory() as temp_dir:
    askpass = Path(temp_dir) / 'askpass.sh'
    askpass.write_text(
        '#!/bin/sh\n'
        'case "$1" in\n'
        '  *Username*) printf "%s" "LeeHoang2710" ;;\n'
        '  *) printf "%s" "$TEXFIT_GITHUB_PAT" ;;\n'
        'esac\n'
    )
    askpass.chmod(0o700)
    git_env = os.environ.copy()
    git_env.update(GIT_ASKPASS=str(askpass), GIT_TERMINAL_PROMPT='0',
                   TEXFIT_GITHUB_PAT=pat)
    if (repo / '.git').is_dir():
        current_branch = subprocess.check_output(
            ['git', '-C', str(repo), 'branch', '--show-current'], text=True
        ).strip()
        if current_branch != 'Hoang':
            raise RuntimeError(f'Existing checkout is on {current_branch}, not Hoang')
        command = ['git', '-C', str(repo), 'pull', '--ff-only', 'origin', 'Hoang']
    else:
        command = ['git', 'clone', '--branch', 'Hoang', '--single-branch',
                   'https://github.com/LeeHoang2710/CS412-Fashion_Editing.git',
                   str(repo)]
    subprocess.run(command, env=git_env, check=True)
del pat, git_env
```

Do not paste a PAT into notebook source or a clone URL. Revoke the PAT that was
previously posted in chat; use a replacement for this prompt.
The `data/` and `checkpoints/` directories are intentionally Git-ignored, so
upload `DFMM-Spotlight.zip` to `MyDrive/DFMM-Spotlight.zip` and upload
`region_generation_epoch60.pth` to `MyDrive/region_generation_epoch60.pth`
separately.

From the `code/TexFit` directory, install the Stage I dependencies if the
runtime does not already contain them:

```python
%cd /content/CS412-Fashion_Editing/code/TexFit
!pip install -q mmcv-lite==2.2.0 mmengine==0.10.7 jsonlines opencv-python-headless ftfy regex tqdm
!pip install -q git+https://github.com/openai/CLIP.git
```

Mount Drive and unzip the dataset onto Colab's local disk for training. The
archive has a top-level `DFMM-Spotlight/` folder, so `DATA` will directly
contain `train_images/`, `test_images/`, `mask/`, and `mask_ann/`:

```python
from google.colab import drive
drive.mount('/content/drive')
!mkdir -p /content/data
!unzip -nq /content/drive/MyDrive/DFMM-Spotlight.zip -d /content/data
DATA = '/content/data/DFMM-Spotlight'
CKPT = '/content/drive/MyDrive/region_generation_epoch60.pth'
OUT = '/content/drive/MyDrive/erlm_runs'
!ls {DATA}/mask_ann/train_ann_file.jsonl {DATA}/mask_ann/test_ann_file.jsonl
from pathlib import Path
assert Path(CKPT).is_file(), f'Checkpoint missing: {CKPT}. Upload it or change CKPT.'
```

If the checkpoint is already in Drive but the assertion fails, locate it and
set `CKPT` to the printed path before training:

```python
!find /content/drive/MyDrive -maxdepth 4 -name 'region_generation_epoch60.pth' -print
```

## Before/after boundary experiment

Rerun the authenticated Git cell above to pull branch `Hoang`. `CKPT` must
point to the **released** `region_generation_epoch60.pth`, not a fine-tuned
checkpoint. This one command first evaluates that checkpoint without training,
then trains the boundary refiner for 3 epochs with batch size 4, then evaluates
the selected checkpoint on the **same official test set**:

```python
%cd /content/CS412-Fashion_Editing/code/TexFit
!python experiments/run_boundary_comparison.py \
    --data_root {DATA} --checkpoint {CKPT} \
    --output_dir {OUT}/boundary-comparison --epochs 3 --batch_size 4
```

The comparison table is in
`{OUT}/boundary-comparison/comparison.md`; the complete machine-readable
results are in `comparison.json`. `before/` and `after/` contain the individual
test-pair predictions and full summaries. The training folder contains
`boundary/best.pth`, `split.json`, `history.json`, and `best_metrics.json`.
Validation chooses `best.pth` by small-category IoU; the official test set is
only used for the before/after report. The table includes pair IoU, boundary
IoU, mean IoU across all categories and weak categories, plus each category's
IoU and boundary IoU. For a quick look in Colab:

```python
!cat {OUT}/boundary-comparison/comparison.md
```

## Three-epoch ERLM fine-tuning control

To check whether training for three epochs explains the change, fine-tune the
original ERLM **without** the boundary head on the same selected pairs as the
boundary run. Use the same `DATA`, released `CKPT`, seed, text mode, batch size,
and validation split. The `--matched_boundary_subset` option selects the same
weak-category pairs and ordinary replay pairs:

```python
%cd /content/CS412-Fashion_Editing/code/TexFit
!python train-erlm-colab.py --data_root {DATA} --checkpoint {CKPT} \
    --variant baseline --matched_boundary_subset \
    --output_dir {OUT}/baseline-matched --epochs 3 --batch_size 4 \
    --seed 2023 --text_mode original
```

After the third epoch, the exact three-epoch checkpoint is
`{OUT}/baseline-matched/baseline/last.pth`. The separate `best.pth` may be
from an earlier epoch (epoch 2 in the previously reported run). Evaluate
`last.pth` on the same official test annotations as the boundary run:

```python
!python experiments/evaluate_prompt_robustness.py \
    --ann_file {DATA}/mask_ann/test_ann_file.jsonl \
    --image_dir {DATA}/test_images --mask_dir {DATA}/mask \
    --erlm_model_path {OUT}/baseline-matched/baseline/last.pth \
    --output_dir {OUT}/baseline-matched/test-epoch3 --variant_names exact_dataset_prompt \
    --batch_size 4
```

This is a matched-data and matched-epoch fine-tuning control. It updates the
original ERLM encoder and decoder with cross-entropy; the boundary experiment
freezes those weights and trains a new head with additional losses. Therefore,
the comparison tests the complete training methods, not the boundary head in
isolation.

For Stage II editing with the boundary checkpoint, pass
`--erlm_boundary_refinement` to `pipeline.py`.
