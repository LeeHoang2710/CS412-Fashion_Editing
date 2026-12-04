# ERLM experiments on Google Colab

For the current single-weakness experiment, see
[bag-refinement-colab.md](bag-refinement-colab.md). It freezes the released ERLM
and trains a bag-only head to reduce mask spill.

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

## Earlier lightweight boundary experiment

The `boundary` variant below is an earlier, smaller experiment. It is separate
from `q3_full` and the bag-only method. The shared Colab setup on this page
applies to all three variants.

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

Compare these two runs on the same image-level validation split:

| Variant | Model and training change |
| --- | --- |
| `baseline` | Original model, fine-tuned with cross-entropy on the full training split |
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

## Train the boundary refiner

If an earlier `loss` or `multiscale` run is still running, stop that old cell.
Rerun the authenticated Git cell above to pull the latest `Hoang` code before
starting `boundary`. The old checkpoints remain on Drive, but they are not part
of this focused Q3 comparison.

If the previous five-epoch `baseline` run has finished, keep its `best.pth` as
the fine-tuned control. The new direction needs only the `boundary` run. For a
quick pilot on 25% of training images:

```python
!python train-erlm-colab.py --data_root {DATA} --checkpoint {CKPT} \
    --variant boundary --output_dir {OUT}/pilot \
    --train_fraction 0.25 --epochs 3 --batch_size 2
```

For the final run, use all weak-category pairs and an equal number of ordinary
pairs from the training split:

```python
!python train-erlm-colab.py --data_root {DATA} --checkpoint {CKPT} \
    --variant boundary --output_dir {OUT}/full \
    --epochs 5 --batch_size 2
```

Each run writes `split.json`, `history.json`, `best_metrics.json`, and `best.pth`.
The training command shows `tqdm` progress bars for batches and validation,
with recent loss values in the training bar.
Compare `small_iou`, the individual `weak_category_iou` values, `category_iou`,
and `pair_iou` in validation. Then evaluate
the selected baseline and boundary checkpoints once on the unchanged official
test set:

```python
for variant in ('baseline', 'boundary'):
    extra = '--boundary_refinement' if variant == 'boundary' else ''
    !python experiments/evaluate_prompt_robustness.py \
        --ann_file {DATA}/mask_ann/test_ann_file.jsonl \
        --image_dir {DATA}/test_images --mask_dir {DATA}/mask \
        --erlm_model_path {OUT}/full/{variant}/best.pth \
        --output_dir {OUT}/test/{variant} --batch_size 4 {extra}
```

The evaluator reports pair IoU, category-mean IoU, the average of the four
weak categories, a three-pixel boundary IoU, and prompt variants. Inspect
accessory crops as well: a numerical gain should correspond to visibly better
masks. Stage II can then be run with the selected ERLM mask without retraining
the diffusion model.
For the improved `boundary` checkpoint, pass `--erlm_boundary_refinement` to
`pipeline.py` when generating edited images.
