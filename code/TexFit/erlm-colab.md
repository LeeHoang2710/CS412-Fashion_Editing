# ERLM small-object experiment on Google Colab

This experiment focuses on one Q3 model change: a multi-scale residual mask
head. It starts from the released ERLM epoch-60 checkpoint and compares two
runs on the same image-level validation split:

| Variant | Model and training change |
| --- | --- |
| `baseline` | Original model, fine-tuned with cross-entropy |
| `multiscale` | Same fine-tuning plus a small residual head using three UNet decoder scales |

The residual head's output layer is initialized to zero, so `multiscale` begins
with exactly the released checkpoint's predictions. Both runs use the same
training text, cross-entropy loss, sampling, seed, and schedule; the added head
is the only intended difference. Both runs select `best.pth`
by validation category-mean IoU. The official test annotations are not used for
checkpoint selection.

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

## Quick pilot, then full runs

Run each variant with the **same** seed, split, epochs, and training fraction.
For a quick pilot, run on 25% of training images for 3 epochs:

```python
for variant in ('baseline', 'multiscale'):
    !python train-erlm-colab.py --data_root {DATA} --checkpoint {CKPT} \
        --variant {variant} --output_dir {OUT}/pilot \
        --train_fraction 0.25 --epochs 3 --batch_size 2
```

For the final comparison, repeat on the full training split. A smaller batch
size can be used if the runtime runs out of GPU memory; keep it the same for
all variants in that comparison.

```python
for variant in ('baseline', 'multiscale'):
    !python train-erlm-colab.py --data_root {DATA} --checkpoint {CKPT} \
        --variant {variant} --output_dir {OUT}/full \
        --epochs 5 --batch_size 2
```

If the previous five-epoch `baseline` run has already finished, keep its
`best.pth` and run only `multiscale` with the same paths, seed, training
fraction, batch size, and five epochs. Ignore the old `loss` variant: it changes
the training objective and sampling, which would confound this one-change
comparison.

Each run writes `split.json`, `history.json`, `best_metrics.json`, and `best.pth`.
The training command shows `tqdm` progress bars for batches and validation,
with recent loss values in the training bar.
Compare `category_iou` and `small_iou` in the validation metrics, then evaluate
the selected checkpoints once on the unchanged official test set:

```python
for variant in ('baseline', 'multiscale'):
    extra = '--multiscale' if variant == 'multiscale' else ''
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
For the improved `multiscale` checkpoint, pass `--erlm_multiscale` to
`pipeline.py` when generating edited images.
