# ERLM small-object experiment on Google Colab

This experiment changes Stage I only. It starts from the released ERLM epoch-60
checkpoint and compares three runs on the same image-level validation split:

| Variant | Model and training change |
| --- | --- |
| `baseline` | Original model, cross-entropy, ordinary sampling |
| `loss` | Original model, Dice + boundary loss, extra sampling for belt/bag/glasses/sunglasses |
| `multiscale` | `loss` plus a small residual head using three UNet decoder scales |

The residual head's output layer is initialized to zero, so `multiscale` begins
with exactly the released checkpoint's predictions. All runs select `best.pth`
by validation category-mean IoU. The official test annotations are not used for
checkpoint selection.

## Prepare Colab

Use a GPU runtime. Put a checkout of this repository in `/content/CS412-Fashion_Editing`.
The `data/` and `checkpoints/` directories are intentionally Git-ignored, so
upload the DFMM-Spotlight dataset and `region_generation_epoch60.pth` to Drive
separately. Do not put a GitHub PAT in the notebook source or a clone URL.

From the `code/TexFit` directory, install the Stage I dependencies if the
runtime does not already contain them:

```python
%cd /content/CS412-Fashion_Editing/code/TexFit
!pip install -q mmcv-lite==2.2.0 mmengine==0.10.7 jsonlines opencv-python-headless ftfy regex
!pip install -q git+https://github.com/openai/CLIP.git
```

Mount Drive and copy the dataset to Colab's local disk for training. Set `DATA`
to the directory that directly contains
`train_images/`, `test_images/`, `mask/`, and `mask_ann/`:

```python
from google.colab import drive
drive.mount('/content/drive')
!mkdir -p /content/data
!cp -a /content/drive/MyDrive/DFMM-Spotlight /content/data/
DATA = '/content/data/DFMM-Spotlight'
CKPT = '/content/drive/MyDrive/region_generation_epoch60.pth'
OUT = '/content/drive/MyDrive/erlm_runs'
```

## Quick pilot, then full runs

Run each variant with the **same** seed, split, epochs, and training fraction.
For a quick pilot, run on 25% of training images for 3 epochs:

```python
for variant in ('baseline', 'loss', 'multiscale'):
    !python train-erlm-colab.py --data_root {DATA} --checkpoint {CKPT} \
        --variant {variant} --output_dir {OUT}/pilot \
        --train_fraction 0.25 --epochs 3 --batch_size 2
```

For the final comparison, repeat on the full training split. A smaller batch
size can be used if the runtime runs out of GPU memory; keep it the same for
all variants in that comparison.

```python
for variant in ('baseline', 'loss', 'multiscale'):
    !python train-erlm-colab.py --data_root {DATA} --checkpoint {CKPT} \
        --variant {variant} --output_dir {OUT}/full \
        --epochs 8 --batch_size 2
```

Each run writes `split.json`, `history.json`, `best_metrics.json`, and `best.pth`.
Compare `category_iou` and `small_iou` in the validation metrics, then evaluate
the selected checkpoints once on the unchanged official test set:

```python
for variant in ('baseline', 'loss', 'multiscale'):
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
