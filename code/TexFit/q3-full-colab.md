# Full Q3 ERLM experiment on Google Colab

This documents the earlier full-Q3 experiment. The reported target-only run
reduced weak-category IoU and boundary IoU relative to the released ERLM.
For the current focused experiment on small and thin object boundaries, see
[erlm-colab.md](erlm-colab.md). Keep the Q3 commands here for reproducibility;
do not treat the tested target-only checkpoint as an improvement.

This is a separate implementation of **Q3 Edges** from the ERLM improvement
proposal. It implements all three required modules and keeps Stage II frozen:

| Module | Implemented behavior |
| --- | --- |
| C1 multi-scale head | Project Dec1-Dec4 to 64 channels, upsample and sum them; predict a mask correction. Auxiliary heads on Dec2, Dec3, Dec4 have CE weights 0.4, 0.2, 0.1. |
| C2 PointRend | Coarse C1 prediction at 1/4 resolution; train a point MLP on 2,048 points, choosing 75% from uncertain/contour candidates among 3x oversampled candidates. The MLP reads coarse logit, Dec1 feature, RGB, and text. At inference it refines 1/4 -> 1/2 -> full resolution using 2,048 most uncertain points at each step. |
| C3 boundary branch | Predict a three-pixel contour from Dec1, concatenate its features into the mask head, and use its prediction to guide point sampling. Train with Lovasz mask loss, contour BCE + Dice, point loss, and the C1 auxiliary losses. |

The official ERLM encoder and FCN weights are loaded from
`region_generation_epoch60.pth`. New correction layers start at zero, so the
untrained Q3 model reproduces the original mask. The encoder, FCN head, and new
Q3 modules are fine-tuned together. The optional third PointRend step to
512x1024 mentioned in the proposal is not enabled; the standard two steps end
at ERLM's 256x512 mask resolution.

The implemented loss is `CE + 0.2 Lovasz + 0.2 (edge BCE + edge Dice) +
1.0 point CE + 0.4/0.2/0.1 auxiliary CE`, plus `0.4` CE on the 1/4 coarse
prediction. The new Q3 layers use 10x the base learning rate, while the
released encoder and FCN use the control learning rate.

## Set up Colab

Follow [erlm-colab.md](erlm-colab.md) to authenticate and pull branch `Hoang`,
install dependencies, mount Drive, unzip `DFMM-Spotlight.zip`, and set `DATA`,
`CKPT`, and `OUT`. Run commands from `/content/CS412-Fashion_Editing/code/TexFit`.

The current focused `boundary` variant is a lightweight adaptation. This
earlier proposal-faithful implementation uses `q3_full` and the full training
split. It uses the same image-level validation split as `baseline`. Start with batch size 1
because C1's full-resolution feature fusion adds GPU memory use.

### Train only the target categories

For a shorter focused run, rerun the authenticated Git pull cell in
[erlm-colab.md](erlm-colab.md), then use `--target_only`. This selects only
`belt`, `bag`, `glasses`, and `sunglasses` training pairs after the image-level
split. Validation still covers every category, so check both `small_iou` and
`category_iou` before preferring this checkpoint. The flag is available only
with `--variant q3_full` and does not alter the Q3 model or losses.
With the default split of the local DFMM-Spotlight annotations, this selects
1,971 training pairs (492 batches at size 4). Only 14 of those pairs are
`glasses`, so that category's result will be especially uncertain.

```python
%cd /content/CS412-Fashion_Editing/code/TexFit
!python train-erlm-colab.py --data_root {DATA} --checkpoint {CKPT} \
    --variant q3_full --target_only --output_dir {OUT}/target-only \
    --epochs 1 --batch_size 4
```

This starts from the checkpoint in `CKPT` and saves its best validation model
under `{OUT}/target-only/q3_full/best.pth`. The separate output directory keeps
the previous full-data run intact. If batch size 4 runs out of GPU memory,
repeat with `--batch_size 1` or `2`.

First run a short memory and loss smoke test on 10% of training images:

```python
%cd /content/CS412-Fashion_Editing/code/TexFit
!python train-erlm-colab.py --data_root {DATA} --checkpoint {CKPT} \
    --variant q3_full --output_dir {OUT}/pilot-q3 \
    --train_fraction 0.1 --epochs 1 --batch_size 1
```

Then run the full comparison model:

```python
!python train-erlm-colab.py --data_root {DATA} --checkpoint {CKPT} \
    --variant q3_full --output_dir {OUT}/full --epochs 5 --batch_size 1
```

This writes `best.pth`, `best_metrics.json`, `history.json`, and `split.json`
under `{OUT}/full/q3_full/`. The checkpoint is selected by validation
small-category IoU; `pair_iou`, `category_iou`, and individual weak-category
IoUs are also recorded. A previous `baseline` run can be kept as a control.

Evaluate the selected Q3 checkpoint on the unchanged official test split:

```python
!python experiments/evaluate_prompt_robustness.py \
    --ann_file {DATA}/mask_ann/test_ann_file.jsonl \
    --image_dir {DATA}/test_images --mask_dir {DATA}/mask \
    --erlm_model_path {OUT}/full/q3_full/best.pth \
    --output_dir {OUT}/test/q3_full --batch_size 1 --q3_full
```

Report pair IoU, category-mean IoU, belt/bag/glasses/sunglasses IoU,
three-pixel Boundary IoU, parameters, and latency alongside the baseline.
Use `--erlm_q3_full` with `pipeline.py` if generating Stage II edited images.
