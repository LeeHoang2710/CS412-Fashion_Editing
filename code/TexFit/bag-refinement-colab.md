# Focused bag-mask correction on Google Colab

This experiment addresses one TexFit weakness: ERLM bag masks can spill onto
nearby clothing or arms. It starts from the released ERLM checkpoint, freezes
its encoder and FCN head, and trains only the small residual mask and contour
head. The head receives the image, final decoder features, and original mask
logits. Its mask correction starts at zero. Training uses only `bag` annotation
pairs; the original ERLM still predicts every other category without a
correction. Stage II is unchanged.

The loss combines mask cross-entropy, mask Dice, contour supervision, and an
extra penalty on background pixels that the original ERLM incorrectly labels
as bag. This directly targets spill. It does not guarantee an improvement;
check bag IoU, precision, recall, and boundary IoU on held-out images. With
the default split, there are 1,018 training bag pairs and 42 validation bag
pairs. Per-epoch validation uses only those bag pairs for a short run. The
final test evaluation checks all categories for regressions.

## Run

Follow the authenticated Git clone/pull and data setup in
[erlm-colab.md](erlm-colab.md). Rerun its Git cell to pull branch `Hoang` before
using this new variant. Keep the released checkpoint in `CKPT`.

```python
%cd /content/CS412-Fashion_Editing/code/TexFit
!python train-erlm-colab.py --data_root {DATA} --checkpoint {CKPT} \
    --variant bag_refinement --output_dir {OUT}/bag-focus \
    --epochs 1 --batch_size 4 --text_mode original
```

The run saves `{OUT}/bag-focus/bag_refinement/best.pth` after validation,
selected by validation bag IoU. It also saves `best_metrics.json`,
`history.json`, and `split.json`. It does not overwrite a Q3 checkpoint.

Evaluate the released checkpoint and this model on the same official test
annotations and exact dataset prompts:

```python
!python experiments/evaluate_prompt_robustness.py \
    --ann_file {DATA}/mask_ann/test_ann_file.jsonl \
    --image_dir {DATA}/test_images --mask_dir {DATA}/mask \
    --erlm_model_path {CKPT} --output_dir {OUT}/test/released-bag \
    --variant_names exact_dataset_prompt --batch_size 4

!python experiments/evaluate_prompt_robustness.py \
    --ann_file {DATA}/mask_ann/test_ann_file.jsonl \
    --image_dir {DATA}/test_images --mask_dir {DATA}/mask \
    --erlm_model_path {OUT}/bag-focus/bag_refinement/best.pth \
    --output_dir {OUT}/test/bag-focus \
    --variant_names exact_dataset_prompt --batch_size 4 --bag_refinement
```

Compare `by_category.exact_dataset_prompt.bag` in the two
`prompt-robustness-summary.json` files, especially `iou`, `precision`,
`recall`, and `boundary_iou`. Other categories should match the released model
exactly because their correction is disabled. If the bag result is worse, keep
the released checkpoint and report the focused experiment as a negative result.

For image editing with the selected checkpoint, pass
`--erlm_bag_refinement` to `pipeline.py`. The flag applies the correction only
when the prompt names a bag.
