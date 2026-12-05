# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

CS412 (Computer Vision) course project built on TexFit (AAAI 2024, paper in `docs/`). The project's scope is **Stage I only (ERLM, editing-region localization)**: modify and fine-tune it, typically on Colab, and compare against the official checkpoint. The Stable Diffusion stage (Stage II) is used as-is.

## Layout and local assets

- `code/TexFit/`: TexFit source plus our scripts in `experiments/`. **All scripts must be run from this folder**, because they use relative paths (`./configs/region_gen.yml`, `checkpoints/`, `from models import ...`).
- `data/DFMM-Spotlight/` (gitignored): `train_images/` (10,335), `test_images/` (1,149), `mask/`, `mask_ann/{train,test}_ann_file.jsonl` (21,377 / 2,379 rows; each row is `{image, mask, text}`, one mask per text-region pair).
- `code/TexFit/checkpoints/` (gitignored): `region_generation_epoch60.pth` (official ERLM). `texfit-model/` (the Stage II diffusers folder) is only needed for image editing and isn't downloaded locally.
- `results/<run-name>/`: committed evaluation outputs, one folder per run (e.g. `results/baseline-erlm/`). `*.log` files there are gitignored.

## Environment

- **Mac (Apple Silicon)**: `code/TexFit/.venv` (Python 3.15, recent torch, `mmengine` + `mmcv-lite`, CLIP, `diffusers`). Activate it with `source code/TexFit/.venv/bin/activate`. The code already falls back to mmengine imports when old mmcv modules are missing.
- **CUDA / Colab**: `environment.yaml` (torch 1.12.1 / CUDA 11.3) plus `mim install mmcv==1.2.1 mmsegmentation==0.9.0`, as in the README.
- The device is picked in `models/erlm_model.py`: MPS, then CUDA, then CPU.

## Commands (from `code/TexFit`)

ERLM evaluation, the comparison metric for this project (mask IoU, precision and recall, overall and per clothing category):
```bash
D=../../data/DFMM-Spotlight
python experiments/evaluate_prompt_robustness.py \
  --ann_file $D/mask_ann/test_ann_file.jsonl --image_dir $D/test_images --mask_dir $D/mask \
  --erlm_model_path checkpoints/region_generation_epoch60.pth \
  --variant_names exact_dataset_prompt \
  --output_dir ../../results/<run-name>
# quick check: add --max_images 16
```
A full run on MPS takes about 12 minutes. Drop `--variant_names` to also run the prompt-robustness variants (`category_only`, `natural_instruction`).

- Single-image edit (needs `checkpoints/texfit-model`): `python pipeline.py --img_path ... --output_path ... --text_prompt "..." --erlm_model_path ... --texfit_model_path ... --num_inference_steps 50`
- Stress test over a manifest: `python experiments/run_stress_test.py --manifest experiments/stress_manifest.jsonl --output_dir ... --erlm_model_path ... --texfit_model_path ...`
- Train ERLM: `python train_erlm.py --opt configs/region_gen.yml`
- Train Stage II: `bash train_texfit.sh` (SD v1.4, 140k steps; out of scope)

There is no test suite or linter.

## Architecture

1. **Stage I, ERLM** (`models/erlm_model.py`): the text prompt goes through a frozen CLIP ViT-B/32 to get a 512-d embedding. `AttrUNet` (`models/archs/unet_arch.py`) takes the image downsampled 2× (to 256×512) and is conditioned on that embedding. `FCNHead` (`models/archs/fcn_arch.py`) then outputs 2-class logits; argmax gives the edit mask. Only the UNet and FCN head are trained, with cross-entropy loss and Adam.
2. **Stage II**: `StableDiffusionInpaintPipeline` loaded from `texfit-model`, run at 256×512 with the ERLM mask. The output is composited back onto the original, so pixels outside the mask stay unchanged. The seed is fixed at 2023.

## Gotchas

- `/path/to` placeholders in `configs/*.yml` and `dataset/dfmm_spotlight_hf/dfmm_spotlight_hf.py` are read only by the training scripts. The evaluation and inference scripts take paths as arguments.
- `train_erlm.py` trains from scratch unless the config sets `pretrained_model_path` (then it fine-tunes from that checkpoint). Fine-tuning setup: `configs/region-gen-finetune.yml` (CE + Dice loss, horizontal flip), run on Colab with `experiments/train-erlm-colab.ipynb`; check the changes with `python experiments/check-erlm-finetune.py`.
- `train_erlm.py` validates every `val_freq` epochs (0 turns it off) on the **whole test set**, using pixel accuracy (not IoU), and writes a visualization for every test pair. To get numbers comparable with the baseline, evaluate the final checkpoint with `evaluate_prompt_robustness.py`.
- The eval scripts import `load_image` from `pipeline.py`, which imports `diffusers` at the top, so `diffusers` must be installed even for ERLM-only work.
- The clothing category list (`CLOTH_TYPES`) is duplicated in `dataset/dfmm_spotlight.py` and `experiments/evaluate_prompt_robustness.py`.
- On Colab, unzip the dataset to local disk; reading about 35k small files from Google Drive is very slow.

## Comparing results

- Keep `evaluate_prompt_robustness.py` and `test_ann_file.jsonl` unchanged between runs, and run them on the same device, so results stay comparable.
- Baseline (`results/baseline-erlm/`, official checkpoint, all 2,379 test pairs, MPS): IoU 0.919, precision 0.955, recall 0.953. Weakest categories: belt 0.674, bag 0.794, sunglasses 0.872.
- The paper reports no mask metric for ERLM. It judges the edited images with FID, LPIPS and CLIP-S (TexFit: 10.77 / 0.052 / 28.10). With ground-truth masks instead of ERLM, FID is only 10.51.

## Naming

Files and folders in this code project use `kebab-case`. Identifiers inside code use `snake_case` (the upstream TexFit file names stay as they are).
