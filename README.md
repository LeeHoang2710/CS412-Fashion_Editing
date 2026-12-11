# CS412 Fashion Editing

Course project based on [TexFit: Text-Driven Fashion Image Editing with Diffusion Models](https://github.com/tongxin-wang/TexFit) (AAAI 2024). This repository contains the original TexFit source together with our inference and evaluation scripts. Large datasets, pretrained weights, local environments, generated outputs, and report files are intentionally not stored in Git.

## Layout

```text
CS412-Fashion_Editing/
├── approaches/                # One runnable copy of code/TexFit per method (see approaches/README.md)
├── code/TexFit/                # Baseline: unmodified TexFit + our evaluation scripts
│   ├── configs/                 # ERLM and diffusion configuration
│   ├── dataset/                 # DFMM-Spotlight dataset loaders
│   ├── examples/                # Small official example inputs
│   ├── experiments/             # Stress-test and evaluation scripts
│   ├── models/                  # TexFit/ERLM architectures
│   ├── pipeline.py              # End-to-end editing inference
│   ├── train_erlm.py            # Stage-I training
│   └── train_texfit.py          # Stage-II training
├── results/                    # Saved evaluation outputs, one folder per run
└── README.md
```

## Setup

Create the environment from the original dependency file:

```bash
cd code/TexFit
conda env create -f environment.yaml
conda activate texfit
pip install -U openmim
mim install mmcv==1.2.1
mim install mmsegmentation==0.9.0
```

### Dataset and pretrained weights

- [Download DFMM-Spotlight from the official Google Drive](https://drive.google.com/file/d/1AJBWrOENyssJX1zK6VtbT-mMC8_xXbR_/view?usp=sharing)
- [Download the official pretrained ERLM and TexFit models](https://drive.google.com/drive/folders/1-bMjvtbY3X3TGoQXCjw3Bt9-Jv_lJomK?usp=sharing)

Extract the downloaded files into the following local layout:

```text
CS412-Fashion_Editing/
├── data/DFMM-Spotlight/
│   ├── train_images/
│   ├── test_images/
│   ├── mask/
│   └── mask_ann/
└── code/TexFit/checkpoints/
    ├── region_generation_epoch60.pth
    └── texfit-model/
```

Update the `/path/to` entries in `code/TexFit/configs/*.yml` and `code/TexFit/dataset/dfmm_spotlight_hf/dfmm_spotlight_hf.py` to match your local dataset and checkpoint paths. The underlying DeepFashion-MultiModal license prohibits republishing the dataset, so the data must remain local and each researcher must obtain it from the official source.

## Run inference

```bash
cd code/TexFit
python pipeline.py \\
  --img_path examples/MEN-Denim-id_00000089-03_7_additional.png \\
  --output_path example_output.png \\
  --text_prompt "red cotton short-sleeve T-shirt" \\
  --erlm_model_path checkpoints/region_generation_epoch60.pth \\
  --texfit_model_path checkpoints/texfit-model \\
  --num_inference_steps 50
```

## Diagnostic experiments

```bash
cd code/TexFit
python experiments/run_stress_test.py \\
  --manifest experiments/stress_manifest.jsonl \\
  --output_dir experiment_outputs/stress_test \\
  --erlm_model_path checkpoints/region_generation_epoch60.pth \\
  --texfit_model_path checkpoints/texfit-model \\
  --num_inference_steps 10
```

## Attribution

The TexFit source is distributed under its included MIT license. If you use the model or code, cite the original TexFit paper as specified in [`code/TexFit/README.md`](code/TexFit/README.md).
