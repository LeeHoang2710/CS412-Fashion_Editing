# Approaches

Each folder is a full, runnable copy of `code/TexFit` taken from one team member's branch, so all methods can be read side by side on `main`. `code/TexFit` itself is the unmodified baseline (official ERLM).

All three methods change only Stage I (ERLM, editing-region localization). Run every command from inside the method's folder, with the dataset and checkpoint set up as in the top-level [README](../README.md).

| Method | Idea | Source branch | Main changed files | Results |
| --- | --- | --- | --- | --- |
| [method-1-finetune-dice](method-1-finetune-dice/) | Fine-tune the released ERLM with cross-entropy + Dice loss and horizontal-flip augmentation; adds resume support. | `kietphan/feat-erlm-finetune-dice` | `models/erlm_model.py`, `models/losses/dice_loss.py`, `train_erlm.py`, `configs/region-gen-finetune.yml`, `experiments/train-erlm-colab.ipynb` | [results/finetune-dice-epoch1](../results/finetune-dice-epoch1/) |
| [method-2-boundary-refinement](method-2-boundary-refinement/) | Multi-scale boundary head (PointRend-style refinement) on top of ERLM, aimed at small objects such as belts and bags. | `Hoang` | `models/archs/q3_arch.py`, `models/archs/fcn_arch.py`, `models/erlm_model.py`, `train-erlm-colab.py`, `experiments/run_boundary_comparison.py`, `erlm-colab.md`, `q3-full-colab.md` | [results/train-boundary-head](../results/train-boundary-head/) |
| [method-3-film-dice](method-3-film-dice/) | FiLM text conditioning after each UNet encoder/decoder stage, plus Dice loss. Proposal in `erlm-improvement-proposal.pdf`. | `HNguyen` | `models/archs/unet_arch.py`, `models/erlm_model.py`, `models/losses/dice_loss.py`, `experiments/erlm_finetune.py`, `configs/region-gen-film-ft.yml` | [results/epoch-001-test](../results/epoch-001-test/), [results/finetune-film-dice1](../results/finetune-film-dice1/) |

The methods use different training schedules, sampling, augmentation and losses, so their results are not a controlled ranking. See [results/README.md](../results/README.md) for each run's scope.
