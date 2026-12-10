# ERLM experiment results

This directory contains saved **results only**. Model and training code remain on their respective branches.

| Source branch | Result location | What was evaluated |
| --- | --- | --- |
| `main` | [`baseline-erlm/`](baseline-erlm/) | Released ERLM on the official DFMM-Spotlight test pairs. |
| `HNguyen` | [`epoch-001-test/`](epoch-001-test/) | Epoch-1 FiLM + Dice fine-tuning versus released ERLM; includes per-pair and category/size analysis. |
| `kietphan/feat-erlm-finetune-dice` | [`finetune-dice-epoch1/`](finetune-dice-epoch1/) | Epoch-1 Dice + horizontal-flip fine-tuning; already present on `main` before this update. |
| `Hoang` | [`hoang-three-way/`](hoang-three-way/) | Released ERLM, ordinary fine-tuning after three epochs, and boundary refiner after three epochs, all on the same 2,379 test pairs. |
| `Hoang` | [`hoang-q3-target-only/`](hoang-q3-target-only/) | Earlier target-only full-Q3 comparison, transcribed from a user-provided Colab result; original per-pair artifact is unavailable here. |

The branches use different training schedules, sampling, augmentation and losses. Do not interpret this directory as a controlled ranking across all branches. Read each result's provenance and comparison scope before using its numbers in a report.
