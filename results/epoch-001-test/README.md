# HNguyen: FiLM + Dice, epoch 1

Copied unchanged from `results/epoch-001-test/` on branch `HNguyen` at commit `d2ec9d0`. The source code remains on that branch. Its `summary.json` identifies run `region-gen-film-ft-e4` and compares the released checkpoint with the epoch-1 checkpoint on the official test set.

The new model adds zero-initialized FiLM text modulation after encoder and decoder stages. The experiment also adds per-sample Dice loss and changes training prompt sampling, so the saved result does not isolate FiLM alone. Pair IoU changes from 91.938% to 91.896%; pair boundary IoU from 74.970% to 74.779%. The saved paired 95% interval for pair-IoU change spans zero. Natural-instruction prompt IoU falls from 89.894% to 84.699%.

The branch defines a no-FiLM fine-tuning control, but no result for that control is saved in this folder.
