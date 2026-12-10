# Hoang: boundary-head training results

Source: executed `code/TexFit/experiments/Experiment.ipynb` on branch `Hoang`, commit `b47b560` (cells 4, 7, and 10). These JSON files are the evaluator summaries captured in the notebook outputs. The notebook itself, which contains executable code, remains on `Hoang`.

All three runs use the official DFMM-Spotlight test annotations: 2,379 image–mask–text pairs, the exact dataset prompt, and the same evaluation code. Both fine-tuned checkpoints are from epoch 3. They used batch size 4, seed 2023, and the same 3,942 selected training pairs: 1,971 belt/bag/glasses/sunglasses pairs and 1,971 ordinary replay pairs. The ordinary control updated the ERLM encoder and decoder using cross-entropy. The boundary run froze those weights and trained a 29,251-parameter residual mask and contour head with mask cross-entropy, Dice, and contour loss.

| Test metric | Released ERLM | Ordinary fine-tune, epoch 3 | Boundary fine-tune, epoch 3 |
| --- | ---: | ---: | ---: |
| Pair IoU | 91.94% | 91.49% | 91.93% |
| Pair boundary IoU | 74.97% | 74.34% | 74.79% |
| Weak-category mean IoU | 81.17% | 80.72% | 81.29% |

The boundary method performs better than the ordinary fine-tune on this selected training set, but it does not clearly improve on the released checkpoint. These are comparisons of complete training methods: the trainable weights and losses differ, so the effect cannot be attributed solely to the boundary head. `glasses` has only two official test pairs; its category mean is particularly unstable. `comparison.csv` contains the full aggregate comparison, and each summary JSON contains all reported per-category values. The raw per-pair outputs and checkpoints are stored in the Colab Drive run, not in this repository.

The earlier target-only full-Q3 test is documented separately in [`q3-target-only.md`](q3-target-only.md); its original per-pair artifact is unavailable.
