# Hoang: earlier target-only full-Q3 test

These aggregate values were reported in a Colab comparison supplied by the user during the experiment discussion. They are **not** extracted from a committed raw result file, and the exact run checkpoint and per-pair records are unavailable here. Treat this as a documented observed comparison, not as a fully reproducible result artifact.

The tested `q3_full` model combined multi-scale decoder features, PointRend refinement and a boundary branch. The target-only training option selected belt, bag, glasses and sunglasses pairs. Stage II was unchanged.

| Official-test metric | Released ERLM | Tested target-only full Q3 | Change |
| --- | ---: | ---: | ---: |
| Weak-category mean IoU | 81.17% | 75.06% | -6.11 percentage points |
| Weak-category mean boundary IoU | 71.96% | 61.90% | -10.06 percentage points |
| All-category mean IoU | 91.07% | 84.55% | -6.53 percentage points |

This tested configuration regressed substantially. It does not establish the outcome of other full-Q3 training configurations.
