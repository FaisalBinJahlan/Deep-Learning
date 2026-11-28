# Experimental Result Exports

These are the original CSV/JSON exports from the *executed* two-stage Colab experiments, rather than recalculated target numbers.

- `initial/FINAL_TEST_METRICS.csv`: CNN-only vs CNN–LSTM vs the separately validation-selected 50/50 ensemble.
- `initial/FROZEN_SELECTION_BEFORE_TEST.json`: documents the first test's fixed selection.
- `upgrade/temporal_validation_search.csv`: eight temporal candidate runs.
- `upgrade/FROZEN_UPGRADE_SELECTION_BEFORE_TEST.json`: fixed TemporalConv_seed42/threshold 0.4 chosen on validation.
- `upgrade/UPGRADE_EXPLORATORY_TEST_METRICS.csv`: 268/280 (95.71%) exploratory upgrade result.
- `upgrade/UPGRADE_EXPLORATORY_TEST_PREDICTIONS.csv`: one prediction row per official test video.
- `upgrade/upgrade_statistical_comparison.json`: paired disagreement and uncertainty.

**Warning:** The second-stage 280 test videos were already inspected in the initial-stage evaluation. Therefore the upgraded performance is exploratory rather than a new independent holdout evaluation.
