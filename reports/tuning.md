# Tuning report

20 random settings per model, 5-fold CV on the training split. The test set is not used.
The best score of a search is slightly optimistic. Deployed Random Forest CV ROC-AUC for reference: 0.7832.

| Model | Best CV ROC-AUC (±sd) | Settings |
|---|---|---|
| Random Forest | 0.7854 ± 0.0046 | n_estimators=150, min_samples_leaf=40, max_features=sqrt, max_depth=16 |
| XGBoost | 0.7860 ± 0.0050 | subsample=0.7, n_estimators=400, max_depth=6, learning_rate=0.01, colsample_bytree=0.7 |
| LightGBM | 0.7859 ± 0.0051 | subsample_freq=1, subsample=0.7, num_leaves=31, n_estimators=400, min_child_samples=20, learning_rate=0.01 |

## Calibration of the best model (XGBoost)

| Variant | Brier score (lower is better) | CV ROC-AUC |
|---|---|---|
| as trained | 0.1331 | 0.7860 |
| isotonic | 0.1330 | 0.7862 |
| sigmoid | 0.1338 | 0.7866 |
