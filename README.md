# Task 2: ML Basics and Optimization

End-to-end supervised learning on the **Titanic** dataset from [OpenML](https://www.openml.org/d/40945) (loaded via `sklearn.datasets.fetch_openml`).

## What is included

1. **Dataset:** Titanic survival (binary classification).
2. **Baseline:** `LogisticRegression` with median / mode imputation and one-hot encoding for categoricals; high-cardinality text columns dropped (name, ticket, cabin, etc.).
3. **Metrics:** accuracy and **F1** for the positive class (survived); same 80/20 stratified split, `random_state=42`.
4. **Two improvements**
   - **Feature engineering:** title from name, family size, alone flag, fare per person, deck from cabin, age x class interaction; then same preprocessing with **standardized numeric** features.
   - **Hyperparameter tuning:** `GridSearchCV` with 5-fold stratified CV, optimizing **F1**, over `C` and `solver` for logistic regression.

## How to run

Use a Python environment that has pip (for example the Windows `py` launcher):

```text
py -3 -m pip install -r requirements.txt
py -3 main.py
```

The script prints train/test metrics for the baseline and improved models and a short test-set summary table.

## Write-up (baseline vs improved, with numbers)

Results below are from one run of `main.py` on this machine (your exact digits may differ slightly if library versions differ).

| Model    | Train accuracy | Train F1 | Test accuracy | Test F1 |
|----------|----------------|----------|----------------|---------|
| Baseline | 0.784          | 0.707    | **0.809**      | **0.740** |
| Improved | 0.818          | 0.759    | **0.832**      | **0.778** |

**Test deltas:** F1 **+0.038** (about **+5.1%** relative to baseline F1), accuracy **+0.023**.

**What changed**

- The baseline uses only straightforward columns and default-regularized logistic regression without scaling.
- The improved pipeline adds structured features that match common Titanic EDA (social group size, title, deck proxy, fare normalized by family size, interaction of age and class), scales numeric inputs so regularization treats them on a comparable scale, and selects `C` and `solver` by cross-validated F1.

**Train vs test**

- Both models score higher on the held-out test set than on training for the baseline accuracy case (test accuracy 0.809 vs train 0.784), which can happen with a small dataset and a single random split; F1 is more stable here for comparing the two setups.
- The improved model shows higher train and test F1 than the baseline, with a modest gap between train and test F1 on the improved model (0.759 vs 0.778), which is consistent with mild regularization and no extreme overfitting on this split.

For your submission, re-run `py -3 main.py` and copy the printed table so your numbers match your environment exactly.
