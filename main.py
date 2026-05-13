"""
TASK 2: ML Basics & Optimization - Titanic survival prediction.

Baseline: Logistic Regression + simple imputation and one-hot encoding.
Improvements: (1) feature engineering, (2) hyperparameter tuning (GridSearchCV).
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)


def load_titanic() -> tuple[pd.DataFrame, pd.Series]:
    from sklearn.datasets import fetch_openml

    X, y = fetch_openml("titanic", version=1, return_X_y=True, as_frame=True)
    y = y.astype(int)
    return X, y


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Domain-style features for Titanic tabular data."""
    out = df.copy()

    if "name" in out.columns:
        out["title"] = (
            out["name"]
            .astype(str)
            .str.extract(r",\s*([^\.]+)\.", expand=False)
            .str.strip()
            .replace(
                {
                    "Mlle": "Miss",
                    "Ms": "Miss",
                    "Mme": "Mrs",
                    "Lady": "Rare",
                    "Countess": "Rare",
                    "Capt": "Rare",
                    "Col": "Rare",
                    "Don": "Rare",
                    "Dr": "Rare",
                    "Major": "Rare",
                    "Rev": "Rare",
                    "Sir": "Rare",
                    "Jonkheer": "Rare",
                    "Dona": "Rare",
                }
            )
        )
    else:
        out["title"] = "Unknown"

    sib = out["sibsp"] if "sibsp" in out.columns else 0
    par = out["parch"] if "parch" in out.columns else 0
    out["family_size"] = sib + par + 1
    out["is_alone"] = (out["family_size"] == 1).astype(int)

    if "fare" in out.columns:
        out["fare_per_person"] = out["fare"] / out["family_size"].replace(0, 1)
    else:
        out["fare_per_person"] = 0.0

    if "cabin" in out.columns:
        deck = out["cabin"].astype(str).str[0]
        out["deck"] = deck.where(deck.str.match(r"[A-T]", na=False), "U")
    else:
        out["deck"] = "U"

    if "age" in out.columns and "pclass" in out.columns:
        out["age_class"] = out["age"].fillna(out["age"].median()) * out["pclass"]
    elif "age" in out.columns:
        out["age_class"] = out["age"].fillna(out["age"].median())
    else:
        out["age_class"] = 0.0

    drop_cols = {"name", "body", "boat", "home.dest", "ticket", "cabin"}
    for c in drop_cols:
        if c in out.columns:
            out = out.drop(columns=[c])
    return out


def build_preprocess(
    numeric_features: list[str],
    categorical_features: list[str],
    scale_numeric: bool = False,
) -> ColumnTransformer:
    num_steps: list[Any] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    numeric_pipe = Pipeline(num_steps)
    categorical_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric_pipe, numeric_features),
            ("cat", categorical_pipe, categorical_features),
        ]
    )


def get_feature_lists(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    num_cols: list[str] = []
    cat_cols: list[str] = []
    for c in X.columns:
        if pd.api.types.is_numeric_dtype(X[c]):
            num_cols.append(c)
        else:
            cat_cols.append(c)
    return num_cols, cat_cols


def evaluate(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="binary")
    print(f"\n=== {name} ===")
    print(f"Accuracy: {acc:.4f}")
    print(f"F1 (binary): {f1:.4f}")
    print(classification_report(y_true, y_pred, digits=4))
    return {"accuracy": acc, "f1": f1}


def main() -> None:
    X_raw, y = load_titanic()
    X_train, X_test, y_train, y_test = train_test_split(
        X_raw, y, test_size=0.2, random_state=42, stratify=y
    )

    # --- Baseline: minimal columns, no extra features ---
    baseline_drop = {"name", "body", "boat", "home.dest", "ticket", "cabin"}
    Xb_train = X_train.drop(columns=[c for c in baseline_drop if c in X_train.columns])
    Xb_test = X_test.drop(columns=[c for c in baseline_drop if c in X_test.columns])
    num_b, cat_b = get_feature_lists(Xb_train)

    baseline_pipe = Pipeline(
        [
            ("prep", build_preprocess(num_b, cat_b, scale_numeric=False)),
            (
                "clf",
                LogisticRegression(max_iter=2000, random_state=42, solver="lbfgs"),
            ),
        ]
    )
    baseline_pipe.fit(Xb_train, y_train)
    y_tr_bl = baseline_pipe.predict(Xb_train)
    y_te_bl = baseline_pipe.predict(Xb_test)
    train_bl = evaluate("Baseline (train)", y_train.values, y_tr_bl)
    test_bl = evaluate("Baseline (test)", y_test.values, y_te_bl)

    # --- Improved: engineered features + scaling + tuned LR ---
    Xe_train = engineer_features(X_train)
    Xe_test = engineer_features(X_test)
    num_e, cat_e = get_feature_lists(Xe_train)

    improved_prep = build_preprocess(num_e, cat_e, scale_numeric=True)
    base_estimator = Pipeline(
        [
            ("prep", improved_prep),
            ("clf", LogisticRegression(max_iter=5000, random_state=42)),
        ]
    )

    param_grid = {
        "clf__C": [0.01, 0.1, 1.0, 10.0],
        "clf__solver": ["lbfgs", "liblinear"],
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid = GridSearchCV(
        base_estimator,
        param_grid,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    grid.fit(Xe_train, y_train)

    print("\n=== GridSearch (F1, 5-fold CV) ===")
    print(f"Best params: {grid.best_params_}")
    print(f"Best CV F1: {grid.best_score_:.4f}")

    best = grid.best_estimator_
    y_tr_im = best.predict(Xe_train)
    y_te_im = best.predict(Xe_test)
    train_im = evaluate("Improved (train)", y_train.values, y_tr_im)
    test_im = evaluate("Improved (test)", y_test.values, y_te_im)

    print("\n--- Summary (test set) ---")
    print(
        pd.DataFrame(
            {
                "model": ["baseline", "improved"],
                "test_accuracy": [test_bl["accuracy"], test_im["accuracy"]],
                "test_f1": [test_bl["f1"], test_im["f1"]],
            }
        ).to_string(index=False)
    )
    delta_f1 = test_im["f1"] - test_bl["f1"]
    delta_acc = test_im["accuracy"] - test_bl["accuracy"]
    print(f"\nDelta test F1: {delta_f1:+.4f}")
    print(f"Delta test accuracy: {delta_acc:+.4f}")


if __name__ == "__main__":
    main()
