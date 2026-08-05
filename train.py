"""Train churn models, tune XGBoost with Optuna, and compare against baselines.

Run:  python src/train.py
"""
import joblib
import numpy as np
import optuna
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, precision_score, recall_score, f1_score, classification_report
)
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from config import MODEL_PATH, RANDOM_STATE, N_TRIALS, CV_FOLDS
from data import load_data, split_data
from features import build_preprocessor

optuna.logging.set_verbosity(optuna.logging.WARNING)


def evaluate(model, X_test, y_test) -> dict:
    """Compute the core classification metrics on the test set."""
    preds = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    return {
        "roc_auc": round(roc_auc_score(y_test, proba), 4),
        "precision": round(precision_score(y_test, preds), 4),
        "recall": round(recall_score(y_test, preds), 4),
        "f1": round(f1_score(y_test, preds), 4),
    }


def tune_xgboost(X_train, y_train, preprocessor) -> dict:
    """Use Optuna to search XGBoost hyperparameters via cross-validated ROC-AUC."""
    # scale_pos_weight handles class imbalance (ratio of negatives to positives).
    pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "max_depth": trial.suggest_int("max_depth", 3, 9),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        }
        model = Pipeline([
            ("prep", preprocessor),
            ("clf", XGBClassifier(
                **params,
                scale_pos_weight=pos_weight,
                eval_metric="logloss",
                random_state=RANDOM_STATE,
            )),
        ])
        scores = cross_val_score(model, X_train, y_train, cv=CV_FOLDS, scoring="roc_auc")
        return scores.mean()

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)
    print(f"  Best CV ROC-AUC: {study.best_value:.4f}")
    return study.best_params


def main():
    print("Loading data...")
    df = load_data()
    print(f"  Dataset shape: {df.shape}")
    print(f"  Churn rate: {df['churn'].mean():.1%}")

    X_train, X_test, y_train, y_test = split_data(df)
    preprocessor = build_preprocessor()

    pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

    # --- Baseline models --------------------------------------------------
    candidates = {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=RANDOM_STATE
        ),
    }

    results = {}
    for name, clf in candidates.items():
        print(f"\nTraining {name}...")
        model = Pipeline([("prep", preprocessor), ("clf", clf)])
        model.fit(X_train, y_train)
        results[name] = (model, evaluate(model, X_test, y_test))
        print(f"  {results[name][1]}")

    # --- Tuned XGBoost ----------------------------------------------------
    print("\nTuning XGBoost with Optuna...")
    best_params = tune_xgboost(X_train, y_train, preprocessor)
    xgb_model = Pipeline([
        ("prep", preprocessor),
        ("clf", XGBClassifier(
            **best_params,
            scale_pos_weight=pos_weight,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
        )),
    ])
    xgb_model.fit(X_train, y_train)
    results["XGBoost (tuned)"] = (xgb_model, evaluate(xgb_model, X_test, y_test))
    print(f"  {results['XGBoost (tuned)'][1]}")

    # --- Select best by ROC-AUC and persist ------------------------------
    best_name = max(results, key=lambda k: results[k][1]["roc_auc"])
    best_model, best_metrics = results[best_name]
    print(f"\nBest model: {best_name} -> {best_metrics}")
    print("\nClassification report:")
    print(classification_report(y_test, best_model.predict(X_test)))

    joblib.dump(best_model, MODEL_PATH)
    print(f"Saved best model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
