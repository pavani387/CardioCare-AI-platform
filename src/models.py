"""
Machine Learning Model Zoo & Training Orchestrator.
Trains and evaluates 6 architectures with Stratified 5-Fold Cross-Validation.
"""

from pathlib import Path
from typing import Any, Dict, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, confusion_matrix
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.dataset import get_or_create_dataset
from src.preprocessor import build_preprocessing_pipeline, prepare_train_test_data

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def get_model_zoo() -> Dict[str, Any]:
    """Returns candidate algorithms for benchmarking."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, C=1.2, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=8, min_samples_split=4, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=120, learning_rate=0.08, max_depth=4, random_state=42),
        "Support Vector Machine": SVC(C=1.5, kernel="rbf", probability=True, random_state=42),
        "Neural Network (MLP)": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, alpha=0.01, random_state=42),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=7, weights="distance")
    }


def train_and_benchmark(
    df: pd.DataFrame,
    save_best: bool = True
) -> Tuple[Dict[str, Dict[str, Any]], str, Pipeline]:
    """Trains all models and saves the best performing model to disk."""
    X, y = prepare_train_test_data(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    models = get_model_zoo()
    results = {}
    best_score = -1.0
    best_model_name = ""
    best_pipeline = None

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, clf in models.items():
        pipeline = Pipeline([
            ("preprocessing", build_preprocessing_pipeline()),
            ("classifier", clf)
        ])

        cv_scores = cross_validate(
            pipeline, X_train, y_train,
            cv=skf,
            scoring=["accuracy", "roc_auc", "f1", "recall", "precision"],
            n_jobs=-1
        )

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1] if hasattr(pipeline, "predict_proba") else y_pred

        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

        roc_auc = roc_auc_score(y_test, y_prob)
        metrics = {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "sensitivity_recall": round(float(recall_score(y_test, y_pred)), 4),
            "specificity": round(float(specificity), 4),
            "precision": round(float(precision_score(y_test, y_pred)), 4),
            "f1_score": round(float(f1_score(y_test, y_pred)), 4),
            "roc_auc": round(float(roc_auc), 4),
            "cv_roc_auc_mean": round(float(np.mean(cv_scores["test_roc_auc"])), 4),
            "cv_roc_auc_std": round(float(np.std(cv_scores["test_roc_auc"])), 4),
            "confusion_matrix": cm.tolist()
        }
        results[name] = metrics

        if roc_auc > best_score:
            best_score = roc_auc
            best_model_name = name
            best_pipeline = pipeline

    if save_best and best_pipeline is not None:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_pipeline, MODELS_DIR / "best_cad_pipeline.joblib")
        import json
        with open(MODELS_DIR / "model_metrics.json", "w") as f:
            json.dump({
                "best_model": best_model_name,
                "benchmarks": results
            }, f, indent=2)

    return results, best_model_name, best_pipeline
