"""
train_model.py
--------------
Trains and compares four supervised machine learning algorithms:
1. Logistic Regression
2. Decision Tree Classifier
3. Gaussian Naive Bayes
4. Support Vector Machine (SVM)

Computes comprehensive metrics: Accuracy, Precision, Recall, F1-Score,
and Confusion Matrix. Automatically selects and persists the best model
along with the feature scaler into the 'models/' directory.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from preprocessing import (
    load_data,
    clean_data,
    split_and_scale_data,
    FEATURE_COLUMNS,
    LABEL_MAPPING,
    REVERSE_LABEL_MAPPING
)

def get_candidate_models(random_state: int = 42) -> Dict[str, Any]:
    """
    Returns the dictionary of candidate models with well-tuned, standard hyperparameters.
    """
    return {
        "Logistic Regression": LogisticRegression(
            C=1.0,
            max_iter=1000,
            random_state=random_state
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=random_state
        ),
        "Naive Bayes": GaussianNB(),
        "Support Vector Machine": SVC(
            kernel="rbf",
            C=1.0,
            probability=True,
            random_state=random_state
        )
    }

def train_and_evaluate_all(
    dataset_path: str,
    models_dir: str = None
) -> Dict[str, Any]:
    """
    Full pipeline: loads dataset, cleans, splits, trains all 4 models,
    evaluates performance, selects the best model, and saves artifacts.
    """
    if models_dir is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        models_dir = os.path.join(base_dir, "models")
    os.makedirs(models_dir, exist_ok=True)

    # 1. Load and Clean Data
    raw_df = load_data(dataset_path)
    df_clean, clean_summary = clean_data(raw_df)

    # 2. Split and Scale
    split_dict = split_and_scale_data(df_clean, test_size=0.2, random_state=42)
    X_train = split_dict["X_train"]
    X_test = split_dict["X_test"]
    y_train = split_dict["y_train"]
    y_test = split_dict["y_test"]
    scaler = split_dict["scaler"]

    # 3. Train each model and record metrics
    candidate_models = get_candidate_models(random_state=42)
    trained_models = {}
    metrics_summary = {}

    best_model_name = None
    best_accuracy = -1.0

    for name, model in candidate_models.items():
        # Fit on scaled training data
        model.fit(X_train, y_train)
        trained_models[name] = model

        # Predict on test set
        y_pred = model.predict(X_test)
        
        # Calculate evaluation metrics
        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, zero_division=0))
        rec = float(recall_score(y_test, y_pred, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))
        cm = confusion_matrix(y_test, y_pred).tolist()

        metrics_summary[name] = {
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "confusion_matrix": cm,
            "accuracy_percent": round(acc * 100, 2)
        }

        # Model selection: Pick highest test accuracy (with F1 as tie-breaker)
        if acc > best_accuracy:
            best_accuracy = acc
            best_model_name = name

    # 4. Save artifacts
    best_model = trained_models[best_model_name]
    joblib.dump(best_model, os.path.join(models_dir, "best_model.pkl"))
    joblib.dump(scaler, os.path.join(models_dir, "scaler.pkl"))
    joblib.dump(trained_models, os.path.join(models_dir, "all_models.pkl"))

    pipeline_info = {
        "best_model_name": best_model_name,
        "best_accuracy": best_accuracy,
        "feature_columns": FEATURE_COLUMNS,
        "label_mapping": LABEL_MAPPING,
        "metrics": metrics_summary,
        "clean_summary": clean_summary,
        "total_samples": len(df_clean),
        "train_samples": len(X_train),
        "test_samples": len(X_test)
    }

    with open(os.path.join(models_dir, "model_metrics.json"), "w") as f:
        json.dump(pipeline_info, f, indent=4)

    return {
        "best_model_name": best_model_name,
        "metrics_summary": metrics_summary,
        "clean_summary": clean_summary,
        "trained_models": trained_models,
        "scaler": scaler,
        "pipeline_info": pipeline_info
    }

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_file = os.path.join(base_dir, "dataset.csv")

    print("=" * 65)
    print("  STUDENT PERFORMANCE PREDICTION SYSTEM - MODEL TRAINING  ")
    print("=" * 65)
    print(f"Loading dataset from: {dataset_file}")

    results = train_and_evaluate_all(dataset_file)
    metrics = results["metrics_summary"]
    best_name = results["best_model_name"]

    print("\n--- MODEL PERFORMANCE COMPARISON (TEST DATA: 20%) ---")
    header = f"{'Model Name':<25} | {'Accuracy':<10} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10}"
    print(header)
    print("-" * len(header))
    for name, m in metrics.items():
        print(f"{name:<25} | {m['accuracy_percent']:>8.2f}% | {m['precision']:>10.4f} | {m['recall']:>10.4f} | {m['f1_score']:>10.4f}")

    print("-" * len(header))
    print(f"\n>>> Best Performing Model: {best_name} ({metrics[best_name]['accuracy_percent']}% Accuracy)")
    print("Saved best_model.pkl, scaler.pkl, all_models.pkl and model_metrics.json successfully.")
