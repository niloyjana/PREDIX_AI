"""
train_model.py
Trains Random Forest + Gradient Boosting for failure prediction.
Evaluates with accuracy, precision, recall, F1, confusion matrix.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib, os, sys

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
    roc_auc_score
)

sys.path.insert(0, os.path.dirname(__file__))
from preprocess import preprocess

MODELS_DIR = "models"


def evaluate_model(model, X_test, y_test, name):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print(f"\n{'='*50}")
    print(f"  {name}")
    print(f"{'='*50}")
    print(f"  Accuracy  : {accuracy_score(y_test, y_pred):.4f}")
    print(f"  Precision : {precision_score(y_test, y_pred):.4f}")
    print(f"  Recall    : {recall_score(y_test, y_pred):.4f}")
    print(f"  F1 Score  : {f1_score(y_test, y_pred):.4f}")
    print(f"  ROC-AUC   : {roc_auc_score(y_test, y_prob):.4f}")
    print(f"\n  Confusion Matrix:\n{confusion_matrix(y_test, y_pred)}")
    print(f"\n{classification_report(y_test, y_pred)}")

    return {
        "name": name,
        "accuracy":  accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall":    recall_score(y_test, y_pred),
        "f1":        f1_score(y_test, y_pred),
        "roc_auc":   roc_auc_score(y_test, y_prob),
        "y_pred":    y_pred,
        "y_prob":    y_prob,
    }


def plot_feature_importance(model, feature_names, name):
    importances = model.feature_importances_
    indices     = np.argsort(importances)[::-1]

    plt.figure(figsize=(10, 5))
    plt.title(f"Feature Importance — {name}", fontweight="bold")
    plt.bar(range(len(importances)),
            importances[indices],
            color="#2196F3", alpha=0.85)
    plt.xticks(range(len(importances)),
               [feature_names[i] for i in indices],
               rotation=45, ha="right")
    plt.tight_layout()
    os.makedirs("outputs", exist_ok=True)
    plt.savefig(f"outputs/feature_importance_{name.replace(' ', '_')}.png", dpi=150)
    plt.close()
    print(f"  Feature importance chart saved.")


def plot_confusion_matrix(cm, name):
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["No Failure", "Failure"])
    ax.set_yticklabels(["No Failure", "Failure"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max()/2 else "black",
                    fontsize=14, fontweight="bold")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {name}", fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"outputs/confusion_matrix_{name.replace(' ', '_')}.png", dpi=150)
    plt.close()


def train():
    from preprocess import FEATURES
    X_train, X_test, y_train, y_test, scaler, df = preprocess()

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    # ─── Model 1: Random Forest ───────────────────────────
    print("\nTraining Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=150, max_depth=12,
        class_weight="balanced", random_state=42, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    joblib.dump(rf, f"{MODELS_DIR}/random_forest.pkl")
    rf_res = evaluate_model(rf, X_test, y_test, "Random Forest")
    plot_feature_importance(rf, FEATURES, "Random Forest")
    plot_confusion_matrix(confusion_matrix(y_test, rf_res["y_pred"]), "Random Forest")

    # ─── Model 2: Gradient Boosting ───────────────────────
    print("\nTraining Gradient Boosting...")
    gb = GradientBoostingClassifier(
        n_estimators=120, learning_rate=0.08,
        max_depth=5, random_state=42
    )
    gb.fit(X_train, y_train)
    joblib.dump(gb, f"{MODELS_DIR}/gradient_boosting.pkl")
    gb_res = evaluate_model(gb, X_test, y_test, "Gradient Boosting")
    plot_feature_importance(gb, FEATURES, "Gradient Boosting")
    plot_confusion_matrix(confusion_matrix(y_test, gb_res["y_pred"]), "Gradient Boosting")

    # ─── Summary comparison ───────────────────────────────
    print("\n\n=== MODEL COMPARISON ===")
    print(f"{'Metric':<12} {'Random Forest':>15} {'Gradient Boost':>15}")
    for metric in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        print(f"{metric:<12} {rf_res[metric]:>15.4f} {gb_res[metric]:>15.4f}")

    # Best model
    best = rf if rf_res["f1"] >= gb_res["f1"] else gb
    joblib.dump(best, f"{MODELS_DIR}/best_model.pkl")
    print(f"\nBest model saved: {'Random Forest' if best is rf else 'Gradient Boosting'}")

    return rf, gb


if __name__ == "__main__":
    train()
