"""
Evaluation utilities. Accuracy is intentionally NOT the headline
metric here — with ~0.17% fraud rate, a model predicting "not fraud"
every time gets ~99.8% accuracy while being useless.
"""
import matplotlib.pyplot as plt
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
)


def evaluate_model(name, y_true, y_pred, y_scores):
    """
    Print a classification report and PR-AUC, and return them for
    later comparison across models.
    """
    print(f"\n=== {name} ===")
    print(classification_report(y_true, y_pred, digits=4))

    pr_auc = average_precision_score(y_true, y_scores)
    print(f"PR-AUC: {pr_auc:.4f}")

    cm = confusion_matrix(y_true, y_pred)
    print("Confusion matrix:")
    print(cm)

    return {"name": name, "pr_auc": pr_auc, "confusion_matrix": cm}


def plot_pr_curves(results_dict, save_path=None):
    """
    results_dict: {model_name: (y_true, y_scores)}
    Plots all PR curves on one figure for direct comparison.
    """
    plt.figure(figsize=(7, 6))
    for name, (y_true, y_scores) in results_dict.items():
        precision, recall, _ = precision_recall_curve(y_true, y_scores)
        ap = average_precision_score(y_true, y_scores)
        plt.plot(recall, precision, label=f"{name} (AP={ap:.3f})")

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curves — Model Comparison")
    plt.legend()
    plt.grid(alpha=0.3)
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
