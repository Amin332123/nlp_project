"""
Fonctions d'évaluation communes :
- rapport de classification
- matrice de confusion
- comparaison de modèles
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score,
)
from pathlib import Path

from src.config import LABEL_NAMES, CONFIG


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list = None,
    title: str = "Évaluation",
) -> dict:
    """
    Calcule les métriques principales et affiche le rapport.

    Args:
        y_true: labels réels (entiers)
        y_pred: labels prédits (entiers)
        labels: liste des noms d'émotions
        title: titre pour l'affichage

    Returns:
        dict avec accuracy, f1_macro, f1_weighted, classification_report
    """
    if labels is None:
        labels = [LABEL_NAMES[i] for i in range(len(LABEL_NAMES))]

    acc = accuracy_score(y_true, y_pred)
    f1_mac = f1_score(y_true, y_pred, average="macro")
    f1_w = f1_score(y_true, y_pred, average="weighted")

    print(f"\n===== {title} =====")
    print(f"Accuracy     : {acc:.4f}")
    print(f"F1 (macro)   : {f1_mac:.4f}")
    print(f"F1 (weighted): {f1_w:.4f}")
    print("\nRapport de classification :")
    print(classification_report(y_true, y_pred, target_names=labels, digits=4))

    return {
        "accuracy": acc,
        "f1_macro": f1_mac,
        "f1_weighted": f1_w,
        "report": classification_report(
            y_true, y_pred, target_names=labels, output_dict=True
        ),
    }


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list = None,
    title: str = "Matrice de confusion",
    save_path: str = None,
    figsize: tuple = (8, 6),
):
    """
    Affiche (et optionnellement sauvegarde) une matrice de confusion normalisée.
    """
    if labels is None:
        labels = [LABEL_NAMES[i] for i in range(len(LABEL_NAMES))]

    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_xlabel("Prédiction")
    ax.set_ylabel("Vrai label")
    ax.set_title(title)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Figure sauvegardée → {save_path}")

    plt.show()
    return fig


def compare_models(results: dict) -> pd.DataFrame:
    """
    Construit un tableau de comparaison à partir d'un dict de résultats.

    results = {
        "TF-IDF + LogReg": {"accuracy": 0.85, "f1_macro": 0.82, ...},
        "SimpleRNN": {...},
        "LSTM": {...},
    }
    """
    rows = []
    for name, metrics in results.items():
        rows.append({
            "Modèle": name,
            "Accuracy": metrics.get("accuracy", np.nan),
            "F1 macro": metrics.get("f1_macro", np.nan),
            "F1 weighted": metrics.get("f1_weighted", np.nan),
        })
    df = pd.DataFrame(rows)
    df = df.sort_values("F1 macro", ascending=False).reset_index(drop=True)
    print("\n===== Comparaison des modèles =====")
    print(df.to_string(index=False))
    return df


def plot_training_history(history, save_path: str = None):
    """
    Trace les courbes loss et accuracy (train vs val).
    """
    hist = history.history
    epochs = range(1, len(hist["loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Loss
    axes[0].plot(epochs, hist["loss"], "b-", label="Train")
    axes[0].plot(epochs, hist["val_loss"], "r-", label="Validation")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy
    axes[1].plot(epochs, hist["accuracy"], "b-", label="Train")
    axes[1].plot(epochs, hist["val_accuracy"], "r-", label="Validation")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Courbes sauvegardées → {save_path}")
    plt.show()
    return fig
