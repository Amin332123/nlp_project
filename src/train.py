"""
Script d'entraînement complet (reproductible).
Enchaîne : chargement → nettoyage → preprocessing → entraînement LSTM
→ évaluation → sauvegarde des artefacts.
"""

import time
import json
import numpy as np
from pathlib import Path
import tensorflow as tf

from src.config import CONFIG, LABEL_NAMES, SEED, PROJECT_ROOT
from src.data_loader import load_emotion_dataset, load_from_csv
from src.cleaning import clean_dataframe, remove_empty_and_duplicates, validate_labels
from src.preprocessing import TextPreprocessor, encode_labels, compute_class_weights
from src.models import (
    set_seed,
    build_rnn_model,
    compile_model,
    get_callbacks,
)
from src.evaluate import evaluate_predictions, plot_confusion_matrix, plot_training_history


def main():
    set_seed(SEED)
    print("=" * 60)
    print("  EmotionText AI – Entraînement du modèle LSTM")
    print("=" * 60)

    # -------------------------------------------------
    # 1. Chargement des données
    # -------------------------------------------------
    raw_dir = Path(CONFIG["data"]["raw_dir"])
    if (raw_dir / "train.csv").exists():
        print("\n[1] Chargement depuis les CSV locaux ...")
        dfs = load_from_csv()
    else:
        print("\n[1] Téléchargement depuis Hugging Face ...")
        dfs = load_emotion_dataset(save_raw=True)

    # -------------------------------------------------
    # 2. Nettoyage
    # -------------------------------------------------
    print("\n[2] Nettoyage des textes ...")
    cleaned = {}
    total_removed = 0
    for split, df in dfs.items():
        df = clean_dataframe(df, text_col="text")
        df, stats = remove_empty_and_duplicates(df, text_col="text_clean")
        validate_labels(df)
        cleaned[split] = df
        total_removed += stats["n_removed"]
        print(f"  {split:12s} : {stats['n_before']} → {stats['n_after']} "
              f"(retirés : {stats['n_removed']})")

    print(f"  Total messages retirés : {total_removed}")

    # Sauvegarde des données nettoyées
    proc_dir = Path(CONFIG["data"]["processed_dir"])
    proc_dir.mkdir(parents=True, exist_ok=True)
    for split, df in cleaned.items():
        df.to_csv(proc_dir / f"{split}_clean.csv", index=False)

    # -------------------------------------------------
    # 3. Préparation (tokenizer sur le train uniquement)
    # -------------------------------------------------
    print("\n[3] Préparation des séquences ...")
    max_len = CONFIG["preprocessing"]["max_sequence_length"]
    preprocessor = TextPreprocessor(max_sequence_length=max_len)

    X_train = preprocessor.fit_transform(cleaned["train"]["text_clean"].tolist())
    X_val = preprocessor.transform(cleaned["validation"]["text_clean"].tolist())
    X_test = preprocessor.transform(cleaned["test"]["text_clean"].tolist())

    y_train = cleaned["train"]["label"].values
    y_val = cleaned["validation"]["label"].values
    y_test = cleaned["test"]["label"].values

    y_train_oh = encode_labels(y_train)
    y_val_oh = encode_labels(y_val)

    class_weight = compute_class_weights(y_train)

    vocab_size = preprocessor.get_vocab_size()
    print(f"  vocab_size = {vocab_size}, max_len = {max_len}")

    # -------------------------------------------------
    # 4. Construction & entraînement du LSTM
    # -------------------------------------------------
    print("\n[4] Construction du modèle LSTM ...")
    model = build_rnn_model(
        vocab_size=vocab_size,
        max_length=max_len,
        rnn_type="lstm",
    )
    model = compile_model(model)
    model.summary()

    model_path = CONFIG["models"]["best_model"]
    callbacks = get_callbacks(model_path)

    print("\n[5] Entraînement ...")
    start = time.time()
    history = model.fit(
        X_train,
        y_train_oh,
        validation_data=(X_val, y_val_oh),
        epochs=CONFIG["model"]["epochs"],
        batch_size=CONFIG["model"]["batch_size"],
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=1,
    )
    duration = time.time() - start
    print(f"\n  Durée d'entraînement : {duration:.1f} s")

    # -------------------------------------------------
    # 5. Évaluation sur le test (une seule fois)
    # -------------------------------------------------
    print("\n[6] Évaluation finale sur le test set ...")
    # Recharger le meilleur modèle
    best_model = tf.keras.models.load_model(model_path)
    y_pred_proba = best_model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_proba, axis=1)

    metrics = evaluate_predictions(
        y_test, y_pred, title="LSTM – Test set"
    )
    plot_confusion_matrix(
        y_test,
        y_pred,
        title="Matrice de confusion – LSTM (test)",
        save_path=str(Path(CONFIG["reports"]["figures_dir"]) / "cm_lstm_test.png"),
    )
    plot_training_history(
        history,
        save_path=str(Path(CONFIG["reports"]["figures_dir"]) / "history_lstm.png"),
    )

    # -------------------------------------------------
    # 6. Sauvegarde des artefacts
    # -------------------------------------------------
    print("\n[7] Sauvegarde des artefacts ...")
    preprocessor.save(CONFIG["models"]["vocab_file"])

    # Config du modèle pour l'inférence
    model_cfg = {
        "vocab_size": vocab_size,
        "max_sequence_length": max_len,
        "embedding_dim": CONFIG["model"]["embedding_dim"],
        "rnn_units": CONFIG["model"]["rnn_units"],
        "num_classes": len(LABEL_NAMES),
        "label_names": LABEL_NAMES,
        "accuracy_test": metrics["accuracy"],
        "f1_macro_test": metrics["f1_macro"],
    }
    cfg_path = CONFIG["models"]["config_file"]
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(model_cfg, f, indent=2, ensure_ascii=False)
    print(f"  Config sauvegardée → {cfg_path}")

    print("\n✅ Entraînement terminé avec succès.")
    print(f"   Modèle : {model_path}")
    print(f"   Vocab  : {CONFIG['models']['vocab_file']}")


if __name__ == "__main__":
    main()
