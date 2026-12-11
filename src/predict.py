"""
Script et fonctions d'inférence.
Charge le modèle Keras + le preprocessor et prédit l'émotion d'un texte libre.
"""

import argparse
import json
import numpy as np
import tensorflow as tf
from pathlib import Path

from src.config import CONFIG, LABEL_NAMES, PROJECT_ROOT
from src.cleaning import clean_text
from src.preprocessing import TextPreprocessor


def load_artifacts(
    model_path: str = None,
    vocab_path: str = None,
):
    """
    Charge le modèle Keras et le preprocessor sauvegardés.

    Returns:
        (model, preprocessor)
    """
    model_path = model_path or CONFIG["models"]["best_model"]
    vocab_path = vocab_path or CONFIG["models"]["vocab_file"]

    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Modèle introuvable : {model_path}\n"
            "Lancez d'abord l'entraînement (train.py ou notebook 05)."
        )
    if not Path(vocab_path).exists():
        raise FileNotFoundError(f"Vocabulaire introuvable : {vocab_path}")

    model = tf.keras.models.load_model(model_path)
    preprocessor = TextPreprocessor.load(vocab_path)
    return model, preprocessor


def predict_text(
    text: str,
    model=None,
    preprocessor=None,
    return_proba: bool = True,
) -> dict:
    """
    Prédit l'émotion d'un texte libre.

    Args:
        text: message à analyser
        model / preprocessor: optionnels (chargés automatiquement si absents)
        return_proba: si True, retourne aussi les 6 probabilités

    Returns:
        {
            "text": texte original,
            "text_clean": texte nettoyé,
            "emotion": nom de l'émotion prédite,
            "label": entier 0-5,
            "probabilities": {emotion: proba, ...}  (si return_proba=True)
        }
    """
    # Validation basique
    if text is None or not isinstance(text, str) or text.strip() == "":
        return {
            "error": "Texte invalide ou vide. Veuillez fournir une chaîne non vide.",
            "emotion": None,
            "label": None,
        }

    if model is None or preprocessor is None:
        model, preprocessor = load_artifacts()

    # Nettoyage + transformation
    cleaned = clean_text(text)
    if cleaned == "":
        return {
            "error": "Après nettoyage le texte est vide (que de la ponctuation / chiffres ?).",
            "emotion": None,
            "label": None,
        }

    X = preprocessor.transform([cleaned])
    proba = model.predict(X, verbose=0)[0]          # shape (6,)
    pred_label = int(np.argmax(proba))
    pred_emotion = LABEL_NAMES[pred_label]

    result = {
        "text": text,
        "text_clean": cleaned,
        "emotion": pred_emotion,
        "label": pred_label,
    }
    if return_proba:
        result["probabilities"] = {
            LABEL_NAMES[i]: float(proba[i]) for i in range(len(LABEL_NAMES))
        }
    return result


def main():
    """Point d'entrée en ligne de commande."""
    parser = argparse.ArgumentParser(
        description="Prédit l'émotion d'un texte court (EmotionText AI)"
    )
    parser.add_argument(
        "text",
        nargs="?",
        default=None,
        help="Texte à analyser (sinon mode interactif)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Chemin vers le fichier .keras",
    )
    parser.add_argument(
        "--vocab",
        default=None,
        help="Chemin vers vocab.json",
    )
    args = parser.parse_args()

    model, preprocessor = load_artifacts(args.model, args.vocab)

    # Quelques exemples de démonstration (un par émotion)
    demo_texts = [
        "I feel so lonely and depressed today",
        "This is the happiest day of my life!",
        "I love you more than anything in the world",
        "I am so angry at what you did",
        "I am terrified of the dark",
        "Wow I cannot believe this surprise!",
    ]

    if args.text:
        texts = [args.text]
    else:
        print("Mode démonstration – un message par émotion :\n")
        texts = demo_texts

    for t in texts:
        res = predict_text(t, model=model, preprocessor=preprocessor)
        if "error" in res:
            print(f"❌ {res['error']}")
            continue
        print(f"Texte     : {res['text']}")
        print(f"Nettoyé   : {res['text_clean']}")
        print(f"Émotion   : {res['emotion'].upper()} (label {res['label']})")
        print("Probabilités :")
        for emo, p in sorted(res["probabilities"].items(), key=lambda x: -x[1]):
            bar = "█" * int(p * 20)
            print(f"  {emo:10s} {p:.3f} {bar}")
        print("-" * 50)


if __name__ == "__main__":
    main()
