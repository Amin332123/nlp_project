"""
Préparation des textes pour les modèles de deep learning :
- Tokenisation + vocabulaire (construit UNIQUEMENT sur le train)
- Conversion en séquences numériques
- Padding
- Encodage one-hot des labels
- Calcul des poids de classes (pour gérer le déséquilibre)
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical

from src.config import CONFIG, NUM_CLASSES, SEED


class TextPreprocessor:
    """
    Classe réutilisable qui encapsule toute la pipeline de preprocessing.
    On l'entraîne (fit) uniquement sur le train, puis on transforme train/val/test.
    """

    def __init__(
        self,
        max_vocab_size: int = None,
        max_sequence_length: int = None,
        oov_token: str = None,
    ):
        cfg = CONFIG["preprocessing"]
        self.max_vocab_size = max_vocab_size or cfg["max_vocab_size"]
        self.max_sequence_length = max_sequence_length or cfg["max_sequence_length"]
        self.oov_token = oov_token or cfg["oov_token"]
        self.padding = cfg["padding"]
        self.truncating = cfg["truncating"]

        self.tokenizer = Tokenizer(
            num_words=self.max_vocab_size,
            oov_token=self.oov_token,
            filters="",          # on a déjà nettoyé, on ne retire plus rien
        )
        self.is_fitted = False

    def fit(self, texts: list):
        """
        Construit le vocabulaire à partir des textes d'entraînement UNIQUEMENT.
        (évite la fuite de données)
        """
        self.tokenizer.fit_on_texts(texts)
        self.is_fitted = True
        print(f"Vocabulaire construit : {len(self.tokenizer.word_index)} mots uniques")
        print(f"  → on conserve les {self.max_vocab_size} plus fréquents")

    def texts_to_sequences(self, texts: list) -> list:
        """Convertit une liste de textes en listes d'entiers."""
        if not self.is_fitted:
            raise RuntimeError("Appelez d'abord .fit() sur les données d'entraînement.")
        return self.tokenizer.texts_to_sequences(texts)

    def pad(self, sequences: list) -> np.ndarray:
        """Applique le padding / truncation à une longueur fixe."""
        return pad_sequences(
            sequences,
            maxlen=self.max_sequence_length,
            padding=self.padding,
            truncating=self.truncating,
        )

    def transform(self, texts: list) -> np.ndarray:
        """Pipeline complète : textes → séquences paddées."""
        seqs = self.texts_to_sequences(texts)
        return self.pad(seqs)

    def fit_transform(self, texts: list) -> np.ndarray:
        """fit + transform en une seule étape (pour le train)."""
        self.fit(texts)
        return self.transform(texts)

    def get_vocab_size(self) -> int:
        """Taille réelle du vocabulaire utilisé (min entre max_vocab et mots trouvés)."""
        return min(self.max_vocab_size, len(self.tokenizer.word_index) + 1)

    def save(self, path: str):
        """Sauvegarde le tokenizer + la longueur max dans un JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "word_index": self.tokenizer.word_index,
            "max_vocab_size": self.max_vocab_size,
            "max_sequence_length": self.max_sequence_length,
            "oov_token": self.oov_token,
            "padding": self.padding,
            "truncating": self.truncating,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"Preprocessor sauvegardé → {path}")

    @classmethod
    def load(cls, path: str) -> "TextPreprocessor":
        """Recharge un preprocessor précédemment sauvegardé."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        obj = cls(
            max_vocab_size=data["max_vocab_size"],
            max_sequence_length=data["max_sequence_length"],
            oov_token=data["oov_token"],
        )
        obj.tokenizer.word_index = data["word_index"]
        # reconstruire index_word
        obj.tokenizer.index_word = {v: k for k, v in data["word_index"].items()}
        obj.is_fitted = True
        return obj


def encode_labels(labels: np.ndarray, num_classes: int = NUM_CLASSES) -> np.ndarray:
    """Encode les labels entiers en one-hot (nécessaire pour categorical_crossentropy)."""
    return to_categorical(labels, num_classes=num_classes)


def compute_class_weights(labels: np.ndarray) -> dict:
    """
    Calcule les poids de classes pour compenser le déséquilibre.
    Retourne un dict {classe: poids} utilisable dans model.fit(..., class_weight=...).
    """
    classes = np.unique(labels)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=labels,
    )
    class_weight = {int(c): float(w) for c, w in zip(classes, weights)}
    print("Poids de classes calculés :")
    for c, w in class_weight.items():
        print(f"  classe {c}: {w:.3f}")
    return class_weight
