"""
Définition des architectures de modèles :
- Baseline : TF-IDF + Logistic Regression (scikit-learn)
- SimpleRNN
- LSTM
Tous les réseaux partagent la même structure de base :
Embedding → Couche récurrente → Dense(softmax)
"""

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import joblib
from pathlib import Path

from src.config import CONFIG, NUM_CLASSES, SEED


def set_seed(seed: int = SEED):
    """Fixe les graines pour la reproductibilité."""
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def build_tfidf_logreg() -> Pipeline:
    """
    Pipeline classique TF-IDF + régression logistique.
    Les poids de classes seront passés au moment de l'entraînement.
    """
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 2),      # unigrammes + bigrammes
            min_df=2,
            max_df=0.95,
        )),
        ("clf", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",  # gère déjà le déséquilibre
            random_state=SEED,
            solver="lbfgs",
            multi_class="multinomial",
        )),
    ])
    return pipe


def build_rnn_model(
    vocab_size: int,
    max_length: int,
    embedding_dim: int = None,
    rnn_units: int = None,
    dropout: float = None,
    rnn_type: str = "lstm",          # "simple" ou "lstm"
) -> tf.keras.Model:
    """
    Construit un modèle récurrent (SimpleRNN ou LSTM) avec la même architecture.

    Architecture :
        Input (séquence d'entiers)
        → Embedding (apprentissage de vecteurs de mots)
        → SimpleRNN / LSTM
        → Dropout (régularisation)
        → Dense(num_classes, softmax)

    Args:
        vocab_size: taille du vocabulaire (+1 pour le padding 0)
        max_length: longueur des séquences paddées
        embedding_dim: dimension des vecteurs de mots
        rnn_units: nombre d'unités dans la couche récurrente
        dropout: taux de dropout
        rnn_type: "simple" pour SimpleRNN, "lstm" pour LSTM
    """
    cfg = CONFIG["model"]
    embedding_dim = embedding_dim or cfg["embedding_dim"]
    rnn_units = rnn_units or cfg["rnn_units"]
    dropout = dropout or cfg["dropout"]

    model = models.Sequential(name=f"{rnn_type.upper()}_EmotionClassifier")

    # 1. Couche Embedding : transforme chaque entier en un vecteur dense
    #    mask_zero=True permet d'ignorer les 0 de padding
    model.add(layers.Embedding(
        input_dim=vocab_size,
        output_dim=embedding_dim,
        input_length=max_length,
        mask_zero=True,
        name="embedding",
    ))

    # 2. Couche récurrente
    if rnn_type.lower() == "simple":
        model.add(layers.SimpleRNN(
            units=rnn_units,
            dropout=dropout,
            recurrent_dropout=0.0,   # souvent instable, on laisse à 0
            name="simple_rnn",
        ))
    else:
        model.add(layers.LSTM(
            units=rnn_units,
            dropout=dropout,
            recurrent_dropout=0.0,
            name="lstm",
        ))

    # 3. Couche de sortie multi-classes
    model.add(layers.Dense(NUM_CLASSES, activation="softmax", name="output"))

    return model


def compile_model(model: tf.keras.Model, learning_rate: float = None) -> tf.keras.Model:
    """
    Compile le modèle avec :
    - optimiseur Adam
    - loss categorical_crossentropy (labels one-hot)
    - métrique accuracy
    """
    lr = learning_rate or CONFIG["model"]["learning_rate"]
    model.compile(
        optimizer=optimizers.Adam(learning_rate=lr),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def get_callbacks(model_path: str, patience: int = None):
    """
    Retourne les callbacks utiles :
    - ModelCheckpoint : sauvegarde le meilleur modèle (val_accuracy)
    - EarlyStopping : arrête si plus d'amélioration
    """
    patience = patience or CONFIG["model"]["patience"]
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)

    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=model_path,
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1,
    )
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=patience,
        restore_best_weights=True,
        verbose=1,
    )
    return [checkpoint, early_stop]


def save_sklearn_model(pipe: Pipeline, path: str):
    """Sauvegarde un modèle scikit-learn avec joblib."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, path)
    print(f"Modèle sklearn sauvegardé → {path}")


def load_sklearn_model(path: str) -> Pipeline:
    """Charge un modèle scikit-learn."""
    return joblib.load(path)
