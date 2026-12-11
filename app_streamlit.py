"""
Bonus : Interface Streamlit pour EmotionText AI
Lancement : streamlit run app_streamlit.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import pandas as pd
import numpy as np

from src.predict import load_artifacts, predict_text
from src.config import LABEL_NAMES

st.set_page_config(
    page_title="EmotionText AI",
    page_icon="💬",
    layout="centered",
)

st.title("💬 EmotionText AI")
st.markdown(
    "Analysez l'émotion d'un texte court (anglais).  \n"
    "Le modèle LSTM prédit parmi 6 émotions : "
    "sadness, joy, love, anger, fear, surprise."
)

# Chargement lazy des artefacts
@st.cache_resource
def get_model():
    try:
        model, preprocessor = load_artifacts()
        return model, preprocessor, None
    except Exception as e:
        return None, None, str(e)

model, preprocessor, error = get_model()

if error:
    st.error(
        f"Impossible de charger le modèle.\n\n"
        f"Erreur : {error}\n\n"
        "Lancez d'abord l'entraînement :\n"
        "`python -m src.train` ou exécutez le notebook 05."
    )
    st.stop()

# Zone de saisie
text = st.text_area(
    "Entrez un message en anglais :",
    height=120,
    placeholder="Ex: I feel so happy today!",
)

col1, col2 = st.columns([1, 3])
with col1:
    predict_btn = st.button("Prédire", type="primary")

if predict_btn:
    if not text or not text.strip():
        st.warning("Veuillez saisir un texte.")
    else:
        with st.spinner("Analyse en cours..."):
            result = predict_text(text, model=model, preprocessor=preprocessor)

        if "error" in result:
            st.error(result["error"])
        else:
            st.success(f"**Émotion prédite : {result['emotion'].upper()}**")

            # Probabilités
            probs = result["probabilities"]
            df_probs = pd.DataFrame({
                "Émotion": list(probs.keys()),
                "Probabilité": list(probs.values()),
            }).sort_values("Probabilité", ascending=False)

            st.subheader("Distribution des probabilités")
            st.bar_chart(df_probs.set_index("Émotion"))

            # Tableau détaillé
            st.dataframe(
                df_probs.style.format({"Probabilité": "{:.2%}"}),
                use_container_width=True,
                hide_index=True,
            )

            with st.expander("Détails techniques"):
                st.write(f"Texte original : `{result['text']}`")
                st.write(f"Texte nettoyé  : `{result['text_clean']}`")
                st.write(f"Label numérique : {result['label']}")

st.markdown("---")
st.caption(
    "Projet pédagogique EmotionText AI – Ne pas utiliser en production.  \n"
    "Modèle : LSTM + Embedding (TensorFlow / Keras)"
)
