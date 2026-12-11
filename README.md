# EmotionText AI

**Classification multi-classes d’émotions dans des textes courts**  
Projet pédagogique de Deep Learning / NLP (TensorFlow · Keras · scikit-learn)

---

## 1. Présentation du projet

**EmotionText AI** lit un message court en anglais et le classe automatiquement dans l’une des **6 émotions** suivantes :

| Label | Émotion   |
|-------|-----------|
| 0     | sadness   |
| 1     | joy       |
| 2     | love      |
| 3     | anger     |
| 4     | fear      |
| 5     | surprise  |

Le projet compare trois approches :
1. **Baseline classique** : TF-IDF + Régression logistique
2. **SimpleRNN** + Embedding
3. **LSTM** + Embedding (modèle final retenu)

Le modèle est strictement **pédagogique** : il ne doit pas être présenté comme fiable pour un usage réel en production.

### Objectifs pédagogiques atteints
- Charger, nettoyer et analyser un jeu de données textuelles
- Transformer des textes en séquences numériques (tokenisation, padding)
- Comprendre le rôle de la couche **Embedding**
- Concevoir, entraîner et évaluer un SimpleRNN et un LSTM
- Comparer un réseau récurrent à un modèle classique et analyser les confusions
- Sauvegarder un modèle et l’utiliser pour prédire sur de nouveaux textes
- Organiser un projet de deep learning de façon reproductible

---

## 2. Architecture du projet

```
projet_nlp_emotions/
│
├── README.md                 ← ce fichier
├── requirements.txt          ← dépendances Python
├── .gitignore
│
├── config/
│   └── config.yaml           ← hyperparamètres & chemins (source de vérité)
│
├── data/
│   ├── raw/                  ← CSV téléchargés depuis Hugging Face (jamais modifiés)
│   └── processed/            ← données nettoyées
│
├── notebooks/                ← exploration & expérimentation (un notebook par phase)
│   ├── 01_chargement_nettoyage.ipynb
│   ├── 02_exploration.ipynb
│   ├── 03_preparation_texte.ipynb
│   ├── 04_baseline_tfidf_logreg.ipynb
│   ├── 05_rnn_lstm.ipynb
│   ├── 06_evaluation_comparaison.ipynb
│   └── 07_bonus_embeddings_mlflow.ipynb
│
├── src/                      ← code réutilisable (production-like)
│   ├── __init__.py
│   ├── config.py             ← charge config.yaml
│   ├── data_loader.py        ← chargement Hugging Face → DataFrames
│   ├── cleaning.py           ← règles de nettoyage de texte
│   ├── preprocessing.py      ← tokenisation, padding, class weights
│   ├── models.py             ← architectures (TF-IDF, SimpleRNN, LSTM)
│   ├── train.py              ← script d’entraînement complet
│   ├── evaluate.py           ← métriques, matrices de confusion, courbes
│   └── predict.py            ← inférence sur un texte libre
│
├── models/                   ← artefacts sauvegardés
│   ├── best_model.keras      ← meilleur LSTM
│   ├── simple_rnn.keras
│   ├── tfidf_logreg.joblib
│   ├── vocab.json            ← vocabulaire + max_len
│   └── config.json
│
├── reports/
│   ├── figures/              ← graphiques générés
│   └── synthese.md           ← synthèse écrite (1-2 pages)
│
└── app_streamlit.py          ← BONUS : interface web
```

> **Principe** : les notebooks servent à explorer et expérimenter.  
> Le code réutilisable vit dans `src/`. Les résultats (modèles, figures) vont dans `models/` et `reports/`.

---

## 3. Dataset

- **Source** : [dair-ai/emotion](https://huggingface.co/datasets/dair-ai/emotion) (Hugging Face)
- **Taille** : ≈ 20 000 messages courts en anglais
- **Splits** : Train 16 000 / Validation 2 000 / Test 2 000
- **Colonnes** : `text` (str), `label` (int 0-5)
- Le jeu de **test** n’est utilisé **qu’une seule fois**, pour l’évaluation finale.

---

## 4. Installation et lancement

### 4.1 Prérequis
- Python 3.10 ou 3.11 recommandé
- (optionnel) GPU avec CUDA pour accélérer l’entraînement

### 4.2 Installation

```bash
# Cloner / se placer dans le dossier du projet
cd projet_nlp_emotions

# Créer un environnement virtuel (recommandé)
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows

# Installer les dépendances
pip install -r requirements.txt
```

### 4.3 Lancer les notebooks (exploration)

```bash
jupyter notebook notebooks/
# ou
jupyter lab notebooks/
```

**Ordre recommandé** :
1. `01_chargement_nettoyage.ipynb` → charge le dataset + nettoie
2. `02_exploration.ipynb` → répartition, longueurs, wordclouds
3. `03_preparation_texte.ipynb` → tokenisation + padding
4. `04_baseline_tfidf_logreg.ipynb` → baseline
5. `05_rnn_lstm.ipynb` → SimpleRNN + LSTM
6. `06_evaluation_comparaison.ipynb` → comparaison finale
7. `07_bonus_embeddings_mlflow.ipynb` → visualisation embeddings + MLflow

> **Note** : au premier lancement du notebook 01, le dataset est téléchargé depuis Hugging Face  
> et sauvegardé dans `data/raw/`. Les fois suivantes, les CSV locaux sont utilisés.

### 4.4 Entraînement via script (reproductible)

```bash
# Depuis la racine du projet
python -m src.train
```

Ce script enchaîne automatiquement :
chargement → nettoyage → preprocessing → entraînement LSTM → évaluation → sauvegarde.

### 4.5 Prédiction sur un nouveau texte

```bash
# Mode démonstration (un exemple par émotion)
python -m src.predict

# Texte libre
python -m src.predict "I am feeling so lonely today"
```

### 4.6 Interface Streamlit (bonus)

```bash
streamlit run app_streamlit.py
```

Ouvre une page web où vous pouvez saisir un texte et voir l’émotion prédite + les 6 probabilités.

---

## 5. Pipeline technique (résumé)

### 5.1 Nettoyage (`src/cleaning.py`)
Ordre strict :
1. Minuscules
2. Suppression des URL
3. Suppression des mentions (@user)
4. Suppression ponctuation + chiffres
5. Espaces superflus

### 5.2 Préparation (`src/preprocessing.py`)
- Vocabulaire construit **uniquement sur le train** (évite la fuite de données)
- Taille de vocabulaire : 10 000 mots + token `<OOV>`
- Padding / truncation à `max_sequence_length = 50`
- Labels one-hot + `class_weight` (gestion du déséquilibre)

### 5.3 Modèles (`src/models.py`)

**Baseline**  
`TfidfVectorizer (1-2 grams) → LogisticRegression (balanced)`

**Réseaux récurrents** (architecture commune)  
```
Embedding(vocab_size, 64) → SimpleRNN/LSTM(64) → Dense(6, softmax)
```
- Loss : `categorical_crossentropy`
- Optimiseur : Adam (lr=0.001)
- Callbacks : EarlyStopping + ModelCheckpoint

### 5.4 Évaluation
- Métriques : Accuracy, F1-macro, F1-weighted, classification report
- Matrices de confusion normalisées
- Analyse d’exemples bien / mal classés

---

## 6. Résultats attendus (ordre de grandeur)

| Modèle              | Accuracy (test) | F1-macro |
|---------------------|-----------------|----------|
| TF-IDF + LogReg     | ~0.85–0.88      | ~0.82–0.86 |
| SimpleRNN           | ~0.80–0.86      | ~0.78–0.84 |
| **LSTM (retenu)**   | **~0.88–0.92**  | **~0.86–0.90** |

*(Les valeurs exactes dépendent de l’aléa et de la machine. Relancer plusieurs fois et noter les résultats.)*

**Confusions fréquentes** : fear ↔ sadness, love ↔ joy (émotions sémantiquement proches).

---

## 7. Bonus réalisés

| Bonus                          | Fichier / emplacement                     |
|--------------------------------|-------------------------------------------|
| Interface Streamlit            | `app_streamlit.py`                        |
| Visualisation des Embeddings   | Notebook `07_bonus_embeddings_mlflow.ipynb` |
| Suivi d’expériences MLflow     | Même notebook (squelette prêt)            |
| Optimisation d’hyperparamètres | Via `config/config.yaml` + re-train       |

---

## 8. Comment expliquer le projet (guide de soutenance)

1. **Contexte** : pourquoi classer des émotions ? (modération, support client, etc.)
2. **Données** : source, taille, déséquilibre, nettoyage
3. **Baseline** : TF-IDF capture les n-grammes, LogReg est rapide et interprétable
4. **Embedding** : chaque mot devient un vecteur dense appris ; les mots proches sémantiquement se rapprochent dans l’espace
5. **SimpleRNN vs LSTM** : le LSTM gère mieux les dépendances longues grâce à ses portes (forget / input / output)
6. **Choix finaux** : class_weight, EarlyStopping, max_len=50, embedding_dim=64
7. **Limites** : données courtes, anglais seulement, pas d’attention, modèle pédagogique
8. **Reproductibilité** : config.yaml + scripts + artefacts sauvegardés

---

## 9. Structure des tickets / suivi (Jira – exemple)

**Epic 1 – Données**  
- Ticket : Charger le dataset HF et convertir en DataFrames  
- Ticket : Implémenter et tester cleaning.py  
- Ticket : Explorer répartition et longueurs  

**Epic 2 – Préparation & Baseline**  
- Ticket : Tokenizer + padding (train only)  
- Ticket : Baseline TF-IDF + LogReg  

**Epic 3 – Deep Learning**  
- Ticket : Architecture commune Embedding + RNN  
- Ticket : Entraîner SimpleRNN et LSTM avec callbacks  
- Ticket : Comparaison et choix du modèle final  

**Epic 4 – Déploiement & Doc**  
- Ticket : train.py + predict.py  
- Ticket : README + synthèse  
- Ticket : (Bonus) Streamlit + visualisation embeddings  

---

## 10. Fichiers de configuration importants

### `config/config.yaml`
Tous les hyperparamètres y sont centralisés.  
Modifier ce fichier puis relancer `python -m src.train` pour tester une nouvelle configuration.

### Reproductibilité
- Seed fixée (`SEED = 42`)
- Vocabulaire et max_len sauvegardés avec le modèle
- Même pipeline de nettoyage en entraînement et en inférence

---

## 11. Auteurs & licence

Projet pédagogique individuel – Novembre / Décembre 2026.  
Données : dataset public `dair-ai/emotion` (Hugging Face).  

---

**Bon courage pour la soutenance !**  
Si vous avez suivi l’ordre des notebooks et lancé `python -m src.train`,  
vous avez un projet complet, modulaire et reproductible.
