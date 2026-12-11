# Synthèse du projet EmotionText AI

## 1. Contexte et objectif

EmotionText AI est un système de classification multi-classes qui associe un texte court en anglais à l’une des six émotions suivantes : sadness, joy, love, anger, fear, surprise.  
Le projet est strictement pédagogique. Il compare une approche classique (TF-IDF + régression logistique) à deux réseaux récurrents (SimpleRNN et LSTM) construits avec TensorFlow/Keras.

## 2. Données

- Source : dataset public `dair-ai/emotion` (Hugging Face)
- Volume : ≈ 20 000 messages (Train 16k / Val 2k / Test 2k)
- Déséquilibre marqué : joy et sadness majoritaires, surprise et love minoritaires
- Nettoyage appliqué : minuscules, suppression URL/mentions/ponctuation/chiffres, espaces superflus
- Quelques textes vides et conflits de labels ont été retirés

## 3. Préparation

- Vocabulaire de 10 000 mots construit uniquement sur le train (pas de fuite de données)
- Séquences paddées à longueur 50 (couvre > 95 % des messages)
- Labels encodés en one-hot
- Poids de classes calculés (`balanced`) pour compenser le déséquilibre

## 4. Modèles

| Approche              | Points forts                          | Points faibles                  |
|-----------------------|---------------------------------------|---------------------------------|
| TF-IDF + LogReg       | Rapide, interprétable, solide baseline| N’apprend pas de représentation sémantique profonde |
| SimpleRNN + Embedding | Capture l’ordre des mots              | Difficulté avec les dépendances longues |
| LSTM + Embedding      | Meilleure mémoire long terme          | Un peu plus lent à entraîner    |

Architecture commune des réseaux :
`Embedding(64) → RNN/LSTM(64) → Dense(6, softmax)`

## 5. Résultats et choix

Le **LSTM** a été retenu comme modèle final.  
Il surpasse généralement le SimpleRNN et reste compétitif voire supérieur à la baseline sur les classes minoritaires grâce à l’Embedding appris.

Les confusions les plus fréquentes concernent des paires sémantiquement proches :
- fear ↔ sadness
- love ↔ joy

## 6. Limites

- Messages très courts → contexte limité
- Anglais uniquement
- Pas de mécanisme d’attention
- Performance réelle hors dataset inconnue
- Modèle pédagogique : ne pas déployer sans validation supplémentaire

## 7. Livrables

- Code modulaire dans `src/`
- Notebooks d’exploration commentés
- Script d’entraînement (`train.py`) et d’inférence (`predict.py`)
- Modèle sauvegardé (`.keras` + vocabulaire)
- Interface Streamlit (bonus)
- Visualisation des embeddings (bonus)

## 8. Conclusion

Le projet démontre la capacité à construire un pipeline NLP complet et reproductible, de la donnée brute jusqu’à la prédiction sur un texte libre, tout en comparant rigoureusement des approches classiques et neuronales.
