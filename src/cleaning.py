"""
Module de nettoyage de texte.
Règles appliquées dans l'ordre :
1. Minuscules
2. Suppression des URL
3. Suppression des mentions (@user)
4. Suppression de la ponctuation et des chiffres
5. Suppression des espaces superflus
"""

import re
import pandas as pd


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""

    text = text.lower()
    
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    
    text = re.sub(r"@\w+", " ", text)

    text = re.sub(r"[^a-z\s]", " ", text)

    
    text = re.sub(r"\s+", " ", text).strip()

    return text


def clean_dataframe(df: pd.DataFrame, text_col: str = "text") -> pd.DataFrame:
    df = df.copy()
    df["text_clean"] = df[text_col].astype(str).apply(clean_text)
    return df


def remove_empty_and_duplicates(df: pd.DataFrame, text_col: str = "text_clean") -> tuple:
    
    n_before = len(df)

    
    mask_empty = df[text_col].str.strip() == ""
    n_empty = mask_empty.sum()
    df = df[~mask_empty].copy()

    
    n_dup = df.duplicated(subset=[text_col, "label"]).sum()
    df = df.drop_duplicates(subset=[text_col, "label"], keep="first")

    
    conflicting = df.groupby(text_col)["label"].nunique()
    conflicting_texts = conflicting[conflicting > 1].index
    n_conflict = df[text_col].isin(conflicting_texts).sum()
    df = df[~df[text_col].isin(conflicting_texts)].copy()

    stats = {
        "n_before": n_before,
        "n_empty": int(n_empty),
        "n_duplicates": int(n_dup),
        "n_conflicts": int(n_conflict),
        "n_after": len(df),
        "n_removed": n_before - len(df),
    }
    return df, stats


def validate_labels(df: pd.DataFrame, label_col: str = "label") -> bool:
    
    min_lab = df[label_col].min()
    max_lab = df[label_col].max()
    if min_lab < 0 or max_lab > 5:
        raise ValueError(f"Labels hors plage [0, 5] : min={min_lab}, max={max_lab}")
    return True
