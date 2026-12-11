

import pandas as pd
from datasets import load_dataset
from pathlib import Path

from src.config import CONFIG, LABEL_NAMES, PROJECT_ROOT


def load_emotion_dataset(save_raw: bool = True) -> dict:
    
    ds = load_dataset(CONFIG["data"]["dataset_name"])
    dataframes = {}
    for split in ["train", "validation", "test"]:
        df = ds[split].to_pandas()
        
        df["emotion"] = df["label"].map(LABEL_NAMES)
        dataframes[split] = df
    if save_raw:
        raw_dir = Path(CONFIG["data"]["raw_dir"])
        raw_dir.mkdir(parents=True, exist_ok=True)
        for split, df in dataframes.items():
            path = raw_dir / f"{split}.csv"
            df.to_csv(path, index=False)
            

    return dataframes


def load_from_csv(raw_dir: str = None) -> dict:
    
    if raw_dir is None:
        raw_dir = Path(CONFIG["data"]["raw_dir"])
    else:
        raw_dir = Path(raw_dir)

    dataframes = {}
    for split in ["train", "validation", "test"]:
        path = raw_dir / f"{split}.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"Fichier {path} introuvable."
            )
        df = pd.read_csv(path)
        dataframes[split] = df
        

    return dataframes


if __name__ == "__main__":
    
    dfs = load_emotion_dataset(save_raw=True)
    print("\nExemple de lignes (train) :")
    print(dfs["train"].head(3))
