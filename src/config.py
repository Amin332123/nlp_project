"""
Module de configuration centralisée.
Charge le fichier config/config.yaml et expose les paramètres sous forme d'objets simples.
"""

import os
from pathlib import Path
import yaml

# Racine du projet (deux niveaux au-dessus de ce fichier : src/ -> projet/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(config_path: str | None = None) -> dict:
    """
    Charge le fichier YAML de configuration.

    Args:
        config_path: chemin relatif ou absolu vers config.yaml.
                     Par défaut : config/config.yaml à la racine du projet.

    Returns:
        dict contenant toute la configuration.
    """
    if config_path is None:
        config_pa
        th = PROJECT_ROOT / "config" / "config.yaml"
    else:
        config_path = Path(config_path)

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Convertir les chemins relatifs en chemins absolus par rapport à PROJECT_ROOT
    for section in ["data", "models", "reports"]:
        if section in config:
            for key, value in config[section].items():
                if isinstance(value, str) and not os.path.isabs(value):
                    config[section][key] = str(PROJECT_ROOT / value)

    return config


# Chargement unique au moment de l'import (pratique pour les scripts)
CONFIG = load_config()

# Raccourcis pratiques
LABEL_NAMES = CONFIG["labels"]          # {0: "sadness", ...}
NUM_CLASSES = len(LABEL_NAMES)
SEED = CONFIG["seed"]
