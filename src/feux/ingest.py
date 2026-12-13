"""lecture du fichier brut Kaggle (trop gros pour être chargé d'un coup)"""

import logging
from pathlib import Path

import pandas as pd

from feux.sequences import METEO, traiter_morceau

logger = logging.getLogger("feux")

URL_KAGGLE = "https://www.kaggle.com/datasets/firecastrl/us-wildfire-dataset"


def lire_brut(chemin: Path, lignes_par_morceau: int):
    """renvoie un lecteur qui donne le fichier morceau par morceau"""
    chemin = Path(chemin)
    if not chemin.exists():
        raise FileNotFoundError(
            f"{chemin} introuvable. Télécharger Wildfire_Dataset.csv sur {URL_KAGGLE} "
            "et le mettre dans data/raw/"
        )
    return pd.read_csv(chemin, chunksize=lignes_par_morceau, dtype={v: "float32" for v in METEO})


def construire_sequences(chemin: Path, nb_jours: int, jour_ref: int, sequences_par_morceau: int):
    """lit tout le fichier et renvoie une ligne par séquence (avant nettoyage)"""
    # la taille d'un morceau est un multiple de 75 pour ne jamais couper une séquence
    lecteur = lire_brut(chemin, nb_jours * sequences_par_morceau)
    morceaux = []
    for i, morceau in enumerate(lecteur, start=1):
        morceaux.append(traiter_morceau(morceau, nb_jours, jour_ref))
        logger.info("morceau %d traité", i)
    return pd.concat(morceaux, ignore_index=True)
