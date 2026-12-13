"""choix des variables, découpage par mois et seuil de décision"""

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import GroupShuffleSplit

# colonnes qu'on ne donne jamais au modèle :
# la cible, la date et la position (biais d'échantillonnage, voir le rapport),
# et les moyennes de pluie qui sont juste le cumul divisé par 7 ou 30
A_RETIRER = ["ignition", "date_ref", "latitude", "longitude", "pr_moy7j", "pr_moy30j"]


def liste_variables(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in A_RETIRER]


def decouper_par_mois(df: pd.DataFrame, part_test: float, graine: int):
    """toutes les séquences d'un même mois vont du même côté

    deux séquences proches dans le temps ont presque le même historique : si on les sépare
    entre train et test le modèle peut les reconnaître et le score est trop optimiste
    """
    mois = df["date_ref"].str[:7]
    decoupe = GroupShuffleSplit(n_splits=1, test_size=part_test, random_state=graine)
    idx_train, idx_test = next(decoupe.split(df, groups=mois))
    return df.iloc[idx_train], df.iloc[idx_test]


def meilleur_seuil(y_vrai, proba) -> float:
    """seuil de probabilité qui donne le meilleur F1"""
    precision, rappel, seuils = precision_recall_curve(y_vrai, proba)
    f1 = 2 * precision * rappel / (precision + rappel + 1e-12)  # 1e-12 évite une division par 0
    return float(seuils[np.argmax(f1[:-1])])  # le dernier point de la courbe n'a pas de seuil
