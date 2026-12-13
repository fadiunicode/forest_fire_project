"""passage du fichier brut (une ligne par jour) au tableau des séquences (une ligne par séquence)

le fichier contient 126 799 séquences de 75 jours qui se suivent. les séquences avec ignition
sont étiquetées Yes à partir du jour 60, donc on décrit chaque séquence par la météo du jour 60
et par des moyennes sur les 7 et 30 jours d'avant
"""

import numpy as np
import pandas as pd

# les 15 variables météo du fichier
METEO = [
    "pr",
    "rmax",
    "rmin",
    "sph",
    "srad",
    "tmmn",
    "tmmx",
    "vs",
    "bi",
    "fm100",
    "fm1000",
    "erc",
    "etr",
    "pet",
    "vpd",
]
I_PLUIE = METEO.index("pr")  # position de la pluie dans la liste

# au dessus de ce seuil c'est le code 32767 utilisé pour les valeurs manquantes
SEUIL_MANQUANT = 30000


def traiter_morceau(morceau: pd.DataFrame, nb_jours: int = 75, jour_ref: int = 60) -> pd.DataFrame:
    """transforme un morceau du fichier (une ligne par jour) en une ligne par séquence"""
    if len(morceau) % nb_jours != 0:
        raise ValueError(f"le morceau doit contenir un multiple de {nb_jours} lignes")
    nb_seq = len(morceau) // nb_jours

    # on range les données en "cube" : séquence x jour x variable
    # copy=True car on va modifier le tableau juste après (les 32767)
    # ça marche parce que les 75 jours d'une séquence sont des lignes qui se suivent
    X = morceau[METEO].to_numpy(dtype="float32", copy=True)
    X = X.reshape(nb_seq, nb_jours, len(METEO))
    X[X > SEUIL_MANQUANT] = np.nan

    # étiquettes rangées en tableau séquence x jour (True si "Yes")
    etiquettes = (morceau["Wildfire"].to_numpy() == "Yes").reshape(nb_seq, nb_jours)

    # aucun Yes ne doit apparaître avant le jour de référence
    if etiquettes[:, :jour_ref].any():
        raise ValueError(f"une séquence a un Yes avant le jour {jour_ref}")

    # une ligne par séquence avec les infos du jour de référence
    # [jour_ref::nb_jours] prend les lignes 60, 135, 210... (le jour 60 de chaque séquence)
    seq = pd.DataFrame(
        {
            "latitude": morceau["latitude"].to_numpy()[jour_ref::nb_jours],
            "longitude": morceau["longitude"].to_numpy()[jour_ref::nb_jours],
            "date_ref": morceau["datetime"].to_numpy()[jour_ref::nb_jours],
            "ignition": etiquettes[:, jour_ref].astype(int),
        }
    )

    # météo du jour de référence
    for j, v in enumerate(METEO):
        seq[v] = X[:, jour_ref, j]

    # historique : moyennes sur les 7 et les 30 jours AVANT le jour de référence
    # (jours 53 à 59 et 30 à 59, le jour 60 n'est pas inclus)
    # s'il manque un seul jour la moyenne vaut NaN et la séquence sera retirée par nettoyer()
    for n in [7, 30]:
        historique = X[:, jour_ref - n : jour_ref, :]
        for j, v in enumerate(METEO):
            seq[f"{v}_moy{n}j"] = historique[:, :, j].mean(axis=1)
        # pour la pluie le cumul a plus de sens que la moyenne
        seq[f"pr_cumul{n}j"] = historique[:, :, I_PLUIE].sum(axis=1)

    # nombre de jours secs (moins de 1 mm de pluie) sur les 30 derniers jours
    pluie_30j = X[:, jour_ref - 30 : jour_ref, I_PLUIE]
    jours_secs = (pluie_30j < 1).sum(axis=1).astype(float)
    # NaN < 1 donne False : un jour manquant serait compté comme "pas sec", donc NaN
    jours_secs[np.isnan(pluie_30j).any(axis=1)] = np.nan
    seq["jours_secs_30j"] = jours_secs

    return seq


def nettoyer(seq: pd.DataFrame) -> pd.DataFrame:
    """doublons, passage en degrés Celsius et séquences incomplètes"""
    df = seq.copy()

    # il y a 14 séquences en double dans le fichier
    df = df.drop_duplicates()

    # températures kelvin -> degrés Celsius
    for col in df.columns:
        if col.startswith("tmmn") or col.startswith("tmmx"):
            df[col] = df[col] - 273.15

    # les séquences avec un ancien 32767 n'ont pas toute leur météo : on les enlève
    return df.dropna().reset_index(drop=True)
