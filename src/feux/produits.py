"""Fonctions des produits TP5, partagées par l'application et les tests."""

import numpy as np
import pandas as pd

from feux.train import VARIABLES_KMEANS, preparer_kmeans


def verifier_entrees(df: pd.DataFrame, variables: list[str]) -> pd.DataFrame:
    manque = sorted(set(variables) - set(df.columns))
    if manque:
        raise ValueError("Colonnes manquantes : " + ", ".join(manque))
    valeurs = df[variables].apply(pd.to_numeric, errors="raise")
    if valeurs.empty or not np.isfinite(valeurs.to_numpy()).all():
        raise ValueError("Données vides, manquantes ou infinies")
    if (valeurs.abs() == 32767).any().any():
        raise ValueError("Code manquant gridMET 32767 interdit")
    for col in variables:
        if col.startswith(("pr", "vs", "vpd", "erc", "fm", "jours_secs")):
            if (valeurs[col] < 0).any():
                raise ValueError(f"{col} doit être positif ou nul")
        if col.startswith(("rmin", "rmax", "fm")) and (valeurs[col] > 100).any():
            raise ValueError(f"{col} doit être entre 0 et 100 %")
        if col.startswith("tmm") and not valeurs[col].between(-90, 65).all():
            raise ValueError(f"{col} attend une température en °C")
    return valeurs


def predire(df, modele, seuil):
    valeurs = verifier_entrees(df, list(modele.feature_names_in_))
    sortie = df.copy()
    sortie["score_ignition"] = modele.predict_proba(valeurs)[:, 1]
    sortie["decision"] = (sortie.score_ignition >= seuil).astype(int)
    return sortie


def affecter(df, modele):
    return modele.predict(preparer_kmeans(verifier_entrees(df, VARIABLES_KMEANS)))


def indicateurs(df):
    return {
        "sequences": len(df),
        "part_ignition": float(df.ignition.mean()),
        "temperature_moyenne_c": float(df.tmmx.mean()),
        "pluie_30j_mm": float(df.pr_cumul30j.mean()),
    }


def part_par_mois(df):
    """Part descriptive des ignitions du jeu, en %, pas une fréquence de terrain."""
    return df.groupby(df.date_ref.str[:7]).ignition.mean() * 100


def profils_climatiques(df, modele):
    groupes = affecter(df, modele)
    profils = df.groupby(groupes)[VARIABLES_KMEANS].mean().round(2)
    ordre = profils["tmmx"].sort_values().index
    noms = {g: f"Intermédiaire {i}" for i, g in enumerate(ordre)}
    noms[ordre[0]] = "Frais et humide"
    noms[ordre[-1]] = "Chaud et sec"
    if len(ordre) == 3:
        noms[ordre[1]] = "Intermédiaire"
    profils.insert(0, "nom", [noms[g] for g in profils.index])
    profils["effectif"] = pd.Series(groupes).value_counts().reindex(profils.index).to_numpy()
    profils["part_ignition"] = df.groupby(groupes).ignition.mean()
    return profils, noms, groupes
