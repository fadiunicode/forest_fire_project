import pandas as pd
import numpy as np

# les 15 variables météo du fichier 
METEO = ["pr", "rmax", "rmin", "sph", "srad", "tmmn", "tmmx", "vs",
         "bi", "fm100", "fm1000", "erc", "etr", "pet", "vpd"]
i_pluie = METEO.index("pr")   # position de la pluie dans la liste

NB_JOURS = 75   # longueur d'une séquence
JOUR_REF = 60   # jour de référence = 1er jour étiqueté Yes (on compte à partir de 0)

# le fichier est trop gros pour être chargé d'un coup, on le lit par morceaux la taille d'un morceau est un multiple de 75 pour ne jamais couper une séquence
TAILLE_MORCEAU = NB_JOURS * 20000

# transforme un morceau du fichier (une ligne par jour) en un tableau avec une ligne par séquence
def traiter_morceau(morceau):
    nb_seq = len(morceau) // NB_JOURS

    # on range les données en "cube" : séquence x jour x variable
    # ça marche parce que les 75 jours d'une séquence sont des lignes qui se suivent
    X = morceau[METEO].to_numpy(dtype="float32").reshape(nb_seq, NB_JOURS, len(METEO))

    # 32767 est le code utilisé pour les valeurs manquantes
    X[X > 30000] = np.nan

    # étiquettes rangées en tableau séquence x jour (True si "Yes")
    etiquettes = (morceau["Wildfire"].to_numpy() == "Yes").reshape(nb_seq, NB_JOURS)

    # vérification aucun Yes ne doit apparaître avant le jour 60
    assert not etiquettes[:, :JOUR_REF].any()

    # une ligne par séquence avec les infos du jour 60 de chaque bloc
    # [JOUR_REF::NB_JOURS] prend les lignes 60, 135, 210... (le jour 60 de chaque séquence)
    seq = pd.DataFrame({
        "latitude": morceau["latitude"].to_numpy()[JOUR_REF::NB_JOURS],
        "longitude": morceau["longitude"].to_numpy()[JOUR_REF::NB_JOURS],
        "date_ref": morceau["datetime"].to_numpy()[JOUR_REF::NB_JOURS],
        "ignition": etiquettes[:, JOUR_REF].astype(int),
    })

    # météo du jour de référence
    for j, v in enumerate(METEO):
        seq[v] = X[:, JOUR_REF, j]

    # historique moyennes sur les 7 et les 30 jours AVANT le jour de référence
    # (jours 53 à 59 et 30 à 59 : le jour 60 n'est pas inclus) s'il manque un seul jour la moyenne vaut NaN et la séquence sera retirée plus bas
    for n in [7, 30]:
        historique = X[:, JOUR_REF - n:JOUR_REF, :]
        for j, v in enumerate(METEO):
            seq[f"{v}_moy{n}j"] = historique[:, :, j].mean(axis=1)
        # pour la pluie, le cumul a plus de sens que la moyenne
        seq[f"pr_cumul{n}j"] = historique[:, :, i_pluie].sum(axis=1)

    # nombre de jours secs (moins de 1 mm de pluie) sur les 30 derniers jours
    pluie_30j = X[:, JOUR_REF - 30:JOUR_REF, i_pluie]
    jours_secs = (pluie_30j < 1).sum(axis=1).astype(float)
    # attention : NaN < 1 donne False un jour manquant serait compté comme "pas sec" donc on met NaN si un jour manque
    jours_secs[np.isnan(pluie_30j).any(axis=1)] = np.nan
    seq["jours_secs_30j"] = jours_secs

    return seq


# lecture du fichier morceau par morceau
morceaux = []
lecteur = pd.read_csv("data/Wildfire_Dataset.csv", chunksize=TAILLE_MORCEAU,
                      dtype={v: "float32" for v in METEO})
for i, morceau in enumerate(lecteur, start=1):
    morceaux.append(traiter_morceau(morceau))
    print("morceau", i, "traité", flush=True)

# on rassemble tous les morceaux
df = pd.concat(morceaux, ignore_index=True)

# on supprime les séquences en double (il y en a 14)
df = df.drop_duplicates()

# températures de kelvin -> degrés Celsius
for col in df.columns:
    if col.startswith("tmmn") or col.startswith("tmmx"):
        df[col] = df[col] - 273.15

# séquences avec des valeurs manquantes (les anciens 32767) combien et de quelle classe ?
incompletes = df.isna().any(axis=1)
print("séquences incomplètes :", incompletes.sum())
print(pd.crosstab(incompletes, df["ignition"]))

# on les supprime toute leur météo manque impossible de les compléter
df = df.dropna().reset_index(drop=True)
print("taille finale :", df.shape)
print(df["ignition"].value_counts())

df.to_csv("data/wildfire_sequences.csv", index=False)