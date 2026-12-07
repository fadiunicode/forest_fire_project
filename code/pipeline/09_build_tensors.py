import numpy as np
import pandas as pd

# même début que 01_build_sequences.py mais ici on garde les jours un par un au lieu de calculer des moyennes c'est le GRU qui apprendra seul quoi regarder

METEO = ["pr", "rmax", "rmin", "sph", "srad", "tmmn", "tmmx", "vs",
         "bi", "fm100", "fm1000", "erc", "etr", "pet", "vpd"]
NB_JOURS = 75
JOUR_REF = 60
TAILLE_MORCEAU = NB_JOURS * 20000
CLES = ["latitude", "longitude", "date_ref"]   # ce qui identifie une séquence

cubes = []
cles_morceaux = []

lecteur = pd.read_csv("data/Wildfire_Dataset.csv", chunksize=TAILLE_MORCEAU,
                      dtype={v: "float32" for v in METEO})
for i, morceau in enumerate(lecteur, start=1):
    nb_seq = len(morceau) // NB_JOURS

    # cube séquence x jour x variable, en gardant seulement les jours 0 à 60 (61 jours)
    X = morceau[METEO].to_numpy(dtype="float32").reshape(nb_seq, NB_JOURS, len(METEO))
    X = X[:, :JOUR_REF + 1, :]
    X[X > 30000] = np.nan   # 32767 = valeur manquante

    # lieu et date de référence de chaque séquence pour la retrouver ensuite
    cles_morceaux.append(pd.DataFrame({
        "latitude": morceau["latitude"].to_numpy()[JOUR_REF::NB_JOURS],
        "longitude": morceau["longitude"].to_numpy()[JOUR_REF::NB_JOURS],
        "date_ref": morceau["datetime"].to_numpy()[JOUR_REF::NB_JOURS],
    }))
    cubes.append(X)
    print("morceau", i, "traité", flush=True)

# un seul grand cube (nombre de séquences, 61 jours, 15 variables)
X = np.concatenate(cubes)

# températures  kelvin -> degrés Celsius
X[:, :, METEO.index("tmmn")] -= 273.15
X[:, :, METEO.index("tmmx")] -= 273.15

# numéro de ligne de chaque séquence dans le cube
cles = pd.concat(cles_morceaux, ignore_index=True)
cles["ligne"] = np.arange(len(cles))

# on enlève les séquences en double (on garde la première)
cles = cles[~cles.duplicated(CLES)]


# pour avoir exactemnt  les mêmes séquences en train et en test que les autres modèles on relit le découpage par mois et on va chercher chaque séquence dans le cube
def recuperer(fichier):
    decoupage = pd.read_csv(fichier, usecols=CLES + ["ignition"])
    # on associe chaque séquence du fichier à sa ligne dans le cube validate="one_to_one" : chaque séquence doit correspondre à une seule ligne
    fusion = decoupage.merge(cles, on=CLES, how="left", validate="one_to_one")
    assert fusion["ligne"].notna().all(), "une séquence n'a pas été retrouvée"

    X_split = X[fusion["ligne"].to_numpy().astype(int)]
    y_split = fusion["ignition"].to_numpy()

    # dates en nombres (ex. 20180715) plus simples à enregistrer
    dates = pd.to_datetime(fusion["date_ref"]).dt.strftime("%Y%m%d").astype(int).to_numpy()
    return X_split, y_split, dates


X_train, y_train, dates_train = recuperer("data/train_mois.csv")
X_test, y_test, _ = recuperer("data/test_mois.csv")

print("train :", X_train.shape, "test :", X_test.shape)
print("séquences avec un jour manquant (train / test) :",
      np.isnan(X_train).any(axis=(1, 2)).sum(), "/", np.isnan(X_test).any(axis=(1, 2)).sum())

# on enregistre tout dans un seul fichier compressé
np.savez_compressed("data/sequences_dl_mois.npz",
                    X_tr=X_train, y_tr=y_train, g_tr=dates_train,
                    X_te=X_test, y_te=y_test)
print("Enregistré dans data/sequences_dl_mois.npz")