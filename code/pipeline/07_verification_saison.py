import numpy as np
import pandas as pd

df = pd.read_csv("data/wildfire_sequences.csv")
df["mois"] = df["date_ref"].str[5:7].astype(int)

# SHAP montrait un effet bizarre un mois PEU ensoleillé pousserait vers l'ignition
# hypothèse le rayonnement sur 30 jours code surtout la saison
# (peu de soleil = hiver, et en hiver le taux d'ignition du dataset est plus élevé)


# 1 rayonnement évapotranspiration et taux d'ignition par mois
print("Par mois")
print(df.groupby("mois")[["srad_moy30j", "pet_moy30j", "ignition"]].mean().round(2))
#  est-ce plutôt un effet de région on coupe les États-Unis en deux à la longitude -100 à peu près le milieu du pays
df["region"] = np.where(df["longitude"] < -100, "ouest", "est")
print("\nPar région ")
print(df.groupby("region")[["srad_moy30j", "pet_moy30j", "tmmn_moy30j", "ignition"]].mean().round(2))


# 3 le test décisif l'effet du rayonnement à saison égale
saisons = {12: "hiver", 1: "hiver", 2: "hiver",
           3: "printemps", 4: "printemps", 5: "printemps",
           6: "été", 7: "été", 8: "été",
           9: "automne", 10: "automne", 11: "automne"}
df["saison"] = df["mois"].map(saisons)

# dans chaque saison on coupe le rayonnement en 4 groupes de même taille (quartiles)
# Q1 = les 25 % les moins ensoleillés de la saison Q4 = les 25 % les plus ensoleillés
df["classe_soleil"] = df.groupby("saison")["srad_moy30j"].transform(
    lambda x: pd.qcut(x, 4, labels=["Q1 bas", "Q2", "Q3", "Q4 haut"]))
# taux d'ignition pour chaque saison et chaque quartile de rayonnement
print("\nTaux d'ignition selon le rayonnement, à saison égale")
print(df.pivot_table(index="saison", columns="classe_soleil", values="ignition",
                     aggfunc="mean", observed=True).round(3))