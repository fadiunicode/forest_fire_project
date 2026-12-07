import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# dossier où on enregistre les figures créé s'il n'existe pas
dossier = Path("figures/sequences")
dossier.mkdir(parents=True, exist_ok=True)

df = pd.read_csv("data/wildfire_sequences.csv")

# année et mois de la date de référence la date est au format "AAAA-MM-JJ"
df["annee"] = df["date_ref"].str[:4].astype(int)
df["mois"] = df["date_ref"].str[5:7].astype(int)

# les 15 variables météo du jour de référence
METEO = ["pr", "rmax", "rmin", "sph", "srad", "tmmn", "tmmx", "vs",
         "bi", "fm100", "fm1000", "erc", "etr", "pet", "vpd"]


# 1 taux d'ignition par année et par mois
# ignition vaut 0 ou 1 donc sa moyenne donne directement la proportion d'ignitions
print("Par année")
print(df.groupby("annee")["ignition"].agg(["count", "mean"]).round(3))
print("Par mois")
print(df.groupby("mois")["ignition"].agg(["count", "mean"]).round(3))


# 2 on vérifie qu'il ne reste ni doublons ni valeurs manquantes
print("\nDoublons :", df.duplicated().sum())
print("Valeurs manquantes :", df.isna().sum().sum())


# 3 minimum médiane et maximum de chaque variable pour vérifier que c'est plausible
print("\n Plages")
print(df[METEO].describe().T[["min", "50%", "max"]].round(2))


# 4 corrélation de chaque variable avec la cible
corr_cible = df.drop(columns=["date_ref"]).corr()["ignition"].drop("ignition").sort_values()
print("\nCorrélation avec ignition ")
print(corr_cible.round(3))
corr_cible.plot(kind="barh", figsize=(7, 12), title="Corrélation avec l'ignition")
plt.tight_layout()
plt.savefig(dossier / "correlation_cible.png", dpi=150)
plt.close()


# 5 corrélations entre les variables du jour pour repérer celles qui disent la même chose
plt.figure(figsize=(11, 9))
sns.heatmap(df[METEO].corr(), cmap="coolwarm", center=0, annot=True, fmt=".1f")
plt.title("Corrélations entre variables du jour de référence")
plt.tight_layout()
plt.savefig(dossier / "heatmap_jour.png", dpi=150)
plt.close()

# 6 boîtes à moustaches des variables principales une boîte par classe
# showfliers=False  pour que ça soit plus laisible (val extrêmes)
principales = ["tmmx", "rmin", "vpd", "vs", "fm100", "fm1000", "erc", "bi",
               "pr_cumul30j", "jours_secs_30j", "tmmx_moy30j", "rmin_moy30j"]

fig, axes = plt.subplots(3, 4, figsize=(16, 10))
for ax, col in zip(axes.flatten(), principales):
    sns.boxplot(data=df, x="ignition", y=col, ax=ax, showfliers=False)
    ax.set_title(col)
plt.tight_layout()
plt.savefig(dossier / "boxplots_par_classe.png", dpi=150)
plt.close()


# 7 carte des séquences en bleu pas d'ignition et en rouge ignitionon ne dessine que 20000 points tirés au hasard sinon la carte est illisible
echantillon = df.sample(20000, random_state=0)

plt.figure(figsize=(10, 6))
plt.scatter(echantillon["longitude"], echantillon["latitude"], c=echantillon["ignition"], cmap="coolwarm", s=2, alpha=0.6)
plt.colorbar(label="ignition")
plt.xlabel("longitude")
plt.ylabel("latitude")
plt.title("Localisation des séquences (échantillon de 20 000)")
plt.tight_layout()
plt.savefig(dossier / "carte.png", dpi=150)
plt.close()
print("\nFigures enregistrées dans", dossier)