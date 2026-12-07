import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"   # évite un avertissement de joblib sous Windows

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

dossier = Path("figures/kmeans")
dossier.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 200)   # pour que les tableaux larges s'affichent sur une ligne

df = pd.read_csv("data/wildfire_sequences.csv")
df["mois"] = df["date_ref"].str[5:7].astype(int)
saisons = {12: "hiver", 1: "hiver", 2: "hiver",
           3: "printemps", 4: "printemps", 5: "printemps",
           6: "été", 7: "été", 8: "été",
           9: "automne", 10: "automne", 11: "automne"}
df["saison"] = df["mois"].map(saisons)

# k-means est non supervisé on lui donne seulement la météo jamais la cible et 10 variables faciles à interpréter  on évite les moyennes de rayonnement et
# d'évapotranspiration sur 30 jours qui codent surtout la saison
variables = ["pr_cumul7j", "pr_cumul30j", "jours_secs_30j", "tmmx", "rmin",
             "vpd", "vs", "fm100", "fm1000", "erc"]

donnees = df[variables].copy()

# la pluie a quelques valeurs très grandes on passe au logarithme pour les tasser
# (log1p = log(1 + x) apprise en classe qui marche aussi quand x = 0)
donnees["pr_cumul7j"] = np.log1p(donnees["pr_cumul7j"])
donnees["pr_cumul30j"] = np.log1p(donnees["pr_cumul30j"])
# k-means calcule des distances toutes les variables doivent être à la même échelle
X = StandardScaler().fit_transform(donnees)
# 1 choix du nombre de groupes k
# la silhouette coûte cher à calculer on la calcule sur 10000 points tirés au hasard
rng = np.random.default_rng(42)
echantillon = rng.choice(len(X), 10000, replace=False)

liste_k = list(range(2, 11))
inerties = []
silhouettes = []
for k in liste_k:
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    inerties.append(km.inertia_)
    silhouettes.append(silhouette_score(X[echantillon], km.labels_[echantillon]))
    print("k =", k, "| inertie", round(km.inertia_), "| silhouette", round(silhouettes[-1], 3))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
ax1.plot(liste_k, inerties, "o-")
ax1.set(xlabel="k", ylabel="inertie", title="Méthode du coude")
ax2.plot(liste_k, silhouettes, "o-")
ax2.set(xlabel="k", ylabel="silhouette", title="Score de silhouette")
plt.tight_layout()
plt.savefig(dossier / "choix_k.png", dpi=150)
plt.close()

# on prend le k avec la meilleure silhouette mais au moins 3 (avec k = 2 on obtient juste "sec" contre "humide", c'est peu informatif)
K = liste_k[1:][np.argmax(silhouettes[1:])]
print("\nk retenu :", K)

km = KMeans(n_clusters=K, n_init=10, random_state=42).fit(X)
df["groupe"] = km.labels_


# 2 profil de chaque groupe moyennes dans les unités d'origine et taux d'ignition
# c'est seulement maintenant qu'on regarde la cible
profils = df.groupby("groupe")[variables].mean().round(2)
profils["taille"] = df["groupe"].value_counts().sort_index()
profils["taux_ignition"] = df.groupby("groupe")["ignition"].mean().round(3)
profils = profils.sort_values("taux_ignition", ascending=False)

print("\nProfils des groupes (taux d'ignition moyen :", round(df["ignition"].mean(), 3), ")")
print(profils.to_string())
profils.to_csv(dossier / "profils_clusters.csv")


# 3 les groupes sont-ils juste des saisons ? part de chaque saison dans chaque groupe
print("\nPart de chaque saison dans chaque groupe")
print(pd.crosstab(df["groupe"], df["saison"], normalize="index").round(2).loc[profils.index])
# 4 carte de chaleur des centres des groupes en écarts-types par rapport à la moyenne
centres = pd.DataFrame(km.cluster_centers_, columns=variables).loc[profils.index]
noms = [f"groupe {g} ({t:.0%} ignitions)" for g, t in zip(profils.index, profils["taux_ignition"])]

plt.figure(figsize=(11, 0.8 * K + 2))
sns.heatmap(centres, annot=True, fmt=".1f", cmap="coolwarm", center=0, yticklabels=noms)
plt.title("Profil climatique des groupes (écart à la moyenne, en écarts-types)")
plt.tight_layout()
plt.savefig(dossier / "profils_heatmap.png", dpi=150)
plt.close()


# 5 taux d'ignition par groupe, comparé au taux moyen
ax = profils["taux_ignition"].plot(kind="bar", figsize=(8, 4), color="tab:red")
ax.axhline(df["ignition"].mean(), color="k", linestyle="--", label="taux moyen")
ax.set(xlabel="groupe", ylabel="taux d'ignition", title="Taux d'ignition par profil climatique")
ax.legend()
plt.tight_layout()
plt.savefig(dossier / "taux_par_groupe.png", dpi=150)
plt.close()


# 6 visualisation en 2D on projette les données sur les 2 premiers axes de l'ACP
# seulement pour dessiner les groupes ont été calculés avec les 10 variables
points = PCA(n_components=2, random_state=42).fit_transform(X[echantillon])

plt.figure(figsize=(8, 6))
nuage = plt.scatter(points[:, 0], points[:, 1], c=km.labels_[echantillon],
                    cmap="tab10", s=3, alpha=0.6)
plt.legend(*nuage.legend_elements(), title="groupe")
plt.xlabel("composante 1")
plt.ylabel("composante 2")
plt.title("Groupes k-means projetés sur les 2 premières composantes de l'ACP")
plt.tight_layout()
plt.savefig(dossier / "acp_groupes.png", dpi=150)
plt.close()

print("\nFigures enregistrées dans", dossier)