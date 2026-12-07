import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"   # évite un avertissement de joblib sous Windows

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingClassifier

dossier = Path("figures/shap_mois")
dossier.mkdir(parents=True, exist_ok=True)

train = pd.read_csv("data/train_mois.csv")
test = pd.read_csv("data/test_mois.csv")
variables = [c for c in train.columns if c not in ["ignition", "date_ref", "latitude", "longitude"]]

# on réentraîne le gradient boosting avec ses meilleurs paramètres
with open("modeles/meilleurs_params_mois.json", encoding="utf-8") as f:
    params = json.load(f)

gb = HistGradientBoostingClassifier(class_weight="balanced", random_state=42,
                                    **params["Gradient boosting"])
gb.fit(train[variables], train["ignition"])

# valeurs SHAP sur 3000 séquences du test tirées au hasard (suffisant et rapide) pour chaque séquence et chaque variable de combien cette variable
# a poussé le score vers "ignition" (positif) ou vers "pas de feu" (négatif)
echantillon = test[variables].sample(3000, random_state=0)
valeurs_shap = shap.TreeExplainer(gb)(echantillon)
# importance d'une variable = moyenne de l'effet en valeur absolue
importance = pd.Series(np.abs(valeurs_shap.values).mean(axis=0), index=variables)
importance = importance.sort_values(ascending=False)
print("Importance SHAP moyenne (top 15) ")
print(importance.head(15).round(4))

# graphique en barres de l'importance
shap.plots.bar(valeurs_shap, max_display=15, show=False)
plt.savefig(dossier / "importance.png", dpi=150, bbox_inches="tight")
plt.close()

# beeswarm un point par séquence, position = effet, couleur = valeur de la variable (rouge = valeur élevée, bleu = valeur basse)
shap.plots.beeswarm(valeurs_shap, max_display=15, show=False)
plt.savefig(dossier / "beeswarm.png", dpi=150, bbox_inches="tight")
plt.close()

# graphes de dépendance des 4 variables les plus importantes comment l'effet change selon la valeur de la variable avec en couleur la variable avec laquelle elle interagit le plus
for v in importance.index[:4]:
    shap.plots.scatter(valeurs_shap[:, v], color=valeurs_shap, show=False)
    plt.savefig(dossier / f"dependance_{v}.png", dpi=150, bbox_inches="tight")
    plt.close()

print("\nFigures enregistrées dans", dossier)