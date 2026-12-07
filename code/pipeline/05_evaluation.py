import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"   # évite un avertissement de joblib sous Windows

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from sklearn.metrics import precision_recall_curve, precision_score, recall_score, f1_score
from sklearn.metrics import ConfusionMatrixDisplay

dossier = Path("figures/evaluation_mois")
dossier.mkdir(parents=True, exist_ok=True)

train = pd.read_csv("data/train_mois.csv")
test = pd.read_csv("data/test_mois.csv")

variables = [c for c in train.columns if c not in ["ignition", "date_ref", "latitude", "longitude"]]
X, y = train[variables], train["ignition"]
X_test, y_test = test[variables], test["ignition"]
mois = train["date_ref"].str[:7]

# même validation croisée que pour l'optimisation
cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
# meilleurs paramètres trouvés par 04_optimisation.py
with open("modeles/meilleurs_params_mois.json", encoding="utf-8") as f:
    params = json.load(f)

modeles = {
    "Régression logistique": make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=3000, class_weight="balanced",
                           C=params["Régression logistique"]["logisticregression__C"])),
    "Forêt aléatoire": RandomForestClassifier(
        n_estimators=150, max_samples=0.5, class_weight="balanced",
        n_jobs=-1, random_state=42, **params["Forêt aléatoire"]),
    "Gradient boosting": HistGradientBoostingClassifier(
        class_weight="balanced", random_state=42, **params["Gradient boosting"]),
}


# seuil qui donne le meilleur F1
def meilleur_seuil(y_vrai, proba):
    precision, rappel, seuils = precision_recall_curve(y_vrai, proba)
    f1 = 2 * precision * rappel / (precision + rappel + 1e-12)   # 1e-12 évite une division par 0
    return seuils[np.argmax(f1[:-1])]   # le dernier point de la courbe n'a pas de seuil


resultats = []
probas = {}
predictions = {}

for nom, modele in modeles.items():
    print(nom, "...", flush=True)

    # 1. choix du seuil, uniquement avec le train :
    # chaque séquence du train reçoit un score prédit par un modèle qui ne l'a pas vue
    # (validation croisée), puis on prend le seuil qui maximise le F1 sur ces scores
    proba_cv = cross_val_predict(modele, X, y, groups=mois, cv=cv, method="predict_proba")[:, 1]
    seuil = meilleur_seuil(y, proba_cv)

    # 2. entraînement sur tout le train, puis prédiction sur le test avec ce seuil
    modele.fit(X, y)
    proba = modele.predict_proba(X_test)[:, 1]
    pred = (proba >= seuil).astype(int)

    probas[nom] = proba
    predictions[nom] = pred

    resultats.append({
        "modèle": nom,
        "seuil": seuil,
        "ROC-AUC": roc_auc_score(y_test, proba),
        "PR-AUC": average_precision_score(y_test, proba),
        "précision": precision_score(y_test, pred),
        "rappel": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
    })

tableau = pd.DataFrame(resultats).round(3)
print()
print(tableau.to_string(index=False))
tableau.to_csv("modeles/resultats_finaux_mois.csv", index=False)

# point de comparaison un modèle "idiot" qui répond toujours "ignition"
# rappel = 1 précision = taux de positifs p donc F1 = 2p / (1 + p)
p = y_test.mean()
print("\nModèle trivial (toujours 'ignition') : F1 =", round(2*p/(1+p),3))
# parmi les séquences jugées les plus à risque quelle part sont de vraies ignitions 
print("\nTaux d'ignition parmi les séquences les plus à risque ")
print("taux moyen dans le test :", round(p, 3))
y_np = y_test.to_numpy()
for nom, proba in probas.items():
    ordre = np.argsort(-proba)   # indices triés du score le plus haut au plus bas
    taux = {}
    for k in [5, 10, 20, 50]:
        top = ordre[:int(len(ordre) * k / 100)]   # les k % de séquences les mieux notées
        taux[f"top {k} %"] = round(float(y_np[top].mean()), 3)
    print(nom, taux)


# courbes ROC et précision-rappel des trois modèles
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))
for nom, proba in probas.items():
    fpr, tpr, _ = roc_curve(y_test, proba)
    ax1.plot(fpr, tpr, label=f"{nom} (AUC = {roc_auc_score(y_test, proba):.3f})")
    precision, rappel, _ = precision_recall_curve(y_test, proba)
    ax2.plot(rappel, precision, label=f"{nom} (AP = {average_precision_score(y_test, proba):.3f})")

ax1.plot([0, 1], [0, 1], "k--", label="hasard")
ax1.set(xlabel="Taux de faux positifs", ylabel="Taux de vrais positifs", title="Courbes ROC")
ax2.axhline(p, color="k", linestyle="--", label=f"hasard ({p:.2f})")
ax2.set(xlabel="Rappel", ylabel="Précision", title="Courbes précision-rappel")
ax1.legend()
ax2.legend()
plt.tight_layout()
plt.savefig(dossier / "courbes_roc_pr.png", dpi=150)
plt.close()

# matrices de confusion des trois modèles
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, (nom, pred) in zip(axes, predictions.items()):
    ConfusionMatrixDisplay.from_predictions(y_test, pred, ax=ax, colorbar=False,display_labels=["pas de feu", "ignition"])
    ax.set_title(nom)
plt.tight_layout()
plt.savefig(dossier / "matrices_confusion.png", dpi=150)
plt.close()

print("\nFigures enregistrées dans", dossier)