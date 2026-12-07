import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"   # évite un avertissement de joblib sous Windows
os.makedirs("modeles", exist_ok=True)

import json
import pandas as pd
from scipy.stats import loguniform
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

# découpage par mois créé par 03_split_mois.py
train = pd.read_csv("data/train_mois.csv")
test = pd.read_csv("data/test_mois.csv")

variables = [c for c in train.columns if c not in ["ignition", "date_ref", "latitude", "longitude"]]
X = train[variables]
y = train["ignition"]
mois = train["date_ref"].str[:7]

# validation croisée en 3 plis faite uniquement sur le train groupée par mois même logique que le découpage train/test pour éviter les fuites
# stratifiée chaque pli garde à peu près la même proportion d'ignitions
cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)

# pour chaque modèle les valeurs de paramètres qu'on teste
# critère = PR-AUC adaptée quand la classe positive est minoritaire

# on teste toutes les valeurs (grid search)
# C contrôle la régularisation plus C est petit plus le modèle est contraint
recherche_lr = GridSearchCV(
    make_pipeline(StandardScaler(),
                  LogisticRegression(max_iter=3000, class_weight="balanced")),
    {"logisticregression__C": [0.001, 0.01, 0.1, 1, 10]},
    scoring="average_precision", cv=cv, n_jobs=-1, verbose=1)

# forêt aléatoire on tire 8 combinaisons au hasard (random search) c'est plus rapide 150 arbres chacun entraîné sur la moitié des données pour limiter le temps de calcul
recherche_rf = RandomizedSearchCV(
    RandomForestClassifier(n_estimators=150, max_samples=0.5,
                           class_weight="balanced", n_jobs=-1, random_state=42),
    {"max_features": ["sqrt", 0.3],          # nb de variables testées à chaque coupure
     "min_samples_leaf": [5, 10, 20, 50],    # nb minimum d'exemples dans une feuille
     "max_depth": [None, 15, 25]},           # profondeur maximale des arbres
    n_iter=8, scoring="average_precision", cv=cv, n_jobs=1,
    random_state=42, verbose=1)

# gradient boosting 20 combinaisons tirées au hasard
# loguniform : on tire les valeurs sur une échelle logarithmique car il y a autant de chances de tomber entre 0,02 et 0,06 qu'entre 0,1 et 0,3 (même rapport x3)
recherche_gb = RandomizedSearchCV(
    HistGradientBoostingClassifier(class_weight="balanced", random_state=42),
    {"learning_rate": loguniform(0.02, 0.3),       # taille du pas à chaque nouvel arbre
     "max_iter": [200, 400, 800],                  # nombre maximum d'arbres
     "max_leaf_nodes": [15, 31, 63, 127],          # taille de chaque arbre
     "min_samples_leaf": [20, 50, 100, 200],       # nb minimum d'exemples dans une feuille
     "l2_regularization": loguniform(1e-3, 10)},   # pénalité contre le surapprentissage
    n_iter=20, scoring="average_precision", cv=cv, n_jobs=1,
    random_state=42, verbose=1)

recherches = {
    "Régression logistique": recherche_lr,
    "Forêt aléatoire": recherche_rf,
    "Gradient boosting": recherche_gb,
}

resultats = []
meilleurs_params = {}

for nom, recherche in recherches.items():
    print("\n", nom, ": recherche en cours...", flush=True)

    # teste toutes les combinaisons en validation croisée puis réentraîne le meilleur modèle sur tout le train
    recherche.fit(X, y, groups=mois)

    meilleurs_params[nom] = recherche.best_params_
    print("meilleurs paramètres :", recherche.best_params_)

    # score du meilleur modèle sur le test pour information
    proba = recherche.best_estimator_.predict_proba(test[variables])[:, 1]

    resultats.append({
        "modèle": nom,
        "PR-AUC (CV)": recherche.best_score_,
        "ROC-AUC (test)": roc_auc_score(test["ignition"], proba),
        "PR-AUC (test)": average_precision_score(test["ignition"], proba),
        # temps moyen d'entraînement du meilleur modèle pendant la validation croisée
        "temps fit (s)": recherche.cv_results_["mean_fit_time"][recherche.best_index_],
    })

    # on sauvegarde après chaque modèle pour ne rien perdre si ça plante ( ou si l'ordi s'éteint XD)
    with open("modeles/meilleurs_params_mois.json", "w", encoding="utf-8") as f:
        json.dump(meilleurs_params, f, indent=2, ensure_ascii=False, default=float)
    pd.DataFrame(resultats).round(3).to_csv("modeles/resultats_optimisation_mois.csv", index=False)

print()
print(pd.DataFrame(resultats).round(3).to_string(index=False))