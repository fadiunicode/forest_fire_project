import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"   # évite un avertissement de joblib sous Windows

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

df = pd.read_csv("data/wildfire_sequences.csv")
df = df.drop(columns=["pr_moy7j", "pr_moy30j"])

# découpage stratifié créé par d_baseline.py (à lancer avant ce script)
train_strat = pd.read_csv("data/train.csv")
test_strat = pd.read_csv("data/test.csv")

# deux listes de variables : la météo seule puis la météo + la position
meteo = [c for c in df.columns if c not in ["ignition", "date_ref", "latitude", "longitude"]]
meteo_geo = meteo + ["latitude", "longitude"]

# nouveau découpage toutes les séquences d'une même date vont du même côté
# (20 % des dates en test) pour que deux séquences du même jour et de la même
# région ne soient pas séparées entre train et test
decoupe = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
idx_train, idx_test = next(decoupe.split(df, groups=df["date_ref"]))
train_date = df.iloc[idx_train]
test_date = df.iloc[idx_test]
# entraîne les deux modèles sur un découpage et une liste de variables donnés et renvoie leurs scores sur le test
def evaluer(train, test, variables, nom_config):
    # les modèles sont recréés à chaque appel pour repartir de zéro
    modeles = {
        "Forêt aléatoire": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, class_weight="balanced",
            n_jobs=-1, random_state=42),
        "Gradient boosting": HistGradientBoostingClassifier(
            class_weight="balanced", random_state=42),
    }

    scores = []
    for nom, modele in modeles.items():
        modele.fit(train[variables], train["ignition"])
        proba = modele.predict_proba(test[variables])[:, 1]

        scores.append({
            "config": nom_config,
            "modèle": nom,
            "ROC-AUC": roc_auc_score(test["ignition"], proba),
            "PR-AUC": average_precision_score(test["ignition"], proba),
        })
        print(nom_config, "/", nom, ": fini")

    return scores

# on ne change qu'une chose à la fois :
# 1 -> 2 : seul le découpage change
# 1 -> 3 : seules les variables changent
resultats = []
resultats += evaluer(train_strat, test_strat, meteo, "1. stratifié, météo seule")
resultats += evaluer(train_date, test_date, meteo, "2. par date, météo seule")
resultats += evaluer(train_strat, test_strat, meteo_geo, "3. stratifié, météo + lat/lon")

print()
print(pd.DataFrame(resultats).round(3).to_string(index=False))