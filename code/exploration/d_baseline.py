import time
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

df = pd.read_csv("data/wildfire_sequences.csv")

# on enlève les moyennes de pluie c'est juste le cumul divisé par 7 ou 30
df = df.drop(columns=["pr_moy7j", "pr_moy30j"])

# année de la séquence utile seulement pour le découpage
df["annee"] = df["date_ref"].str[:4].astype(int)

# découpage 80/20
# on stratifie sur "année + classe" pour garder la même répartition des années et le même taux d'ignition dans chaque année en train comme en test
strate = df["annee"].astype(str) + "_" + df["ignition"].astype(str)
train, test = train_test_split(df, test_size=0.2, stratify=strate, random_state=42)
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)

# variables utilisées toute la météo
# on retire la cible, la date, l'année (biais d'échantillonnage) et la position
a_retirer = ["ignition", "date_ref", "annee", "latitude", "longitude"]
variables = [c for c in df.columns if c not in a_retirer]

X_train, y_train = train[variables], train["ignition"]
X_test, y_test = test[variables], test["ignition"]
print(len(variables), "variables,", len(X_train), "en train,", len(X_test), "en test")

# les 3 modèles avec des réglages simples (pas encore optimisés)
# class_weight="balanced" on donne plus de poids aux ignitions, moins nombreuses
# la régression logistique a besoin de variables standardisées d'où le StandardScaler
modeles = {
    "Régression logistique": make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced")),
    "Forêt aléatoire": RandomForestClassifier(
        n_estimators=300, min_samples_leaf=5, class_weight="balanced",
        n_jobs=-1, random_state=42),
    "Gradient boosting": HistGradientBoostingClassifier(
        class_weight="balanced", random_state=42),
}

resultats = []

for nom, modele in modeles.items():
    # entraînement en mesurant le temps
    debut = time.time()
    modele.fit(X_train, y_train)
    duree = time.time() - debut

    # probabilité d'ignition pour chaque séquence du test
    proba = modele.predict_proba(X_test)[:, 1]

    # décision avec un seuil de 0,5 pour l'instant
    pred = (proba >= 0.5).astype(int)

    print("\n", nom)
    print(confusion_matrix(y_test, pred))

    resultats.append({
        "modèle": nom,
        "ROC-AUC": roc_auc_score(y_test, proba),
        "PR-AUC": average_precision_score(y_test, proba),
        "précision": precision_score(y_test, pred),
        "rappel": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
        "temps (s)": duree,
    })

print()
print(pd.DataFrame(resultats).round(3).to_string(index=False))