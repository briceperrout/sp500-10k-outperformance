#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import warnings

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.linear_model import LogisticRegression

from xgboost import XGBClassifier


# -----------------------------------------------------
# 0. Configs générales
# -----------------------------------------------------

DATA_DIR = "data_pleias_sec"   # dossier où sont tes pleias_sec_features_YYYY.csv
YEARS = range(2000, 2025)      # 2000 -> 2024 inclus

TEST_START_YEAR = 2018         # train <= 2017, test >= 2018
TOP_K_FRACTION = 0.4           # top 40% pour l'analyse portefeuille
EXTREME_FRAC = 0.4             # top / bottom 40% des perfs vs S&P

warnings.filterwarnings("ignore")


# -----------------------------------------------------
# 1. Charger tous les CSV PleIAs/SEC + concaténer
# -----------------------------------------------------

print("Chargement des fichiers PleIAs/SEC (features déjà calculées)...")

dfs = []
for y in YEARS:
    fname = os.path.join(DATA_DIR, f"pleias_sec_features_{y}.csv")
    if not os.path.exists(fname):
        print(f"  ⚠ Fichier manquant pour {y} : {fname} (on skip cette année)")
        continue

    print(f"  -> Chargement {fname}")
    tmp = pd.read_csv(fname)

    # Normalisation de base
    cols = [c.strip().lower() for c in tmp.columns]
    tmp.columns = cols

    # Date + year
    if "date" in tmp.columns:
        tmp["date"] = pd.to_datetime(tmp["date"], errors="coerce")
    else:
        raise ValueError(f"Pas de colonne 'date' dans {fname}")

    if "year" not in tmp.columns:
        tmp["year"] = tmp["date"].dt.year

    dfs.append(tmp)

if not dfs:
    raise RuntimeError("Aucun fichier PleIAs/SEC chargé. Vérifie DATA_DIR et les noms de fichiers.")

df = pd.concat(dfs, ignore_index=True)
print(f"\nNombre total de filings chargés (toutes années) : {len(df)}")

# On vérifie la présence des colonnes cruciales
required_cols = [
    "ticker",
    "year",
    "date",
    "excess_252",
    "mom_63",
    "mom_126",
    "mom_252",
    "vol_63",
    "dd_252",
    "word_count",
    "character_count",
]

missing = [c for c in required_cols if c not in df.columns]
if missing:
    raise ValueError(f"Colonnes manquantes dans les CSV PleIAs/SEC : {missing}")

# Nettoyage de base
df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=["excess_252"])
df = df.sort_values("date").reset_index(drop=True)

print("Années présentes :", sorted(df["year"].unique().tolist()))
print("Exemple de lignes :")
print(df[["year", "date", "ticker", "excess_252"]].head())


# -----------------------------------------------------
# 2. Même concept que ton ancien script : 
#    on se limite à 2010–2019 pour être comparable
# -----------------------------------------------------

# Ton ancien script utilisait PRICE_START=2010-01-01 et excluait les années >= 2020.
# On reproduit le même cadre pour rester dans le même concept de backtest.

df = df[(df["year"] >= 2010) & (df["year"] < 2020)].copy()
print(f"\nFilings conservés (2010–2019) : {len(df)}")

# Variable pour les analyses portefeuille (clipping)
df["excess_252_clipped"] = df["excess_252"].clip(0.2, 5.0)


# -----------------------------------------------------
# 3. Features numériques (sans texte, sans mkt_cap, etc.)
#    -> adaptation aux colonnes PleIAs/SEC
# -----------------------------------------------------

print("\nCréation des features numériques pour le modèle (sans texte)...")

# Ici on utilise tes features disponibles comme "proxy fonda + prix"
num_cols = [
    "word_count",
    "character_count",
    "mom_63",
    "mom_126",
    "mom_252",
    "vol_63",
    "dd_252",
]

X_num_df = df[num_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)

print("Colonnes utilisées comme features :", num_cols)
print("Shape X_num_df :", X_num_df.shape)


# -----------------------------------------------------
# 4. Split temporel global train/test + filtrage extrêmes
#    (train <= 2017, test >= 2018) – même logique
# -----------------------------------------------------

print("\nSplit temporel global : train <= 2017, test >= 2018")

train_mask = df["year"] <= (TEST_START_YEAR - 1)   # <= 2017
test_mask  = df["year"] >= TEST_START_YEAR         # >= 2018

train_df_full = df[train_mask].copy()
test_df_full  = df[test_mask].copy()

X_num_train_full = X_num_df.loc[train_df_full.index].values
X_num_test_full  = X_num_df.loc[test_df_full.index].values

print(f"  Train full : {len(train_df_full)} filings")
print(f"  Test full  : {len(test_df_full)} filings")

# Seuils extrêmes sur le TRAIN et le TEST séparément
q_low_train  = train_df_full["excess_252"].quantile(EXTREME_FRAC)
q_high_train = train_df_full["excess_252"].quantile(1 - EXTREME_FRAC)

q_low_test  = test_df_full["excess_252"].quantile(EXTREME_FRAC)
q_high_test = test_df_full["excess_252"].quantile(1 - EXTREME_FRAC)

mask_ext_train = (
    (train_df_full["excess_252"] <= q_low_train) |
    (train_df_full["excess_252"] >= q_high_train)
).to_numpy()

mask_ext_test = (
    (test_df_full["excess_252"] <= q_low_test) |
    (test_df_full["excess_252"] >= q_high_test)
).to_numpy()

train_df = train_df_full.loc[mask_ext_train].copy()
test_df  = test_df_full.loc[mask_ext_test].copy()

X_num_train = X_num_train_full[mask_ext_train]
X_num_test  = X_num_test_full[mask_ext_test]

train_df["y"] = (train_df["excess_252"] >= q_high_train).astype(int)
test_df["y"]  = (test_df["excess_252"] >= q_high_test).astype(int)

y_train = train_df["y"].values
y_test  = test_df["y"].values

print(f"\nTrain extrêmes : {len(train_df)}, Test extrêmes : {len(test_df)}")
print("Répartition des labels sur le TEST (extrêmes) :")
print(test_df["y"].value_counts(normalize=True).rename("proportion"))


# -----------------------------------------------------
# 5. Standardisation des features num
# -----------------------------------------------------

scaler = StandardScaler()
X_train_all = scaler.fit_transform(X_num_train)
X_test_all  = scaler.transform(X_num_test)

print("\nStandardisation terminée.")
print("Dimensions X_train_all :", X_train_all.shape)
print("Dimensions X_test_all  :", X_test_all.shape)


# -----------------------------------------------------
# 6. Modèle LogReg (baseline sans texte)
# -----------------------------------------------------

print("\nEntraînement LogReg (features PleIAs/SEC, extrêmes, SANS TEXTE)...")

lr = LogisticRegression(max_iter=1000, n_jobs=-1)
lr.fit(X_train_all, y_train)

y_proba_lr = lr.predict_proba(X_test_all)[:, 1]
y_pred_lr  = (y_proba_lr > 0.5).astype(int)

print("\n=== LogReg (PleIAs, extrêmes, SANS TEXTE) ===")
print("AUC (test) :", roc_auc_score(y_test, y_proba_lr))
print(classification_report(y_test, y_pred_lr))


# -----------------------------------------------------
# 7. Modèle XGBoost (sans texte)
# -----------------------------------------------------

print("\nEntraînement XGBoost (features PleIAs/SEC, extrêmes, SANS TEXTE)...")

xgb = XGBClassifier(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.6,
    reg_lambda=1.0,
    reg_alpha=0.1,
    objective="binary:logistic",
    eval_metric="auc",
    n_jobs=-1,
    random_state=0,
)

xgb.fit(X_train_all, y_train)

y_proba_xgb = xgb.predict_proba(X_test_all)[:, 1]
y_pred_xgb  = (y_proba_xgb > 0.5).astype(int)

print("\n=== XGBoost (PleIAs, extrêmes, SANS TEXTE) ===")
print("AUC (test) :", roc_auc_score(y_test, y_proba_xgb))
print(classification_report(y_test, y_pred_xgb))


# -----------------------------------------------------
# 8. Analyse portefeuille sur XGBoost (top fraction)
# -----------------------------------------------------

test_df_eval = test_df.copy().reset_index(drop=True)
test_df_eval["y_proba_xgb"] = y_proba_xgb
test_df_eval["excess_252_clipped"] = test_df_eval["excess_252"].clip(0.2, 5.0)

q_top = test_df_eval["y_proba_xgb"].quantile(1 - TOP_K_FRACTION)
top = test_df_eval[test_df_eval["y_proba_xgb"] >= q_top]
rest = test_df_eval[test_df_eval["y_proba_xgb"] < q_top]

print("\n=== Portefeuille XGBoost (PleIAs, top fraction vs reste, SANS TEXTE) ===")
print(f"Nb obs test : {len(test_df_eval)}, TOP : {len(top)}, RESTE : {len(rest)}")
print("Perf moyenne 1 an vs S&P (excess_252_clipped):")
print(" - TOP  :", top["excess_252_clipped"].mean())
print(" - RESTE:", rest["excess_252_clipped"].mean())
print(" - TOUT :", test_df_eval["excess_252_clipped"].mean())


# -----------------------------------------------------
# 9. Walk-forward validation 2010–2019 (même folds)
# -----------------------------------------------------

print("\n" + "#"*70)
print("WALK-FORWARD VALIDATION 2010–2019 (même concept que ton ancien script)")
print("#"*70)

# Config des folds : (train_end_year, test_year)
folds = [
    (2013, 2014),  # Fold 1 : train 2010–2013, test 2014
    (2014, 2015),  # Fold 2 : train 2010–2014, test 2015
    (2015, 2016),  # Fold 3 : train 2010–2015, test 2016
    (2016, 2017),  # Fold 4 : train 2010–2016, test 2017
    (2017, 2018),  # Fold 5 : train 2010–2017, test 2018
    (2018, 2019),  # Fold 6 : train 2010–2018, test 2019
]

results = []

for i, (train_end, test_year) in enumerate(folds, start=1):
    print("\n" + "="*70)
    print(f"FOLD {i} : train 2010–{train_end}, test {test_year}")
    print("="*70)

    # 1) Split temporel
    train_mask_fold = (df["year"] >= 2010) & (df["year"] <= train_end)
    test_mask_fold  = (df["year"] == test_year)

    train_df_full_fold = df[train_mask_fold].copy()
    test_df_full_fold  = df[test_mask_fold].copy()

    if len(train_df_full_fold) < 200 or len(test_df_full_fold) < 50:
        print(f"Fold {i} : trop peu de données (train={len(train_df_full_fold)}, test={len(test_df_full_fold)}), on skip.")
        continue

    X_num_train_full_fold = X_num_df.loc[train_df_full_fold.index].values
    X_num_test_full_fold  = X_num_df.loc[test_df_full_fold.index].values

    # 2) Filtrage sur extrêmes (séparés train/test)
    q_low_train_fold  = train_df_full_fold["excess_252"].quantile(EXTREME_FRAC)
    q_high_train_fold = train_df_full_fold["excess_252"].quantile(1 - EXTREME_FRAC)

    q_low_test_fold  = test_df_full_fold["excess_252"].quantile(EXTREME_FRAC)
    q_high_test_fold = test_df_full_fold["excess_252"].quantile(1 - EXTREME_FRAC)

    mask_ext_train_fold = (
        (train_df_full_fold["excess_252"] <= q_low_train_fold) |
        (train_df_full_fold["excess_252"] >= q_high_train_fold)
    ).to_numpy()

    mask_ext_test_fold = (
        (test_df_full_fold["excess_252"] <= q_low_test_fold) |
        (test_df_full_fold["excess_252"] >= q_high_test_fold)
    ).to_numpy()

    train_df_fold = train_df_full_fold.loc[mask_ext_train_fold].copy()
    test_df_fold  = test_df_full_fold.loc[mask_ext_test_fold].copy()

    if len(train_df_fold) < 100 or len(test_df_fold) < 50:
        print(f"Fold {i} : trop peu d'extrêmes (train_ext={len(train_df_fold)}, test_ext={len(test_df_fold)}), on skip.")
        continue

    X_train_fold = X_num_train_full_fold[mask_ext_train_fold]
    X_test_fold  = X_num_test_full_fold[mask_ext_test_fold]

    # Labels : 1 = top extrêmes, 0 = bottom extrêmes
    train_df_fold["y"] = (train_df_fold["excess_252"] >= q_high_train_fold).astype(int)
    test_df_fold["y"]  = (test_df_fold["excess_252"] >= q_high_test_fold).astype(int)

    y_train_fold = train_df_fold["y"].values
    y_test_fold  = test_df_fold["y"].values

    print(f"Train extrêmes : {len(train_df_fold)}, Test extrêmes : {len(test_df_fold)}")
    print("Répartition des labels sur le TEST (extrêmes) :")
    print(test_df_fold["y"].value_counts(normalize=True).rename("proportion"))

    # 3) Standardisation
    scaler_fold = StandardScaler()
    X_train_scaled_fold = scaler_fold.fit_transform(X_train_fold)
    X_test_scaled_fold  = scaler_fold.transform(X_test_fold)

    # 4) XGBoost sur ce fold
    xgb_fold = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.6,
        reg_lambda=1.0,
        reg_alpha=0.1,
        objective="binary:logistic",
        eval_metric="auc",
        n_jobs=-1,
        random_state=0,
    )

    xgb_fold.fit(X_train_scaled_fold, y_train_fold)

    y_proba_fold = xgb_fold.predict_proba(X_test_scaled_fold)[:, 1]
    y_pred_fold  = (y_proba_fold > 0.5).astype(int)

    auc_fold = roc_auc_score(y_test_fold, y_proba_fold)
    print(f"\nAUC (test, fold {i}) : {auc_fold:.4f}")
    print(classification_report(y_test_fold, y_pred_fold, digits=3))

    # 5) Analyse portefeuille top fraction sur CE fold
    test_df_eval_fold = test_df_fold.copy().reset_index(drop=True)
    test_df_eval_fold["y_proba_xgb"] = y_proba_fold
    test_df_eval_fold["excess_252_clipped"] = test_df_eval_fold["excess_252"].clip(0.2, 5.0)

    q_top_fold = test_df_eval_fold["y_proba_xgb"].quantile(1 - TOP_K_FRACTION)
    top_fold = test_df_eval_fold[test_df_eval_fold["y_proba_xgb"] >= q_top_fold]
    rest_fold = test_df_eval_fold[test_df_eval_fold["y_proba_xgb"] < q_top_fold]

    mean_top  = top_fold["excess_252_clipped"].mean()
    mean_rest = rest_fold["excess_252_clipped"].mean()
    mean_all  = test_df_eval_fold["excess_252_clipped"].mean()

    print(f"\n=== Portefeuille XGBoost (fold {i}, top fraction vs reste) ===")
    print(f"Nb obs test extrêmes : {len(test_df_eval_fold)}, TOP : {len(top_fold)}, RESTE : {len(rest_fold)}")
    print("Perf moyenne 1 an vs S&P (excess_252_clipped):")
    print(" - TOP  :", mean_top)
    print(" - RESTE:", mean_rest)
    print(" - TOUT :", mean_all)

    # Petit t-test approximatif TOP vs RESTE
    top_ret = top_fold["excess_252_clipped"].values
    rest_ret = rest_fold["excess_252_clipped"].values
    mean_diff = top_ret.mean() - rest_ret.mean()
    std_diff = np.sqrt(top_ret.var(ddof=1)/len(top_ret) + rest_ret.var(ddof=1)/len(rest_ret))
    t_stat = mean_diff / (std_diff + 1e-12)

    print("\nTest simple TOP vs RESTE :")
    print("Différence de moyenne :", mean_diff)
    print("t-stat approx         :", t_stat)

    results.append({
        "fold": i,
        "train_end": train_end,
        "test_year": test_year,
        "n_train_ext": len(train_df_fold),
        "n_test_ext": len(test_df_fold),
        "auc": auc_fold,
        "mean_top": mean_top,
        "mean_rest": mean_rest,
        "mean_all": mean_all,
        "mean_diff": mean_diff,
        "t_stat": t_stat,
    })


# Résumé global des folds
print("\n" + "#"*70)
print("RÉSUMÉ DES FOLDS")
print("#"*70)

if len(results) == 0:
    print("Aucun fold valide (pas assez de données ?).")
else:
    res_df = pd.DataFrame(results)
    print(res_df[[
        "fold", "train_end", "test_year",
        "auc", "mean_top", "mean_rest", "mean_diff", "t_stat"
    ]])

    print("\nMoyennes globales sur tous les folds :")
    print("AUC moyen        :", res_df["auc"].mean())
    print("Diff TOP-RESTE   :", res_df["mean_diff"].mean())
    print("t-stat moyen     :", res_df["t_stat"].mean())
