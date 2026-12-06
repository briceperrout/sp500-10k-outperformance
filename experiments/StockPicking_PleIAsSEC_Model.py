#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
StockPicking_PleIAsSEC_TextNum_CleanPipeline.py

Objectif "quant-compatible" :
- Charger les fichiers PleIAs/SEC (features déjà calculées) pour 2000–2024
- Utiliser :
    * des variables numériques (prix/momentum, fondamentaux...)
    * + du TEXTE (TF-IDF) construit PROPREMENT (fit uniquement sur le TRAIN)
- Éviter le data leakage :
    * on exclut explicitement toute colonne liée à la perf future (excess_252, scores, ranks, etc.)
- Deux types de modèles :
    1) CLASSIFICATION extrêmes (top/bottom EXTREME_FRAC de excess_252)
        - LogisticRegression (class_weight="balanced")
        - XGBoost (scale_pos_weight)
    2) RÉGRESSION directe sur excess_252
        - Ridge
        - XGBoost Regressor

Pour chaque type :
    * Split global : train <= 2017, test >= 2018
    * Walk-forward année par année (sans test sur 2001)
    * Evaluation :
        - Classification : AUC + portefeuille TOP 20% vs RESTE basé sur les scores
        - Régression : R² + portefeuille TOP 20% vs RESTE basé sur y_pred
"""

import os
import glob

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score, classification_report, r2_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer

from scipy.sparse import csr_matrix, hstack

from xgboost import XGBClassifier, XGBRegressor


# =========================
# CONFIG
# =========================

DATA_DIR = "data_pleias_sec"

START_YEAR = 2000
END_YEAR = 2024

TRAIN_END_GLOBAL = 2017          # train <= 2017, test >= 2018
EXTREME_FRAC = 0.2               # top/bottom 20% pour le label binaire
TOP_K_FRACTION = 0.2             # top 20% du score / y_pred pour le portefeuille

MIN_TRAIN_CLF = 200              # seuil pour skipper un fold (classification)
MIN_TEST_CLF = 80
MIN_TRAIN_REG = 200              # seuil pour skipper un fold (régression)
MIN_TEST_REG = 80

RANDOM_STATE = 42

# TF-IDF
TFIDF_MAX_FEATURES = 5000
TFIDF_MIN_DF = 5
TFIDF_NGRAM_RANGE = (1, 2)


# =========================
# UTILITAIRES
# =========================

def load_pleias_sec_features(data_dir: str) -> pd.DataFrame:
    """
    Charge tous les fichiers pleias_sec_features_YYYY.csv dans data_dir
    et les concatène en un DataFrame unique.
    """
    pattern = os.path.join(data_dir, "pleias_sec_features_*.csv")
    files = sorted(glob.glob(pattern))

    if not files:
        raise FileNotFoundError(f"Aucun fichier trouvé avec le pattern : {pattern}")

    print("Chargement des fichiers PleIAs/SEC (features déjà calculées)...")
    dfs = []
    for f in files:
        print(f"  -> Chargement {os.path.basename(f)}")
        df_year = pd.read_csv(f)
        dfs.append(df_year)

    df_all = pd.concat(dfs, ignore_index=True)

    # Forcer year en int
    if "year" in df_all.columns:
        df_all["year"] = df_all["year"].astype(int)
    else:
        raise KeyError("La colonne 'year' est absente du dataset.")

    # Filtre sur la plage 2000–2024
    df_all = df_all[(df_all["year"] >= START_YEAR) & (df_all["year"] <= END_YEAR)].copy()

    print()
    print(f"Nombre total de filings chargés (toutes années) : {len(df_all)}")
    print("Années présentes dans les données :", sorted(df_all["year"].unique()))
    cols_disp = [c for c in ["year", "date", "ticker", "excess_252"] if c in df_all.columns]
    print("Exemple de lignes :")
    print(df_all[cols_disp].head())
    print()

    return df_all


def add_extreme_labels(df: pd.DataFrame,
                       extreme_frac: float = EXTREME_FRAC,
                       perf_col: str = "excess_252") -> pd.DataFrame:
    """
    Crée un label binaire y pour les extrêmes de performance (perf_col).

    - y = 1 pour le top extreme_frac (>= quantile 1 - extreme_frac)
    - y = 0 pour le bottom extreme_frac (<= quantile extreme_frac)
    - les observations intermédiaires sont supprimées
    """
    if perf_col not in df.columns:
        raise KeyError(f"Colonne de performance '{perf_col}' absente du DataFrame.")

    df = df.dropna(subset=[perf_col]).copy()

    q_low = df[perf_col].quantile(extreme_frac)
    q_high = df[perf_col].quantile(1 - extreme_frac)

    cond_bottom = df[perf_col] <= q_low
    cond_top = df[perf_col] >= q_high

    df_ext = df[cond_bottom | cond_top].copy()
    df_ext["y"] = (df_ext[perf_col] >= q_high).astype(int)

    print(f"Dataset extrêmes (perf_col='{perf_col}') : {len(df_ext)} observations")
    print("Répartition des labels (overall) :")
    print(df_ext["y"].value_counts(normalize=True).rename("proportion"))
    print()

    return df_ext


def select_numeric_features(df: pd.DataFrame) -> list:
    """
    Sélectionne les colonnes numériques à utiliser comme features,
    en excluant explicitement :
    - la cible (excess_252, excess_252_clipped, etc.)
    - les identifiants (year, id, cik, etc.)
    - les colonnes liées aux labels/targets/rangs/scores, etc. (leakage)
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    explicit_exclude = {
        "year",
        "y",
        "id",
        "cik",
        "gvkey",
        "permno",
        "permco",
        "sic",
        "sic2",
        "sic3",
        "sic4",
        "naics",
        "ticker_int",
        "shrcd",
        "exchcd",
        "excess_252",
        "excess_252_clipped",
    }

    leak_keywords = [
        "excess",
        "alpha",
        "ret",
        "return",
        "perf",
        "future",
        "fut",
        "label",
        "target",
        "rank",
        "score",
        "decile",
        "quintile",
        "bucket",
        "signal",
    ]

    candidate_num_cols = []
    for c in numeric_cols:
        if c in explicit_exclude:
            continue
        cl = c.lower()
        if any(k in cl for k in leak_keywords):
            continue
        candidate_num_cols.append(c)

    candidate_num_cols = sorted(candidate_num_cols)

    print("Création des features NUMÉRIQUES pour le modèle...")
    print("Colonnes numériques utilisées :")
    for c in candidate_num_cols:
        print("  -", c)
    print(f"Nombre de features numériques retenues : {len(candidate_num_cols)}")
    print()

    return candidate_num_cols


def detect_text_columns(df: pd.DataFrame) -> list:
    """
    Détection automatique des colonnes texte (dtype=object),
    en excluant année, ticker, date, etc.
    On va ensuite les concaténer pour alimenter TF-IDF.
    """
    obj_cols = df.select_dtypes(include=["object"]).columns.tolist()
    exclude = {"ticker", "date", "cusip", "company_name", "firm_name", "gvkey"}
    text_cols = [c for c in obj_cols if c not in exclude]

    if not text_cols:
        print("⚠ Aucune colonne texte détectée -> modèle NUMÉRIQUE SEUL.")
    else:
        print("Colonnes TEXT détectées pour TF-IDF :")
        for c in text_cols:
            print("  -", c)
    print()

    return text_cols


def build_text_series(df: pd.DataFrame, text_cols: list) -> pd.Series:
    """
    Construit une série texte unique en concaténant les colonnes text_cols.
    """
    if not text_cols:
        # Pas de texte
        return pd.Series([""] * len(df), index=df.index)

    # Remplacer NaN par "" et concaténer
    text_df = df[text_cols].fillna("")
    text_series = text_df.astype(str).agg(" ".join, axis=1)
    return text_series


def prepare_matrices_with_text(df_train: pd.DataFrame,
                               df_test: pd.DataFrame,
                               num_cols: list,
                               text_cols: list):
    """
    Construit X_train, X_test, y_train, y_test pour classification,
    avec :
      - numériques : imputer (médiane) + StandardScaler(with_mean=False)
      - texte      : TF-IDF (fit sur train, transform sur test)
    Puis concaténation sparse [num | text].
    """
    # ------- NUMÉRIQUE -------
    X_train_num_raw = df_train[num_cols].values
    X_test_num_raw = df_test[num_cols].values

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler(with_mean=False)

    X_train_num_imp = imputer.fit_transform(X_train_num_raw)
    X_test_num_imp = imputer.transform(X_test_num_raw)

    X_train_num_scaled = scaler.fit_transform(X_train_num_imp)
    X_test_num_scaled = scaler.transform(X_test_num_imp)

    X_train_num_sparse = csr_matrix(X_train_num_scaled)
    X_test_num_sparse = csr_matrix(X_test_num_scaled)

    # ------- TEXTE -------
    text_train = build_text_series(df_train, text_cols)
    text_test = build_text_series(df_test, text_cols)

    vectorizer = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        min_df=TFIDF_MIN_DF,
        ngram_range=TFIDF_NGRAM_RANGE
    )
    X_train_text = vectorizer.fit_transform(text_train)
    X_test_text = vectorizer.transform(text_test)

    # ------- CONCAT -------
    X_train = hstack([X_train_num_sparse, X_train_text])
    X_test = hstack([X_test_num_sparse, X_test_text])

    return X_train, X_test


def compute_portfolio_stats(df_test: pd.DataFrame,
                            scores: np.ndarray,
                            top_frac: float,
                            perf_col: str = "excess_252"):
    """
    Calcul des stats de portefeuille TOP vs RESTE (classement par scores décroissants).

    - scores = proba positive (classification) ou y_pred (régression)
    - perf_col = performance réalisée (excess_252 ou excess_252_clipped)

    Retourne : mean_top, mean_rest, diff, t_stat
    """
    n = len(df_test)
    if n == 0:
        return np.nan, np.nan, np.nan, np.nan

    k = int(np.floor(top_frac * n))
    if k < 1 or k >= n:
        return np.nan, np.nan, np.nan, np.nan

    if perf_col not in df_test.columns:
        raise KeyError(f"Colonne de performance '{perf_col}' absente de df_test.")

    order = np.argsort(-scores)  # tri décroissant
    top_idx = order[:k]
    rest_idx = order[k:]

    perf = df_test[perf_col].values
    top_perf = perf[top_idx]
    rest_perf = perf[rest_idx]

    mean_top = float(np.mean(top_perf))
    mean_rest = float(np.mean(rest_perf))
    diff = mean_top - mean_rest

    var_top = np.var(top_perf, ddof=1) if len(top_perf) > 1 else 0.0
    var_rest = np.var(rest_perf, ddof=1) if len(rest_perf) > 1 else 0.0
    se = np.sqrt(var_top / len(top_perf) + var_rest / len(rest_perf))
    t_stat = diff / se if se > 0 else np.nan

    return mean_top, mean_rest, diff, t_stat


# =========================
# MODÈLES
# =========================

def make_logreg_balanced():
    return LogisticRegression(
        max_iter=2000,
        C=1.0,
        solver="lbfgs",
        class_weight="balanced",
        random_state=RANDOM_STATE
    )


def make_xgb_clf(scale_pos_weight: float):
    return XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        tree_method="hist",
        scale_pos_weight=scale_pos_weight
    )


def make_ridge():
    return Ridge(
        alpha=1.0,
        random_state=RANDOM_STATE
    )


def make_xgb_reg():
    return XGBRegressor(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        tree_method="hist"
    )


# =========================
# EVAL CLASSIFICATION
# =========================

def global_split_eval_classification(df_ext: pd.DataFrame,
                                     num_cols: list,
                                     text_cols: list,
                                     train_end: int = TRAIN_END_GLOBAL):
    """
    Classification extrêmes : split global train <= train_end / test >= train_end+1
    """
    print("======================================================================")
    print(f"CLASSIFICATION - SPLIT GLOBAL : train <= {train_end}, test >= {train_end + 1}")
    print("======================================================================")

    train_mask = df_ext["year"] <= train_end
    test_mask = df_ext["year"] >= (train_end + 1)

    df_train = df_ext[train_mask].copy()
    df_test = df_ext[test_mask].copy()

    print(f"  Train extrêmes : {len(df_train)}, Test extrêmes : {len(df_test)}")
    print("Répartition des labels sur le TEST (extrêmes) :")
    print(df_test["y"].value_counts(normalize=True).rename("proportion"))
    print()

    X_train, X_test = prepare_matrices_with_text(df_train, df_test, num_cols, text_cols)
    y_train = df_train["y"].values
    y_test = df_test["y"].values

    perf_col = "excess_252_clipped" if "excess_252_clipped" in df_test.columns else "excess_252"

    # ----- LogReg -----
    print("Entraînement LogReg (texte + numérique, extrêmes)...\n")
    lr = make_logreg_balanced()
    lr.fit(X_train, y_train)
    proba_lr = lr.predict_proba(X_test)[:, 1]
    auc_lr = roc_auc_score(y_test, proba_lr)
    print("=== LogReg (texte+num, extrêmes) ===")
    print(f"AUC (test) : {auc_lr:.6f}")
    print(classification_report(y_test, lr.predict(X_test)))
    print()

    mean_top_lr, mean_rest_lr, diff_lr, t_lr = compute_portfolio_stats(df_test, proba_lr, TOP_K_FRACTION, perf_col)

    print("=== Portefeuille LogReg (global, top fraction vs reste) ===")
    print(f"Nb obs test : {len(df_test)}, TOP : {int(np.floor(TOP_K_FRACTION * len(df_test)))}, RESTE : {len(df_test) - int(np.floor(TOP_K_FRACTION * len(df_test)))}")
    print(f"Perf moyenne 1 an vs S&P ({perf_col}):")
    print(f" - TOP  : {mean_top_lr}")
    print(f" - RESTE: {mean_rest_lr}")
    print(f"Diff TOP - RESTE : {diff_lr}")
    print(f"t-stat approx     : {t_lr}")
    print()

    # ----- XGBoost -----
    print("Entraînement XGBoost (texte + numérique, extrêmes)...\n")
    n_pos = np.sum(y_train == 1)
    n_neg = np.sum(y_train == 0)
    scale_pos_weight = n_neg / n_pos if n_pos > 0 else 1.0

    xgb = make_xgb_clf(scale_pos_weight=scale_pos_weight)
    xgb.fit(X_train, y_train)
    proba_xgb = xgb.predict_proba(X_test)[:, 1]
    auc_xgb = roc_auc_score(y_test, proba_xgb)
    print("=== XGBoost (texte+num, extrêmes) ===")
    print(f"AUC (test) : {auc_xgb:.6f}")
    print(classification_report(y_test, xgb.predict(X_test)))
    print()

    mean_top_xgb, mean_rest_xgb, diff_xgb, t_xgb = compute_portfolio_stats(df_test, proba_xgb, TOP_K_FRACTION, perf_col)

    print("=== Portefeuille XGBoost (global, top fraction vs reste) ===")
    print(f"Nb obs test : {len(df_test)}, TOP : {int(np.floor(TOP_K_FRACTION * len(df_test)))}, RESTE : {len(df_test) - int(np.floor(TOP_K_FRACTION * len(df_test)))}")
    print(f"Perf moyenne 1 an vs S&P ({perf_col}):")
    print(f" - TOP  : {mean_top_xgb}")
    print(f" - RESTE: {mean_rest_xgb}")
    print(f"Diff TOP - RESTE : {diff_xgb}")
    print(f"t-stat approx     : {t_xgb}")
    print()

    return {
        "auc_lr": auc_lr,
        "diff_lr": diff_lr,
        "t_lr": t_lr,
        "auc_xgb": auc_xgb,
        "diff_xgb": diff_xgb,
        "t_xgb": t_xgb,
    }


def walk_forward_eval_classification(df_ext: pd.DataFrame,
                                     num_cols: list,
                                     text_cols: list):
    """
    Walk-forward classification 2000–2024 :
    pour chaque année t >= 2002 (et on skip 2001 explicitement),
      - train : années 2000..(t-1)
      - test  : année t
    """
    print("######################################################################")
    print("WALK-FORWARD CLASSIFICATION (texte + numérique)")
    print("######################################################################")

    years = sorted(df_ext["year"].unique())
    print("Années disponibles :", f"{years[0]}–{years[-1]}")
    print()

    perf_col = "excess_252_clipped" if "excess_252_clipped" in df_ext.columns else "excess_252"

    rows = []

    for test_year in years:
        # Pas de test sur 2000 ni 2001
        if test_year <= 2001:
            continue

        train_end = test_year - 1

        df_train = df_ext[(df_ext["year"] >= START_YEAR) & (df_ext["year"] <= train_end)].copy()
        df_test = df_ext[df_ext["year"] == test_year].copy()

        n_train = len(df_train)
        n_test = len(df_test)

        if (n_train < MIN_TRAIN_CLF) or (n_test < MIN_TEST_CLF):
            print("======================================================================")
            print(f"FOLD CLF {test_year} : train {START_YEAR}–{train_end}, test {test_year}")
            print(f"⚠ Fold trop petit (train={n_train}, test={n_test}), on skip.")
            print()
            continue

        print("======================================================================")
        print(f"FOLD CLF : train {START_YEAR}–{train_end}, test {test_year}")
        print("======================================================================")

        print(f"Train extrêmes : {n_train}, Test extrêmes : {n_test}")
        print("Répartition des labels sur le TEST (extrêmes) :")
        print(df_test["y"].value_counts(normalize=True).rename("proportion"))
        print()

        X_train, X_test = prepare_matrices_with_text(df_train, df_test, num_cols, text_cols)
        y_train = df_train["y"].values
        y_test = df_test["y"].values

        # LogReg
        lr = make_logreg_balanced()
        lr.fit(X_train, y_train)
        proba_lr = lr.predict_proba(X_test)[:, 1]
        auc_lr = roc_auc_score(y_test, proba_lr)

        print(f"AUC (test, fold {test_year}, LogReg) : {auc_lr:.4f}")
        print(classification_report(y_test, lr.predict(X_test)))
        print()

        mean_top_lr, mean_rest_lr, diff_lr, t_lr = compute_portfolio_stats(df_test, proba_lr, TOP_K_FRACTION, perf_col)

        print(f"=== Portefeuille LogReg (fold {test_year}, top {int(TOP_K_FRACTION*100)}% vs reste) ===")
        print(f"Nb obs test extrêmes : {len(df_test)}, TOP : {int(np.floor(TOP_K_FRACTION * len(df_test)))}, RESTE : {len(df_test) - int(np.floor(TOP_K_FRACTION * len(df_test)))}")
        print(f"Perf moyenne 1 an vs S&P ({perf_col}):")
        print(f" - TOP  : {mean_top_lr}")
        print(f" - RESTE: {mean_rest_lr}")
        print(f"Diff TOP - RESTE : {diff_lr}")
        print(f"t-stat approx     : {t_lr}")
        print()

        # XGBoost
        n_pos = np.sum(y_train == 1)
        n_neg = np.sum(y_train == 0)
        scale_pos_weight = n_neg / n_pos if n_pos > 0 else 1.0

        xgb = make_xgb_clf(scale_pos_weight=scale_pos_weight)
        xgb.fit(X_train, y_train)
        proba_xgb = xgb.predict_proba(X_test)[:, 1]
        auc_xgb = roc_auc_score(y_test, proba_xgb)

        print(f"AUC (test, fold {test_year}, XGBoost) : {auc_xgb:.4f}")
        print(classification_report(y_test, xgb.predict(X_test)))
        print()

        mean_top_xgb, mean_rest_xgb, diff_xgb, t_xgb = compute_portfolio_stats(df_test, proba_xgb, TOP_K_FRACTION, perf_col)

        print(f"=== Portefeuille XGBoost (fold {test_year}, top {int(TOP_K_FRACTION*100)}% vs reste) ===")
        print(f"Nb obs test extrêmes : {len(df_test)}, TOP : {int(np.floor(TOP_K_FRACTION * len(df_test)))}, RESTE : {len(df_test) - int(np.floor(TOP_K_FRACTION * len(df_test)))}")
        print(f"Perf moyenne 1 an vs S&P ({perf_col}):")
        print(f" - TOP  : {mean_top_xgb}")
        print(f" - RESTE: {mean_rest_xgb}")
        print(f"Diff TOP - RESTE : {diff_xgb}")
        print(f"t-stat approx     : {t_xgb}")
        print()

        rows.append({
            "train_end": train_end,
            "test_year": test_year,
            "auc_lr": auc_lr,
            "mean_diff_lr": diff_lr,
            "t_stat_lr": t_lr,
            "auc_xgb": auc_xgb,
            "mean_diff_xgb": diff_xgb,
            "t_stat_xgb": t_xgb,
        })

    if not rows:
        print("Aucun fold CLF valide.")
        return None

    summary = pd.DataFrame(rows)
    print("######################################################################")
    print("RÉSUMÉ DES FOLDS CLF (LogReg + XGBoost, texte+num)")
    print("######################################################################")
    print(summary)
    print()
    print("Moyennes globales CLF :")
    print(f"AUC moyen LogReg       : {summary['auc_lr'].mean()}")
    print(f"AUC moyen XGBoost      : {summary['auc_xgb'].mean()}")
    print(f"Diff TOP-RESTE LogReg  : {summary['mean_diff_lr'].mean()}")
    print(f"Diff TOP-RESTE XGBoost : {summary['mean_diff_xgb'].mean()}")
    print(f"t-stat moyen LogReg    : {summary['t_stat_lr'].mean()}")
    print(f"t-stat moyen XGBoost   : {summary['t_stat_xgb'].mean()}")
    print()

    return summary


# =========================
# EVAL RÉGRESSION
# =========================

def global_split_eval_regression(df: pd.DataFrame,
                                 num_cols: list,
                                 text_cols: list,
                                 train_end: int = TRAIN_END_GLOBAL,
                                 perf_col: str = "excess_252"):
    """
    Régression sur excess_252 (toutes obs avec perf non nulle),
    split global train <= train_end / test >= train_end+1
    """
    print("======================================================================")
    print(f"RÉGRESSION - SPLIT GLOBAL : train <= {train_end}, test >= {train_end + 1}")
    print("======================================================================")

    df = df.dropna(subset=[perf_col]).copy()

    train_mask = df["year"] <= train_end
    test_mask = df["year"] >= (train_end + 1)

    df_train = df[train_mask].copy()
    df_test = df[test_mask].copy()

    print(f"  Train observations : {len(df_train)}, Test observations : {len(df_test)}")
    print()

    X_train, X_test = prepare_matrices_with_text(df_train, df_test, num_cols, text_cols)
    y_train = df_train[perf_col].values
    y_test = df_test[perf_col].values

    # Ridge
    print("Entraînement Ridge (texte + numérique, régression)...\n")
    ridge = make_ridge()
    ridge.fit(X_train, y_train)
    y_pred_ridge = ridge.predict(X_test)
    r2_ridge = r2_score(y_test, y_pred_ridge)
    print("=== Ridge (texte+num, régression) ===")
    print(f"R² (test) : {r2_ridge:.6f}")
    print()

    mean_top_ridge, mean_rest_ridge, diff_ridge, t_ridge = compute_portfolio_stats(df_test, y_pred_ridge, TOP_K_FRACTION, perf_col)

    print("=== Portefeuille Ridge (global, top fraction vs reste) ===")
    print(f"Nb obs test : {len(df_test)}, TOP : {int(np.floor(TOP_K_FRACTION * len(df_test)))}, RESTE : {len(df_test) - int(np.floor(TOP_K_FRACTION * len(df_test)))}")
    print(f"Perf moyenne 1 an vs S&P ({perf_col}):")
    print(f" - TOP  : {mean_top_ridge}")
    print(f" - RESTE: {mean_rest_ridge}")
    print(f"Diff TOP - RESTE : {diff_ridge}")
    print(f"t-stat approx     : {t_ridge}")
    print()

    # XGBRegressor
    print("Entraînement XGBoostReg (texte + numérique, régression)...\n")
    xgb_reg = make_xgb_reg()
    xgb_reg.fit(X_train, y_train)
    y_pred_xgb = xgb_reg.predict(X_test)
    r2_xgb = r2_score(y_test, y_pred_xgb)
    print("=== XGBoostReg (texte+num, régression) ===")
    print(f"R² (test) : {r2_xgb:.6f}")
    print()

    mean_top_xgb, mean_rest_xgb, diff_xgb, t_xgb = compute_portfolio_stats(df_test, y_pred_xgb, TOP_K_FRACTION, perf_col)

    print("=== Portefeuille XGBoostReg (global, top fraction vs reste) ===")
    print(f"Nb obs test : {len(df_test)}, TOP : {int(np.floor(TOP_K_FRACTION * len(df_test)))}, RESTE : {len(df_test) - int(np.floor(TOP_K_FRACTION * len(df_test)))}")
    print(f"Perf moyenne 1 an vs S&P ({perf_col}):")
    print(f" - TOP  : {mean_top_xgb}")
    print(f" - RESTE: {mean_rest_xgb}")
    print(f"Diff TOP - RESTE : {diff_xgb}")
    print(f"t-stat approx     : {t_xgb}")
    print()

    return {
        "r2_ridge": r2_ridge,
        "diff_ridge": diff_ridge,
        "t_ridge": t_ridge,
        "r2_xgb": r2_xgb,
        "diff_xgb": diff_xgb,
        "t_xgb": t_xgb,
    }


def walk_forward_eval_regression(df: pd.DataFrame,
                                 num_cols: list,
                                 text_cols: list,
                                 perf_col: str = "excess_252"):
    """
    Walk-forward régression 2000–2024 :
    pour chaque année t >= 2002,
      - train : années 2000..(t-1)
      - test  : année t
    """
    print("######################################################################")
    print("WALK-FORWARD RÉGRESSION (texte + numérique)")
    print("######################################################################")

    df = df.dropna(subset=[perf_col]).copy()

    years = sorted(df["year"].unique())
    print("Années disponibles :", f"{years[0]}–{years[-1]}")
    print()

    rows = []

    for test_year in years:
        if test_year <= 2001:
            continue

        train_end = test_year - 1

        df_train = df[(df["year"] >= START_YEAR) & (df["year"] <= train_end)].copy()
        df_test = df[df["year"] == test_year].copy()

        n_train = len(df_train)
        n_test = len(df_test)

        if (n_train < MIN_TRAIN_REG) or (n_test < MIN_TEST_REG):
            print("======================================================================")
            print(f"FOLD REG {test_year} : train {START_YEAR}–{train_end}, test {test_year}")
            print(f"⚠ Fold trop petit (train={n_train}, test={n_test}), on skip.")
            print()
            continue

        print("======================================================================")
        print(f"FOLD REG : train {START_YEAR}–{train_end}, test {test_year}")
        print("======================================================================")

        print(f"Train obs : {n_train}, Test obs : {n_test}")
        print()

        X_train, X_test = prepare_matrices_with_text(df_train, df_test, num_cols, text_cols)
        y_train = df_train[perf_col].values
        y_test = df_test[perf_col].values

        # Ridge
        ridge = make_ridge()
        ridge.fit(X_train, y_train)
        y_pred_ridge = ridge.predict(X_test)
        r2_ridge = r2_score(y_test, y_pred_ridge)

        mean_top_ridge, mean_rest_ridge, diff_ridge, t_ridge = compute_portfolio_stats(df_test, y_pred_ridge, TOP_K_FRACTION, perf_col)

        print(f"Ridge - R² (test, {test_year}) : {r2_ridge:.4f}")
        print(f"Portefeuille Ridge (fold {test_year}) :")
        print(f" - TOP  : {mean_top_ridge}")
        print(f" - RESTE: {mean_rest_ridge}")
        print(f"Diff TOP - RESTE : {diff_ridge}")
        print(f"t-stat approx     : {t_ridge}")
        print()

        # XGBReg
        xgb_reg = make_xgb_reg()
        xgb_reg.fit(X_train, y_train)
        y_pred_xgb = xgb_reg.predict(X_test)
        r2_xgb = r2_score(y_test, y_pred_xgb)

        mean_top_xgb, mean_rest_xgb, diff_xgb, t_xgb = compute_portfolio_stats(df_test, y_pred_xgb, TOP_K_FRACTION, perf_col)

        print(f"XGBReg - R² (test, {test_year}) : {r2_xgb:.4f}")
        print(f"Portefeuille XGBReg (fold {test_year}) :")
        print(f" - TOP  : {mean_top_xgb}")
        print(f" - RESTE: {mean_rest_xgb}")
        print(f"Diff TOP - RESTE : {diff_xgb}")
        print(f"t-stat approx     : {t_xgb}")
        print()

        rows.append({
            "train_end": train_end,
            "test_year": test_year,
            "r2_ridge": r2_ridge,
            "mean_diff_ridge": diff_ridge,
            "t_stat_ridge": t_ridge,
            "r2_xgb": r2_xgb,
            "mean_diff_xgb": diff_xgb,
            "t_stat_xgb": t_xgb,
        })

    if not rows:
        print("Aucun fold REG valide.")
        return None

    summary = pd.DataFrame(rows)
    print("######################################################################")
    print("RÉSUMÉ DES FOLDS REG (Ridge + XGBReg, texte+num)")
    print("######################################################################")
    print(summary)
    print()
    print("Moyennes globales REG :")
    print(f"R² moyen Ridge        : {summary['r2_ridge'].mean()}")
    print(f"R² moyen XGBReg       : {summary['r2_xgb'].mean()}")
    print(f"Diff TOP-RESTE Ridge  : {summary['mean_diff_ridge'].mean()}")
    print(f"Diff TOP-RESTE XGBReg : {summary['mean_diff_xgb'].mean()}")
    print(f"t-stat moyen Ridge    : {summary['t_stat_ridge'].mean()}")
    print(f"t-stat moyen XGBReg   : {summary['t_stat_xgb'].mean()}")
    print()

    return summary


# =========================
# MAIN
# =========================

if __name__ == "__main__":
    # 1) Chargement des données
    df_all = load_pleias_sec_features(DATA_DIR)

    # 2) Features numériques + colonnes texte
    num_feature_cols = select_numeric_features(df_all)
    text_cols = detect_text_columns(df_all)

    # 3) CLASSIFICATION extrêmes (sur df_ext)
    df_ext = add_extreme_labels(df_all, extreme_frac=EXTREME_FRAC, perf_col="excess_252")

    print("######################## CLASSIFICATION (extrêmes) ########################")
    global_results_clf = global_split_eval_classification(df_ext, num_feature_cols, text_cols, train_end=TRAIN_END_GLOBAL)

    wf_summary_clf = walk_forward_eval_classification(df_ext, num_feature_cols, text_cols)

    # 4) RÉGRESSION (sur toute la perf)
    print("######################## RÉGRESSION (excess_252) ########################")
    global_results_reg = global_split_eval_regression(df_all, num_feature_cols, text_cols,
                                                      train_end=TRAIN_END_GLOBAL,
                                                      perf_col="excess_252")

    wf_summary_reg = walk_forward_eval_regression(df_all, num_feature_cols, text_cols,
                                                  perf_col="excess_252")
