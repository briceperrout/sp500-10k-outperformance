"""Modèle final du projet (version présentée en cours, décembre 2025).

Pipeline : variables de marché et de prix calculées AVANT chaque 10-K, cible = rendement à 1 an
relatif au S&P 500 en z-score par année, entraînement sur les 30 % extrêmes, walk-forward annuel
(LogReg et XGBoost), clustering KMeans de « styles », portefeuilles filtrés par cluster.

Conservé tel quel, à un chemin de fichier et une conversion de date (pandas 3) près. Ses limites d'évaluation sont décrites dans le
README et corrigées dans src/evaluation_corrigee.py.

Usage : python -m src.model_final
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
import warnings

from datasets import load_dataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from xgboost import XGBClassifier

# -----------------------------------------------------
# 0. Configs générales
# -----------------------------------------------------

PRICE_START = "2010-01-01"

# Hyperparamètres "globaux"
EXTREME_FRAC = 0.3        # top / bottom 30% des perfs vs S&P (en z-score)
TOP_K_FRACTION = 0.2      # top 20% pour l'analyse portefeuille

# Clustering
N_CLUSTERS = 4

warnings.filterwarnings("ignore", category=FutureWarning, module="yfinance")


# -----------------------------------------------------
# 1. Charger le dataset HF + mapping CIK -> Ticker
# -----------------------------------------------------

print("Chargement du dataset SP500-EDGAR-10K...")
ds = load_dataset("jlohding/sp500-edgar-10k", split="train")

def add_texts_and_year(row):
    """
    Concatène Item 1 + 1A + 7 en full_text, et ajoute l'année.
    (Même si on n'utilise pas le texte ici, ça homogénéise les traitements.)
    """
    parts = []
    for key in ["item_1", "item_1a", "item_7"]:
        txt = row.get(key)
        if txt is not None:
            parts.append(txt)
    row["full_text"] = "\n\n".join(parts) if parts else None
    row["year"] = pd.to_datetime(row["date"]).year
    return row

ds = ds.map(add_texts_and_year)

# On garde uniquement les filings avec texte "suffisant" + 252_day_return non nul
ds = ds.filter(lambda x: x["full_text"] is not None and len(x["full_text"]) > 200)
df = pd.DataFrame(ds)

df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")  # pandas 3 : même précision des deux côtés
df = df.dropna(subset=["252_day_return"])

print(f"Filings après filtrage texte + 252_day_return : {len(df)}")

print("Chargement du mapping CIK -> ticker...")
map_df = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "cik_ticker.csv")
print("Colonnes mapping brutes :", map_df.columns.tolist())

# normalisation des noms de colonnes
map_df.columns = [c.strip().lower() for c in map_df.columns]
df.columns     = [c.strip().lower() for c in df.columns]

print("Colonnes df normalisées      :", df.columns.tolist())
print("Colonnes mapping normalisées :", map_df.columns.tolist())

# renommer 'symbol' en 'ticker' si besoin
if "symbol" in map_df.columns:
    map_df = map_df.rename(columns={"symbol": "ticker"})
print("Colonnes mapping après rename symbol->ticker :", map_df.columns.tolist())

df["cik"] = df["cik"].astype(int)
map_df["cik"] = map_df["cik"].astype(int)

map_df = map_df[["cik", "ticker"]]

df = df.merge(map_df, on="cik", how="inner")
print("Filings après merge avec tickers :", len(df))
print(df[["cik", "ticker", "company"]].head())


# -----------------------------------------------------
# 2. S&P 500 : fwd 1 an (252j)
# -----------------------------------------------------

print("Téléchargement du S&P 500 (^GSPC)...")
raw_spx = yf.download("^GSPC", start=PRICE_START, auto_adjust=False, progress=False)

if isinstance(raw_spx.columns, pd.MultiIndex):
    level0 = raw_spx.columns.get_level_values(0)
    if "Adj Close" in level0:
        px_spx = raw_spx["Adj Close"]["^GSPC"]
    else:
        px_spx = raw_spx["Close"]["^GSPC"]
else:
    if "Adj Close" in raw_spx.columns:
        px_spx = raw_spx["Adj Close"]
    else:
        px_spx = raw_spx["Close"]

spx = px_spx.to_frame("spx_close")
spx["spx_fwd_252"] = spx["spx_close"].shift(-252) / spx["spx_close"]
spx = spx.dropna(subset=["spx_fwd_252"]).reset_index().rename(columns={"Date": "date"})
spx["date"] = pd.to_datetime(spx["date"]).astype("datetime64[ns]")  # pandas 3 : même précision des deux côtés

df = df.sort_values("date")
spx = spx.sort_values("date")

print("Merge filings avec S&P 500 (fwd 252j)...")
df = pd.merge_asof(
    df,
    spx[["date", "spx_fwd_252"]],
    on="date",
    direction="backward"
)
print("Nb de filings après merge SPX :", len(df))


# -----------------------------------------------------
# 3. Features de prix AVANT le filing (momentum, vol, drawdown)
# -----------------------------------------------------

def compute_price_features_for_ticker(ticker, sub_df):
    """
    sub_df : sous-dataframe pour un ticker (colonnes 'date', etc.)
    On renvoie un DF indexé comme sub_df avec :
    mom_63, mom_126, mom_252, vol_63, dd_252
    """
    start = sub_df["date"].min() - pd.Timedelta(days=400)
    end   = sub_df["date"].max() + pd.Timedelta(days=1)

    try:
        px = yf.download(
            ticker,
            start=start.strftime("%Y-%m-%d"),
            end=end.strftime("%Y-%m-%d"),
            auto_adjust=False,
            progress=False
        )
    except Exception:
        return pd.DataFrame(index=sub_df.index)

    if px.empty:
        return pd.DataFrame(index=sub_df.index)

    # Récupération du 'close' (Adj Close si dispo, sinon Close)
    if isinstance(px.columns, pd.MultiIndex):
        level0 = px.columns.get_level_values(0)
        if "Adj Close" in level0:
            try:
                close = px["Adj Close"][ticker]
            except KeyError:
                close = px["Adj Close"].iloc[:, 0]
        else:
            try:
                close = px["Close"][ticker]
            except KeyError:
                close = px["Close"].iloc[:, 0]
    else:
        if "Adj Close" in px.columns:
            close = px["Adj Close"]
        else:
            close = px["Close"]

    close = close.dropna()
    if close.empty:
        return pd.DataFrame(index=sub_df.index)

    close = close.to_frame("close")
    close["ret"] = close["close"].pct_change()

    feats = []
    for idx, row in sub_df.iterrows():
        d = row["date"]
        hist = close[close.index < d]

        if len(hist) < 260:
            feats.append({"mom_63": np.nan,
                          "mom_126": np.nan,
                          "mom_252": np.nan,
                          "vol_63": np.nan,
                          "dd_252": np.nan})
            continue

        h_63  = hist.iloc[-63:]
        h_126 = hist.iloc[-126:]
        h_252 = hist.iloc[-252:]

        mom_63  = h_63["close"].iloc[-1] / h_63["close"].iloc[0]
        mom_126 = h_126["close"].iloc[-1] / h_126["close"].iloc[0]
        mom_252 = h_252["close"].iloc[-1] / h_252["close"].iloc[0]

        vol_63 = h_63["ret"].std()

        running_max = h_252["close"].cummax()
        drawdowns = h_252["close"] / running_max - 1
        dd_252 = drawdowns.min()  # négatif

        feats.append({
            "mom_63": mom_63,
            "mom_126": mom_126,
            "mom_252": mom_252,
            "vol_63": vol_63,
            "dd_252": dd_252,
        })

    feats_df = pd.DataFrame(feats, index=sub_df.index)
    return feats_df


print("Calcul des features de prix (peut prendre un peu de temps)...")
price_feats_list = []
for ticker, sub in df.groupby("ticker"):
    feats_t = compute_price_features_for_ticker(ticker, sub)
    price_feats_list.append(feats_t)

price_feats = pd.concat(price_feats_list).sort_index()
df = pd.concat([df, price_feats], axis=1)

df = df.dropna(subset=["mom_63", "mom_126", "mom_252", "vol_63", "dd_252"])
print("Filings après ajout des features de prix :", len(df))


# -----------------------------------------------------
# 4. Label : excess_252 + log + z-score par année
# -----------------------------------------------------

print("Création du label excess_252 + transformations (log, z-score année)...")

# excess_252 brut
df["excess_252"] = df["252_day_return"] / df["spx_fwd_252"]
df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["excess_252"])

# version log (avec clipping pour éviter outliers extrêmes)
df["excess_252_log"] = np.log(df["excess_252"].clip(1e-3, 10))

# z-score par année (on retire le niveau macro)
df["excess_252_year_z"] = df.groupby("year")["excess_252_log"].transform(
    lambda x: (x - x.mean()) / (x.std() + 1e-8)
)

# version clipped pour les perfs de portefeuille (en ratio vs S&P)
df["excess_252_clipped"] = df["excess_252"].clip(0.2, 5.0)

print("Exemple de stats sur le label z-score par année :")
print(df.groupby("year")["excess_252_year_z"].agg(["mean", "std"]).head())


# -----------------------------------------------------
# 5. Features numériques (supervisé)
# -----------------------------------------------------

print("Création des autres features numériques...")

df["log_mkt_cap"] = np.log(df["mkt_cap"].where(df["mkt_cap"] > 0))

# conversion explicite de SIC en numérique
df["sic_num"] = pd.to_numeric(df["sic"], errors="coerce")

df["covid_flag"] = (df["year"] >= 2020).astype(int)  # utilisé pour le modèle, PAS pour le clustering

num_cols = [
    "log_mkt_cap",
    "sic_num",
    "covid_flag",
    "mom_63",
    "mom_126",
    "mom_252",
    "vol_63",
    "dd_252",
]

X_num_all = df[num_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
print("Features numériques utilisées :", num_cols)
print("Shape X_num_all :", X_num_all.shape)


# -----------------------------------------------------
# 6. ÉTAPE A : Clustering "style" (KMeans) SANS covid_flag
# -----------------------------------------------------

print("\n" + "#"*70)
print("ÉTAPE A : Clustering style (KMeans) sans covid_flag")
print("#"*70)

# On choisit des features plus "structurelles" pour les styles
style_features = ["log_mkt_cap", "sic_num", "mom_252", "vol_63", "dd_252"]

df_style = df[["year"] + style_features].copy()

# S'assurer que tout est bien numérique
for col in style_features:
    df_style[col] = pd.to_numeric(df_style[col], errors="coerce")

# Normalisation par année pour neutraliser le niveau de marché
for col in style_features:
    df_style[col + "_year_std"] = df_style.groupby("year")[col].transform(
        lambda x: (x - x.mean()) / (x.std() + 1e-8)
    )

style_cols_norm = [c + "_year_std" for c in style_features]

X_style = df_style[style_cols_norm].replace([np.inf, -np.inf], np.nan).fillna(0.0).values

style_scaler = StandardScaler()
X_style_scaled = style_scaler.fit_transform(X_style)

kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=0, n_init=20)
cluster_ids = kmeans.fit_predict(X_style_scaled)
df["cluster_id"] = cluster_ids.astype(int)

print("Répartition des clusters (n_obs) :")
print(df["cluster_id"].value_counts().sort_index())


# -----------------------------------------------------
# 7. Fonction générique : walk-forward 1 an (global)
# -----------------------------------------------------

def run_walk_forward_1y_scenario(df, X_num, train_start, test_start, test_end, scenario_name):
    """
    Walk-forward 1 an pour un scénario donné (GLOBAL) :
    - train_start : première année incluse en TRAIN (année >= train_start)
    - test_start, test_end : années de TEST incluses
    - Label = extrêmes (top/bottom) de excess_252_year_z
    - Perf portefeuille = excess_252_clipped
    """
    print("\n" + "#"*70)
    print(f"WALK-FORWARD 1 AN - SCÉNARIO: {scenario_name}")
    print(f"Train_start={train_start}, Test={test_start}–{test_end}")
    print("#"*70)

    years = sorted(df["year"].unique())
    print("Années disponibles dans df :", years)

    results = []

    for test_year in years:
        if test_year < test_start or test_year > test_end:
            continue

        print("\n" + "="*70)
        print(f"FOLD test_year = {test_year}")
        print("="*70)

        # Train : toutes les années >= train_start et < test_year
        train_mask = (df["year"] >= train_start) & (df["year"] < test_year)
        test_mask  = (df["year"] == test_year)

        train_df_full = df.loc[train_mask].copy()
        test_df_full  = df.loc[test_mask].copy()

        # Filtrage extrêmes sur le label z-score (GLOBAL EXTREME_FRAC)
        q_low_train  = train_df_full["excess_252_year_z"].quantile(EXTREME_FRAC)
        q_high_train = train_df_full["excess_252_year_z"].quantile(1 - EXTREME_FRAC)

        q_low_test   = test_df_full["excess_252_year_z"].quantile(EXTREME_FRAC)
        q_high_test  = test_df_full["excess_252_year_z"].quantile(1 - EXTREME_FRAC)

        mask_ext_train = (
            (train_df_full["excess_252_year_z"] <= q_low_train) |
            (train_df_full["excess_252_year_z"] >= q_high_train)
        ).to_numpy()

        mask_ext_test = (
            (test_df_full["excess_252_year_z"] <= q_low_test) |
            (test_df_full["excess_252_year_z"] >= q_high_test)
        ).to_numpy()

        train_df = train_df_full.loc[mask_ext_train].copy()
        test_df  = test_df_full.loc[mask_ext_test].copy()

        if len(train_df) < 100 or len(test_df) < 50:
            print(f"[SKIP] train_ext={len(train_df)}, test_ext={len(test_df)}")
            continue

        X_train = X_num.loc[train_df.index].values
        X_test  = X_num.loc[test_df.index].values

        # Labels : 1 = top extrêmes, 0 = bottom extrêmes
        train_df["y"] = (train_df["excess_252_year_z"] >= q_high_train).astype(int)
        test_df["y"]  = (test_df["excess_252_year_z"] >= q_high_test).astype(int)

        y_train = train_df["y"].values
        y_test  = test_df["y"].values

        print(f"Train extrêmes : {len(train_df)}, Test extrêmes : {len(test_df)}")
        print("Répartition des labels sur le TEST (extrêmes) :")
        print(test_df["y"].value_counts(normalize=True).rename("proportion"))

        # Standardisation
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled  = scaler.transform(X_test)

        # LogReg
        lr = LogisticRegression(max_iter=1000, n_jobs=-1)
        lr.fit(X_train_scaled, y_train)
        y_proba_lr = lr.predict_proba(X_test_scaled)[:, 1]
        auc_lr = roc_auc_score(y_test, y_proba_lr)

        # XGBoost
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
        xgb.fit(X_train_scaled, y_train)
        y_proba_xgb = xgb.predict_proba(X_test_scaled)[:, 1]
        y_pred_xgb  = (y_proba_xgb > 0.5).astype(int)
        auc_xgb = roc_auc_score(y_test, y_proba_xgb)

        print(f"\nAUC LogReg (test {test_year}) : {auc_lr:.4f}")
        print(f"AUC XGBoost (test {test_year}) : {auc_xgb:.4f}")
        print(classification_report(y_test, y_pred_xgb, digits=3))

        # Portefeuille TOP K% (global) dans les extrêmes pour cette année
        test_eval = test_df.copy().reset_index(drop=True)
        test_eval["y_proba_xgb"] = y_proba_xgb

        excess_clip_col = "excess_252_clipped"

        q_top = test_eval["y_proba_xgb"].quantile(1 - TOP_K_FRACTION)
        top = test_eval[test_eval["y_proba_xgb"] >= q_top]
        rest = test_eval[test_eval["y_proba_xgb"] < q_top]

        mean_top  = top[excess_clip_col].mean()
        mean_rest = rest[excess_clip_col].mean()
        mean_all  = test_eval[excess_clip_col].mean()
        mean_diff = mean_top - mean_rest

        # t-stat approx
        top_ret  = top[excess_clip_col].values
        rest_ret = rest[excess_clip_col].values
        std_diff = np.sqrt(
            top_ret.var(ddof=1) / len(top_ret) +
            rest_ret.var(ddof=1) / len(rest_ret)
        )
        t_stat = mean_diff / (std_diff + 1e-12)

        print("\n=== Portefeuille XGBoost (TOP vs reste, extrêmes, année", test_year, ") ===")
        print(f"Nb obs test extrêmes : {len(test_eval)}, TOP : {len(top)}, RESTE : {len(rest)}")
        print("Perf moyenne 1 an vs S&P (excess_252_clipped):")
        print(" - TOP  :", mean_top)
        print(" - RESTE:", mean_rest)
        print(" - TOUT :", mean_all)
        print("Diff TOP-RESTE :", mean_diff)
        print("t-stat approx  :", t_stat)

        results.append({
            "test_year": test_year,
            "n_train_ext": len(train_df),
            "n_test_ext": len(test_df),
            "auc_lr": auc_lr,
            "auc_xgb": auc_xgb,
            "mean_top": mean_top,
            "mean_rest": mean_rest,
            "mean_all": mean_all,
            "mean_diff": mean_diff,
            "t_stat": t_stat,
        })

    print("\n" + "#"*70)
    print(f"RÉSUMÉ GLOBAL WALK-FORWARD 1 AN - {scenario_name}")
    print("#"*70)

    if not results:
        print("Aucun fold valide pour ce scénario.")
        return None

    res_df = pd.DataFrame(results)
    print(res_df[[
        "test_year", "n_train_ext", "n_test_ext",
        "auc_lr", "auc_xgb", "mean_top", "mean_rest", "mean_diff", "t_stat"
    ]])

    print("\nMoyennes globales :")
    print("AUC LogReg moyen :", res_df["auc_lr"].mean())
    print("AUC XGBoost moyen :", res_df["auc_xgb"].mean())
    print("Diff TOP-RESTE   :", res_df["mean_diff"].mean())
    print("t-stat moyen     :", res_df["t_stat"].mean())

    return res_df


# -----------------------------------------------------
# 8. ÉTAPE B (1) : Walk-forward global AVEC filtre de clusters
# -----------------------------------------------------

def build_cluster_constrained_portfolio(test_eval, proba_col, cluster_col, top_fraction, cluster_policy):
    """
    Construit un portefeuille TOP K% global,
    puis applique une post-filtration par cluster :
      - exclusion de certains clusters,
      - plafond de poids par cluster, avec ordre de priorité.

    cluster_policy:
      {
        "exclude": [cluster_ids...],
        "max_fraction": {cluster_id: max_fraction_in_top, ...},
        "fill_priority": [cluster_ids dans l'ordre]
      }
    """
    df_sorted = test_eval.sort_values(proba_col, ascending=False).reset_index(drop=True)

    excluded = set(cluster_policy.get("exclude", []))
    max_fraction = cluster_policy.get("max_fraction", {})
    fill_priority = cluster_policy.get("fill_priority", [])

    n_total = len(df_sorted)
    target_n = max(1, int(np.floor(top_fraction * n_total)))

    # On part des candidats hors clusters exclus
    candidates = df_sorted[~df_sorted[cluster_col].isin(excluded)].copy()

    selected_indices = []

    # Allocation initiale par priorité de cluster
    for cid in fill_priority:
        if len(selected_indices) >= target_n:
            break

        cluster_rows = candidates[candidates[cluster_col] == cid]
        if cluster_rows.empty:
            continue

        cap_frac = max_fraction.get(cid, 1.0)
        cap_n = int(np.floor(cap_frac * target_n))

        remaining_slots = target_n - len(selected_indices)
        if remaining_slots <= 0:
            break

        n_to_take = min(cap_n, remaining_slots, len(cluster_rows))
        if n_to_take <= 0:
            continue

        selected_indices.extend(cluster_rows.index[:n_to_take].tolist())

    # Si on n'a pas rempli le portefeuille, on complète par les meilleurs restants (hors exclus)
    if len(selected_indices) < target_n:
        remaining_slots = target_n - len(selected_indices)
        remaining_pool = candidates[~candidates.index.isin(selected_indices)]
        extra_indices = remaining_pool.index[:remaining_slots].tolist()
        selected_indices.extend(extra_indices)

    top = df_sorted.loc[selected_indices]
    rest = df_sorted.drop(selected_indices)

    return top, rest


def run_walk_forward_1y_scenario_with_cluster_filter(
    df,
    X_num,
    train_start,
    test_start,
    test_end,
    scenario_name,
    cluster_policy,
    cluster_col="cluster_id",
):
    """
    Même walk-forward que run_walk_forward_1y_scenario,
    mais la sélection TOP K% est post-filtrée par cluster selon cluster_policy.
    """
    print("\n" + "#"*70)
    print(f"WALK-FORWARD 1 AN - SCÉNARIO (cluster-filter): {scenario_name}")
    print(f"Train_start={train_start}, Test={test_start}–{test_end}")
    print("#"*70)

    years = sorted(df["year"].unique())
    print("Années disponibles dans df :", years)

    results = []

    for test_year in years:
        if test_year < test_start or test_year > test_end:
            continue

        print("\n" + "="*70)
        print(f"FOLD test_year = {test_year}")
        print("="*70)

        train_mask = (df["year"] >= train_start) & (df["year"] < test_year)
        test_mask  = (df["year"] == test_year)

        train_df_full = df.loc[train_mask].copy()
        test_df_full  = df.loc[test_mask].copy()

        q_low_train  = train_df_full["excess_252_year_z"].quantile(EXTREME_FRAC)
        q_high_train = train_df_full["excess_252_year_z"].quantile(1 - EXTREME_FRAC)

        q_low_test   = test_df_full["excess_252_year_z"].quantile(EXTREME_FRAC)
        q_high_test  = test_df_full["excess_252_year_z"].quantile(1 - EXTREME_FRAC)

        mask_ext_train = (
            (train_df_full["excess_252_year_z"] <= q_low_train) |
            (train_df_full["excess_252_year_z"] >= q_high_train)
        ).to_numpy()

        mask_ext_test = (
            (test_df_full["excess_252_year_z"] <= q_low_test) |
            (test_df_full["excess_252_year_z"] >= q_high_test)
        ).to_numpy()

        train_df = train_df_full.loc[mask_ext_train].copy()
        test_df  = test_df_full.loc[mask_ext_test].copy()

        if len(train_df) < 100 or len(test_df) < 50:
            print(f"[SKIP] train_ext={len(train_df)}, test_ext={len(test_df)}")
            continue

        X_train = X_num.loc[train_df.index].values
        X_test  = X_num.loc[test_df.index].values

        train_df["y"] = (train_df["excess_252_year_z"] >= q_high_train).astype(int)
        test_df["y"]  = (test_df["excess_252_year_z"] >= q_high_test).astype(int)

        y_train = train_df["y"].values
        y_test  = test_df["y"].values

        print(f"Train extrêmes : {len(train_df)}, Test extrêmes : {len(test_df)}")
        print("Répartition des labels sur le TEST (extrêmes) :")
        print(test_df["y"].value_counts(normalize=True).rename("proportion"))

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled  = scaler.transform(X_test)

        lr = LogisticRegression(max_iter=1000, n_jobs=-1)
        lr.fit(X_train_scaled, y_train)
        y_proba_lr = lr.predict_proba(X_test_scaled)[:, 1]
        auc_lr = roc_auc_score(y_test, y_proba_lr)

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
        xgb.fit(X_train_scaled, y_train)
        y_proba_xgb = xgb.predict_proba(X_test_scaled)[:, 1]
        y_pred_xgb  = (y_proba_xgb > 0.5).astype(int)
        auc_xgb = roc_auc_score(y_test, y_proba_xgb)

        print(f"\nAUC LogReg (test {test_year}) : {auc_lr:.4f}")
        print(f"AUC XGBoost (test {test_year}) : {auc_xgb:.4f}")
        print(classification_report(y_test, y_pred_xgb, digits=3))

        # Portefeuille TOP K% global puis filtré par cluster
        test_eval = test_df.copy().reset_index(drop=True)
        test_eval["y_proba_xgb"] = y_proba_xgb

        excess_clip_col = "excess_252_clipped"

        top, rest = build_cluster_constrained_portfolio(
            test_eval,
            proba_col="y_proba_xgb",
            cluster_col=cluster_col,
            top_fraction=TOP_K_FRACTION,
            cluster_policy=cluster_policy,
        )

        mean_top  = top[excess_clip_col].mean()
        mean_rest = rest[excess_clip_col].mean()
        mean_all  = test_eval[excess_clip_col].mean()
        mean_diff = mean_top - mean_rest

        top_ret  = top[excess_clip_col].values
        rest_ret = rest[excess_clip_col].values
        std_diff = np.sqrt(
            top_ret.var(ddof=1) / len(top_ret) +
            rest_ret.var(ddof=1) / len(rest_ret)
        )
        t_stat = mean_diff / (std_diff + 1e-12)

        print("\n=== Portefeuille XGBoost (TOP vs reste, filtré par cluster, année", test_year, ") ===")
        print(f"Nb obs test extrêmes : {len(test_eval)}, TOP filtré : {len(top)}, RESTE : {len(rest)}")
        print("Répartition des clusters dans le TOP :")
        print(top[cluster_col].value_counts())
        print("Perf moyenne 1 an vs S&P (excess_252_clipped):")
        print(" - TOP  :", mean_top)
        print(" - RESTE:", mean_rest)
        print(" - TOUT :", mean_all)
        print("Diff TOP-RESTE :", mean_diff)
        print("t-stat approx  :", t_stat)

        results.append({
            "test_year": test_year,
            "n_train_ext": len(train_df),
            "n_test_ext": len(test_df),
            "auc_lr": auc_lr,
            "auc_xgb": auc_xgb,
            "mean_top": mean_top,
            "mean_rest": mean_rest,
            "mean_all": mean_all,
            "mean_diff": mean_diff,
            "t_stat": t_stat,
        })

    print("\n" + "#"*70)
    print(f"RÉSUMÉ GLOBAL WALK-FORWARD 1 AN (cluster-filter) - {scenario_name}")
    print("#"*70)

    if not results:
        print("Aucun fold valide pour ce scénario.")
        return None

    res_df = pd.DataFrame(results)
    print(res_df[[
        "test_year", "n_train_ext", "n_test_ext",
        "auc_lr", "auc_xgb", "mean_top", "mean_rest", "mean_diff", "t_stat"
    ]])

    print("\nMoyennes globales (cluster-filter) :")
    print("AUC LogReg moyen :", res_df["auc_lr"].mean())
    print("AUC XGBoost moyen :", res_df["auc_xgb"].mean())
    print("Diff TOP-RESTE   :", res_df["mean_diff"].mean())
    print("t-stat moyen     :", res_df["t_stat"].mean())

    return res_df


# -----------------------------------------------------
# 8bis. Utilitaire : construire des poids de portefeuille réels
# -----------------------------------------------------

def compute_portfolio_weights_from_top(
    top_df,
    cluster_capital_weights,
    max_weight_per_name=None,
    cluster_col="cluster_id",
    ticker_col="ticker",
):
    """
    Convertit un TOP (df avec au moins [ticker_col, cluster_col])
    en poids de portefeuille, en respectant une cible de poids par cluster
    et éventuellement un cap par titre.

    cluster_capital_weights : dict {cluster_id: poids_cible_global}
      ex: {3: 0.70, 2: 0.25, 0: 0.05, 1: 0.0}
    """
    # Nombre de titres par cluster dans le TOP
    counts = top_df[cluster_col].value_counts()

    # Clusters réellement présents et avec poids cible > 0
    active_clusters = [
        c for c in cluster_capital_weights
        if c in counts.index and counts[c] > 0 and cluster_capital_weights[c] > 0
    ]
    if not active_clusters:
        return {}

    # Renormalisation des poids de capital sur les clusters présents
    total_weight = sum(cluster_capital_weights[c] for c in active_clusters)
    adj_cluster_weights = {
        c: cluster_capital_weights[c] / total_weight for c in active_clusters
    }

    weights = {}
    # Distribution égal-weight (ou quasi) à l'intérieur de chaque cluster
    for c in active_clusters:
        n_c = counts[c]
        w_c_cluster = adj_cluster_weights[c]

        if n_c <= 0:
            continue

        w_per_name = w_c_cluster / n_c

        for idx, row in top_df[top_df[cluster_col] == c].iterrows():
            ticker = row[ticker_col]
            w = w_per_name
            if max_weight_per_name is not None:
                w = min(w, max_weight_per_name)
            weights[ticker] = weights.get(ticker, 0.0) + w

    # Renormalisation finale (au cas où on a clampé certains titres)
    total = sum(weights.values())
    if total <= 0:
        return {}
    weights = {k: v / total for k, v in weights.items()}
    return weights


# -----------------------------------------------------
# 9. ÉTAPE B (2) : Walk-forward PAR CLUSTER avec EXTREME_FRAC dynamique
# -----------------------------------------------------

def get_dynamic_extreme_frac_for_cluster(n_obs, base_frac=EXTREME_FRAC):
    """
    Heuristique simple pour augmenter la taille d'échantillon
    sur les clusters petits/moyens.
    """
    if n_obs < 600:
        return 0.4  # plus de "pseudo-extrêmes"
    elif n_obs < 1200:
        return 0.35
    else:
        return base_frac


def run_walk_forward_1y_scenario_for_cluster(
    df_full,
    X_num_full,
    cluster_id,
    train_start,
    test_start,
    test_end,
    scenario_name_base,
):
    """
    Walk-forward 1 an pour UN cluster spécifique.
    On clone la logique globale, mais:
      - on filtre df_full sur cluster_id
      - on utilise un EXTREME_FRAC dynamique pour ce cluster
    """
    df_local = df_full[df_full["cluster_id"] == cluster_id].copy()
    X_local  = X_num_full.loc[df_local.index]

    n_obs = len(df_local)
    extreme_frac = get_dynamic_extreme_frac_for_cluster(n_obs, base_frac=EXTREME_FRAC)

    scenario_name = f"{scenario_name_base}_cluster_{cluster_id}"
    print("\n" + "#"*70)
    print(f"CLUSTER {cluster_id} - SCÉNARIO {scenario_name_base}")
    print("#"*70)
    print(f"Taille du cluster {cluster_id} : {n_obs} observations")
    print(f"EXTREME_FRAC utilisé pour ce cluster : {extreme_frac}")

    print("\n" + "#"*70)
    print(f"WALK-FORWARD 1 AN - SCÉNARIO: {scenario_name}")
    print(f"Train_start={train_start}, Test={test_start}–{test_end}")
    print("#"*70)

    years = sorted(df_local["year"].unique())
    print("Années disponibles dans df_local :", years)

    results = []

    for test_year in years:
        if test_year < test_start or test_year > test_end:
            continue

        print("\n" + "="*70)
        print(f"FOLD test_year = {test_year}")
        print("="*70)

        train_mask = (df_local["year"] >= train_start) & (df_local["year"] < test_year)
        test_mask  = (df_local["year"] == test_year)

        train_df_full = df_local.loc[train_mask].copy()
        test_df_full  = df_local.loc[test_mask].copy()

        if train_df_full.empty or test_df_full.empty:
            print(f"[SKIP] Pas de données pour test_year={test_year}")
            continue

        q_low_train  = train_df_full["excess_252_year_z"].quantile(extreme_frac)
        q_high_train = train_df_full["excess_252_year_z"].quantile(1 - extreme_frac)

        q_low_test   = test_df_full["excess_252_year_z"].quantile(extreme_frac)
        q_high_test  = test_df_full["excess_252_year_z"].quantile(1 - extreme_frac)

        mask_ext_train = (
            (train_df_full["excess_252_year_z"] <= q_low_train) |
            (train_df_full["excess_252_year_z"] >= q_high_train)
        ).to_numpy()

        mask_ext_test = (
            (test_df_full["excess_252_year_z"] <= q_low_test) |
            (test_df_full["excess_252_year_z"] >= q_high_test)
        ).to_numpy()

        train_df = train_df_full.loc[mask_ext_train].copy()
        test_df  = test_df_full.loc[mask_ext_test].copy()

        # Seuils un peu plus bas pour ne pas tout skipper sur les petits clusters
        if len(train_df) < 60 or len(test_df) < 30:
            print(f"[SKIP] train_ext={len(train_df)}, test_ext={len(test_df)}")
            continue

        X_train = X_local.loc[train_df.index].values
        X_test  = X_local.loc[test_df.index].values

        train_df["y"] = (train_df["excess_252_year_z"] >= q_high_train).astype(int)
        test_df["y"]  = (test_df["excess_252_year_z"] >= q_high_test).astype(int)

        y_train = train_df["y"].values
        y_test  = test_df["y"].values

        print(f"Train extrêmes : {len(train_df)}, Test extrêmes : {len(test_df)}")
        print("Répartition des labels sur le TEST (extrêmes) :")
        print(test_df["y"].value_counts(normalize=True).rename("proportion"))

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled  = scaler.transform(X_test)

        lr = LogisticRegression(max_iter=1000, n_jobs=-1)
        lr.fit(X_train_scaled, y_train)
        y_proba_lr = lr.predict_proba(X_test_scaled)[:, 1]
        auc_lr = roc_auc_score(y_test, y_proba_lr)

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
        xgb.fit(X_train_scaled, y_train)
        y_proba_xgb = xgb.predict_proba(X_test_scaled)[:, 1]
        y_pred_xgb  = (y_proba_xgb > 0.5).astype(int)
        auc_xgb = roc_auc_score(y_test, y_proba_xgb)

        print(f"\nAUC LogReg (test {test_year}) : {auc_lr:.4f}")
        print(f"AUC XGBoost (test {test_year}) : {auc_xgb:.4f}")
        print(classification_report(y_test, y_pred_xgb, digits=3))

        test_eval = test_df.copy().reset_index(drop=True)
        test_eval["y_proba_xgb"] = y_proba_xgb

        excess_clip_col = "excess_252_clipped"

        q_top = test_eval["y_proba_xgb"].quantile(1 - TOP_K_FRACTION)
        top = test_eval[test_eval["y_proba_xgb"] >= q_top]
        rest = test_eval[test_eval["y_proba_xgb"] < q_top]

        mean_top  = top[excess_clip_col].mean()
        mean_rest = rest[excess_clip_col].mean()
        mean_all  = test_eval[excess_clip_col].mean()
        mean_diff = mean_top - mean_rest

        top_ret  = top[excess_clip_col].values
        rest_ret = rest[excess_clip_col].values
        std_diff = np.sqrt(
            top_ret.var(ddof=1) / len(top_ret) +
            rest_ret.var(ddof=1) / len(rest_ret)
        )
        t_stat = mean_diff / (std_diff + 1e-12)

        print("\n=== Portefeuille XGBoost (TOP vs reste, extrêmes, cluster", cluster_id, ", année", test_year, ") ===")
        print(f"Nb obs test extrêmes : {len(test_eval)}, TOP : {len(top)}, RESTE : {len(rest)}")
        print("Perf moyenne 1 an vs S&P (excess_252_clipped):")
        print(" - TOP  :", mean_top)
        print(" - RESTE:", mean_rest)
        print(" - TOUT :", mean_all)
        print("Diff TOP-RESTE :", mean_diff)
        print("t-stat approx  :", t_stat)

        results.append({
            "test_year": test_year,
            "n_train_ext": len(train_df),
            "n_test_ext": len(test_df),
            "auc_lr": auc_lr,
            "auc_xgb": auc_xgb,
            "mean_top": mean_top,
            "mean_rest": mean_rest,
            "mean_all": mean_all,
            "mean_diff": mean_diff,
            "t_stat": t_stat,
        })

    print("\n" + "#"*70)
    print(f"RÉSUMÉ GLOBAL WALK-FORWARD 1 AN - {scenario_name}")
    print("#"*70)

    if not results:
        print("Aucun fold valide pour ce cluster/scénario.")
        return None

    res_df = pd.DataFrame(results)
    print(res_df[[
        "test_year", "n_train_ext", "n_test_ext",
        "auc_lr", "auc_xgb", "mean_top", "mean_rest", "mean_diff", "t_stat"
    ]])

    print("\nMoyennes globales (cluster", cluster_id, ") :")
    print("AUC LogReg moyen :", res_df["auc_lr"].mean())
    print("AUC XGBoost moyen :", res_df["auc_xgb"].mean())
    print("Diff TOP-RESTE   :", res_df["mean_diff"].mean())
    print("t-stat moyen     :", res_df["t_stat"].mean())

    return res_df


# -----------------------------------------------------
# 10. Lancer les scénarios (Train>=2010, cluster-filter + comparaison)
# -----------------------------------------------------

all_results = {}

# Scénario GLOBAL (naïf) : Train >= 2010, Test 2014–2022
all_results["Train>=2010_Test_2014_2022"] = run_walk_forward_1y_scenario(
    df,
    X_num_all,
    train_start=2010,
    test_start=2014,
    test_end=2022,
    scenario_name="Train>=2010_Test_2014_2022",
)

# =======================
# SCÉNARIOS CLUSTER-FILTER - Train>=2010_Test_2014_2022
# =======================

# Scénario 1 : TOP autorisé uniquement sur clusters {2, 3}
cluster_policy_s1_2010 = {
    "exclude": [0, 1],       # on exclut les clusters 0 et 1
    "max_fraction": {
        3: 1.0,              # pas de plafond pour 3
        2: 1.0,              # pas de plafond pour 2
    },
    "fill_priority": [3, 2],  # on privilégie 3, puis 2
}

all_results["Train>=2010_Test_2014_2022_TOP_23"] = run_walk_forward_1y_scenario_with_cluster_filter(
    df,
    X_num_all,
    train_start=2010,
    test_start=2014,
    test_end=2022,
    scenario_name="Train>=2010_Test_2014_2022_TOP_23",
    cluster_policy=cluster_policy_s1_2010,
)

# Scénario 2 : TOP seulement cluster 3
cluster_policy_s2_2010 = {
    "exclude": [0, 1, 2],    # on garde uniquement le cluster 3
    "max_fraction": {
        3: 1.0,
    },
    "fill_priority": [3],
}

all_results["Train>=2010_Test_2014_2022_TOP_3_only"] = run_walk_forward_1y_scenario_with_cluster_filter(
    df,
    X_num_all,
    train_start=2010,
    test_start=2014,
    test_end=2022,
    scenario_name="Train>=2010_Test_2014_2022_TOP_3_only",
    cluster_policy=cluster_policy_s2_2010,
)

# Scénario 3 : TOP tous clusters mais policy "soft"
#  - exclude [1] (cluster le plus faible)
#  - plafonds sur 0 et 2, priorité 3
cluster_policy_s3_2010 = {
    "exclude": [1],
    "max_fraction": {
        3: 0.8,   # cluster alpha
        2: 0.4,   # cluster correct mais on limite son poids
        0: 0.2,   # cluster neutre, toléré à la marge
    },
    "fill_priority": [3, 2, 0],
}

all_results["Train>=2010_Test_2014_2022_TOP_soft"] = run_walk_forward_1y_scenario_with_cluster_filter(
    df,
    X_num_all,
    train_start=2010,
    test_start=2014,
    test_end=2022,
    scenario_name="Train>=2010_Test_2014_2022_TOP_soft",
    cluster_policy=cluster_policy_s3_2010,
)

# =======================
# Walk-forward PAR CLUSTER pour le scénario principal Train>=2010_Test_2014_2022
# (inchangé, utile pour les stats par cluster)
# =======================

cluster_results = {}
scenario_base_cluster = "Train>=2010_Test_2014_2022"
for cid in sorted(df["cluster_id"].unique()):
    res_c = run_walk_forward_1y_scenario_for_cluster(
        df_full=df,
        X_num_full=X_num_all,
        cluster_id=cid,
        train_start=2010,
        test_start=2014,
        test_end=2022,
        scenario_name_base=scenario_base_cluster,
    )
    cluster_results[cid] = res_c

# Résumé par cluster (moyennes)
print("\n" + "#"*70)
print("RÉSUMÉ PAR CLUSTER -", scenario_base_cluster)
print("#"*70)

rows = []
for cid, res in cluster_results.items():
    if res is None:
        continue
    rows.append({
        "cluster_id": cid,
        "n_obs": (df["cluster_id"] == cid).sum(),
        "auc_lr_mean": res["auc_lr"].mean(),
        "auc_xgb_mean": res["auc_xgb"].mean(),
        "mean_diff_mean": res["mean_diff"].mean(),
        "t_stat_mean": res["t_stat"].mean(),
    })

if rows:
    summary_clusters_df = pd.DataFrame(rows).sort_values("t_stat_mean", ascending=False)
    print(summary_clusters_df)
else:
    print("Pas de résultats par cluster.")

# =======================
# COMPARAISON DES SCÉNARIOS GLOBAL NAÏF VS CLUSTER-FILTER (Train>=2010)
# =======================

print("\n" + "#"*70)
print("COMPARAISON SCÉNARIOS GLOBALS (Train>=2010_Test_2014_2022)")
print("#"*70)

comparison_rows = []

# Scénario global naïf
base_key = "Train>=2010_Test_2014_2022"
base_df = all_results[base_key]
comparison_rows.append({
    "scenario": "Global naïf",
    "key": base_key,
    "auc_xgb_mean": base_df["auc_xgb"].mean(),
    "mean_diff_mean": base_df["mean_diff"].mean(),
    "t_stat_mean": base_df["t_stat"].mean(),
})

# Scénarios cluster-filter
for key, label in [
    ("Train>=2010_Test_2014_2022_TOP_23", "TOP clusters {2,3}"),
    ("Train>=2010_Test_2014_2022_TOP_3_only", "TOP cluster 3 only"),
    ("Train>=2010_Test_2014_2022_TOP_soft", "TOP soft policy"),
]:
    df_res = all_results[key]
    comparison_rows.append({
        "scenario": label,
        "key": key,
        "auc_xgb_mean": df_res["auc_xgb"].mean(),
        "mean_diff_mean": df_res["mean_diff"].mean(),
        "t_stat_mean": df_res["t_stat"].mean(),
    })

comparison_df = pd.DataFrame(comparison_rows)
print(comparison_df[["scenario", "auc_xgb_mean", "mean_diff_mean", "t_stat_mean"]])

print("\n" + "#"*70)
print("FIN DU SCRIPT - TOUS SCÉNARIOS (GLOBAUX + CLUSTERS) TERMINÉS")
print("#"*70)
