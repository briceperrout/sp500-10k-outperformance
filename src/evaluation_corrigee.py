"""Réévaluation du modèle final (model_final.py) sans fuite d'information.

Mêmes données, mêmes variables, mêmes modèles (LogReg + XGBoost, mêmes hyperparamètres)
que model_final.py. Seule l'évaluation change, sur trois points :

1. Test sur TOUTE l'année. model_final.py ne gardait en test que les 30 % meilleurs et
   30 % pires rendements de l'année testée : une sélection faite avec le résultat qu'on
   cherche à prédire. Ici, toutes les sociétés de l'année de test sont scorées, comme
   elles le seraient en conditions réelles. (L'entraînement sur les extrêmes, lui, est
   légitime : les rendements d'entraînement sont connus.)
2. Embargo d'un an. Un 10-K publié en année Y-1 a une cible mesurée jusqu'en Y : pour
   tester l'année Y, on entraîne sur les années <= Y-2.
3. Clusters appris sur l'entraînement seul. Le KMeans est réentraîné à chaque année de
   test sur les années d'entraînement, et aucun cluster n'est choisi d'après ses
   résultats de test.

Usage : python -m src.evaluation_corrigee   (écrit results/evaluation_corrigee.json)
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from datasets import load_dataset
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CACHE = DATA / "cache"
RESULTS = ROOT / "results"

PRICE_START = "2010-01-01"
EXTREME_FRAC = 0.3     # entraînement sur les 30 % extrêmes, comme model_final.py
TOP_K_FRACTION = 0.2   # portefeuille : 20 % des meilleurs scores
N_CLUSTERS = 4
NUM_COLS = ["log_mkt_cap", "sic_num", "covid_flag", "mom_63", "mom_126", "mom_252", "vol_63", "dd_252"]
STYLE_FEATURES = ["log_mkt_cap", "sic_num", "mom_252", "vol_63", "dd_252"]
SEED = 0


# ---------------------------------------------------------------------------
# Données : mêmes étapes 1 à 5 que model_final.py (prix mis en cache)
# ---------------------------------------------------------------------------
def _close(px: pd.DataFrame, ticker: str) -> pd.Series:
    col = "Adj Close" if "Adj Close" in px.columns.get_level_values(0) else "Close"
    close = px[col]
    if isinstance(close, pd.DataFrame):
        close = close[ticker] if ticker in close.columns else close.iloc[:, 0]
    return close.dropna()


def price_features(ticker: str, dates: pd.Series) -> pd.DataFrame:
    """Momentum 3/6/12 mois, volatilité 3 mois, drawdown 12 mois, calculés AVANT chaque date."""
    cache = CACHE / f"px_{ticker}.parquet"
    if cache.exists():
        close = pd.read_parquet(cache)["close"]
    else:
        start = (dates.min() - pd.Timedelta(days=400)).strftime("%Y-%m-%d")
        end = (dates.max() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        try:
            px = yf.download(ticker, start=start, end=end, auto_adjust=False, progress=False)
        except Exception:
            px = pd.DataFrame()
        close = _close(px, ticker) if not px.empty else pd.Series(dtype=float)
        CACHE.mkdir(parents=True, exist_ok=True)
        close.to_frame("close").to_parquet(cache)
    names = ["mom_63", "mom_126", "mom_252", "vol_63", "dd_252"]
    if close.empty:  # ticker sans historique (radié, renommé) : variables manquantes
        return pd.DataFrame(np.nan, index=dates.index, columns=names)
    close.index = pd.to_datetime(close.index).astype("datetime64[ns]")
    ret = close.pct_change()
    rows = []
    for d in dates:
        hist, r = close[close.index < d], ret[ret.index < d]
        if len(hist) < 260:
            rows.append({c: np.nan for c in ["mom_63", "mom_126", "mom_252", "vol_63", "dd_252"]})
            continue
        h252 = hist.iloc[-252:]
        rows.append({
            "mom_63": hist.iloc[-1] / hist.iloc[-63], "mom_126": hist.iloc[-1] / hist.iloc[-126],
            "mom_252": hist.iloc[-1] / hist.iloc[-252], "vol_63": r.iloc[-63:].std(),
            "dd_252": (h252 / h252.cummax() - 1).min(),
        })
    return pd.DataFrame(rows, index=dates.index)


def build_dataset() -> pd.DataFrame:
    cols = ["cik", "company", "date", "sic", "mkt_cap", "252_day_return", "item_1", "item_1A", "item_7"]
    df = load_dataset("jlohding/sp500-edgar-10k", split="train").select_columns(cols).to_pandas()
    # Même filtre que model_final.py : sa clé "item_1a" n'existe pas (la colonne est "item_1A"),
    # donc seuls Item 1 et Item 7 comptent. Le texte ne sert qu'à ce filtre, pas au modèle.
    text_len = sum(df[c].fillna("").str.len() for c in ["item_1", "item_7"])
    df = df[text_len > 200].drop(columns=["item_1", "item_1A", "item_7"])
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    df["year"] = df["date"].dt.year
    df = df.dropna(subset=["252_day_return"])

    mapping = pd.read_csv(DATA / "cik_ticker.csv").rename(columns=str.lower).rename(columns={"symbol": "ticker"})
    df["cik"] = df["cik"].astype(int)
    df = df.merge(mapping[["cik", "ticker"]].astype({"cik": int}), on="cik", how="inner")

    spx = yf.download("^GSPC", start=PRICE_START, auto_adjust=False, progress=False)
    spx = _close(spx, "^GSPC").to_frame("spx_close")
    spx["spx_fwd_252"] = spx["spx_close"].shift(-252) / spx["spx_close"]
    spx = spx.dropna().reset_index()
    spx.columns = ["date", "spx_close", "spx_fwd_252"]
    spx["date"] = spx["date"].astype("datetime64[ns]")
    df = pd.merge_asof(df.sort_values("date"), spx[["date", "spx_fwd_252"]], on="date", direction="backward")

    feats = pd.concat([price_features(t, sub["date"]) for t, sub in df.groupby("ticker")])
    df = pd.concat([df, feats.sort_index()], axis=1).dropna(subset=["mom_63", "mom_126", "mom_252", "vol_63", "dd_252"])

    df["excess_252"] = df["252_day_return"] / df["spx_fwd_252"]
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["excess_252"])
    df["excess_252_log"] = np.log(df["excess_252"].clip(1e-3, 10))
    df["excess_252_year_z"] = df.groupby("year")["excess_252_log"].transform(lambda x: (x - x.mean()) / (x.std() + 1e-8))
    df["excess_252_clipped"] = df["excess_252"].clip(0.2, 5.0)
    df["log_mkt_cap"] = np.log(df["mkt_cap"].where(df["mkt_cap"] > 0))
    df["sic_num"] = pd.to_numeric(df["sic"], errors="coerce")
    df["covid_flag"] = (df["year"] >= 2020).astype(int)
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Évaluation
# ---------------------------------------------------------------------------
def models():
    lr = LogisticRegression(max_iter=1000)
    xgb = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.6,
                        reg_lambda=1.0, reg_alpha=0.1, objective="binary:logistic", eval_metric="auc",
                        n_jobs=-1, random_state=SEED)
    return {"logreg": lr, "xgboost": xgb}


def style_clusters(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """KMeans de styles appris sur l'entraînement seul, appliqué au test."""
    def norm(d):
        return d.groupby("year")[STYLE_FEATURES].transform(lambda x: (x - x.mean()) / (x.std() + 1e-8)).fillna(0.0)
    scaler = StandardScaler().fit(norm(train))
    km = KMeans(n_clusters=N_CLUSTERS, random_state=SEED, n_init=20).fit(scaler.transform(norm(train)))
    return km.predict(scaler.transform(norm(test)))


def evaluate(df: pd.DataFrame, train_start: int = 2010, test_years=range(2014, 2023)) -> dict:
    X = df[NUM_COLS].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    folds, pooled = [], []
    for year in test_years:
        train_all = df[(df["year"] >= train_start) & (df["year"] <= year - 2)]   # embargo d'un an
        test = df[df["year"] == year]
        lo, hi = train_all["excess_252_year_z"].quantile([EXTREME_FRAC, 1 - EXTREME_FRAC])
        train = train_all[(train_all["excess_252_year_z"] <= lo) | (train_all["excess_252_year_z"] >= hi)]
        if len(train) < 100 or len(test) < 50:
            continue
        y_train = (train["excess_252_year_z"] >= hi).astype(int).to_numpy()
        # Cible de test sur TOUTE l'année : battre la médiane de l'année (z > 0)
        y_test = (test["excess_252_year_z"] > 0).astype(int).to_numpy()
        # Pour comparaison : la mesure de model_final.py (extrêmes de l'année de test)
        tlo, thi = test["excess_252_year_z"].quantile([EXTREME_FRAC, 1 - EXTREME_FRAC])
        ext = ((test["excess_252_year_z"] <= tlo) | (test["excess_252_year_z"] >= thi)).to_numpy()
        y_ext = (test["excess_252_year_z"] >= thi).astype(int).to_numpy()[ext]

        scaler = StandardScaler().fit(X.loc[train.index])
        row = {"test_year": year, "n_train": len(train), "n_test": len(test)}
        for name, model in models().items():
            model.fit(scaler.transform(X.loc[train.index]), y_train)
            p = model.predict_proba(scaler.transform(X.loc[test.index]))[:, 1]
            row[f"auc_{name}_annee_complete"] = roc_auc_score(y_test, p)
            row[f"auc_{name}_extremes_test"] = roc_auc_score(y_ext, p[ext])
            if name == "xgboost":
                top = p >= np.quantile(p, 1 - TOP_K_FRACTION)
                row["top20_excess_clipped"] = float(test["excess_252_clipped"].to_numpy()[top].mean())
                row["reste_excess_clipped"] = float(test["excess_252_clipped"].to_numpy()[~top].mean())
                row["top20_log_excess"] = float(test["excess_252_log"].to_numpy()[top].mean())
                row["reste_log_excess"] = float(test["excess_252_log"].to_numpy()[~top].mean())
                clusters = style_clusters(train_all, test)
                row["auc_xgboost_par_cluster"] = {
                    int(c): float(roc_auc_score(y_test[clusters == c], p[clusters == c]))
                    for c in range(N_CLUSTERS) if len(np.unique(y_test[clusters == c])) == 2 and (clusters == c).sum() >= 30
                }
                pooled.append(pd.DataFrame({"year": year, "p": p, "y": y_test, "log_excess": test["excess_252_log"].to_numpy(),
                                            "top": top}))
        folds.append(row)
        print(f"{year} : AUC XGBoost année complète {row['auc_xgboost_annee_complete']:.3f} "
              f"| sur extrêmes du test {row['auc_xgboost_extremes_test']:.3f} | n_test {len(test)}")

    allp = pd.concat(pooled)
    rng = np.random.default_rng(SEED)
    diffs = []
    years = allp["year"].unique()
    for _ in range(2000):  # bootstrap par blocs d'années : les sociétés d'une même année ne sont pas indépendantes
        sample = pd.concat([allp[allp["year"] == y] for y in rng.choice(years, len(years))])
        diffs.append(sample.loc[sample["top"], "log_excess"].mean() - sample.loc[~sample["top"], "log_excess"].mean())
    res = pd.DataFrame(folds)
    summary = {
        "auc_xgboost_annee_complete_moyenne": float(res["auc_xgboost_annee_complete"].mean()),
        "auc_logreg_annee_complete_moyenne": float(res["auc_logreg_annee_complete"].mean()),
        "auc_xgboost_extremes_test_moyenne": float(res["auc_xgboost_extremes_test"].mean()),
        "auc_logreg_extremes_test_moyenne": float(res["auc_logreg_extremes_test"].mean()),
        "ecart_top20_reste_log_excess": float(allp.loc[allp["top"], "log_excess"].mean() - allp.loc[~allp["top"], "log_excess"].mean()),
        "ecart_top20_reste_ic95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
    }
    return {"resume": summary, "par_annee": folds}


def main() -> None:
    df = build_dataset()
    print(f"{len(df)} rapports avec variables de prix, {df['ticker'].nunique()} sociétés")
    out = evaluate(df)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "evaluation_corrigee.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    for k, v in out["resume"].items():
        print(f"  {k} : {v}")


if __name__ == "__main__":
    main()
