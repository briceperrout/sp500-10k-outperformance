import numpy as np
import pandas as pd
import yfinance as yf
import warnings

from datasets import load_dataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

# -----------------------------------------------------
# 0. Configs générales
# -----------------------------------------------------

PRICE_START = "2010-01-01"
EXTREME_FRAC = 0.3        # top / bottom 30% des perfs vs S&P
TOP_K_FRACTION = 0.2      # top 20% pour l'analyse portefeuille
FIRST_TEST_YEAR = 2013
LAST_TEST_YEAR = 2020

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
    for key in ["item_1", "item_1A", "item_7"]:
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

df["date"] = pd.to_datetime(df["date"])
df = df.dropna(subset=["252_day_return"])

print(f"Filings après filtrage texte + 252_day_return : {len(df)}")

print("Chargement du mapping CIK -> ticker...")
map_df = pd.read_csv("cik_ticker.csv")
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
# 2. S&P 500 : fwd returns multi-horizons (60j, 252j)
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
# Horizons : 60j et 252j
spx["spx_fwd_60"] = spx["spx_close"].shift(-60) / spx["spx_close"]
spx["spx_fwd_252"] = spx["spx_close"].shift(-252) / spx["spx_close"]

spx = spx.dropna(subset=["spx_fwd_60", "spx_fwd_252"]).reset_index().rename(columns={"Date": "date"})
spx["date"] = pd.to_datetime(spx["date"])

df = df.sort_values("date")
spx = spx.sort_values("date")

print("Merge filings avec S&P 500 (fwd horizons multiples)...")
df = pd.merge_asof(
    df,
    spx[["date", "spx_fwd_60", "spx_fwd_252"]],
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
    On renvoie un DF indexé comme sub_df avec des colonnes 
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
# 4. Features numériques combinant 10-K simple + prix
# -----------------------------------------------------

print("Création des autres features numériques...")

df["log_mkt_cap"] = np.log(df["mkt_cap"].where(df["mkt_cap"] > 0))
df["covid_flag"] = (df["year"] >= 2020).astype(int)

num_cols = [
    "log_mkt_cap",
    "sic",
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
# 5. Fonction générique : expérience walk-forward sur un horizon
# -----------------------------------------------------

def run_walk_forward_horizon(
    df,
    X_num,
    horizon_label,
    ret_col,
    spx_col,
    start_year=2010,
    first_test_year=FIRST_TEST_YEAR,
    last_test_year=LAST_TEST_YEAR,
    extreme_frac=EXTREME_FRAC,
    top_k_fraction=TOP_K_FRACTION,
):
    """
    df      : DataFrame complet (avec colonnes 'year', ret_col, spx_col)
    X_num   : DataFrame des features numériques (index aligné avec df)
    horizon_label : "H60" ou "H252" (pour les noms de colonnes)
    ret_col : ex: "60_day_return", "252_day_return"
    spx_col : ex: "spx_fwd_60", "spx_fwd_252"
    """

    print("\n" + "#"*70)
    print(f"EXPÉRIENCE HORIZON {horizon_label} (≈ {ret_col.split('_')[0]} jours)")
    print("#"*70)

    # 1) Sélection des lignes valides pour cet horizon
    mask_valid = df[ret_col].notna() & df[spx_col].notna() & (df["year"] >= start_year)
    df_h = df.loc[mask_valid].copy()
    X_num_h = X_num.loc[df_h.index]

    excess_col = f"excess_{horizon_label}"
    excess_clip_col = f"{excess_col}_clipped"

    df_h[excess_col] = df_h[ret_col] / df_h[spx_col]
    df_h = df_h.replace([np.inf, -np.inf], np.nan).dropna(subset=[excess_col])
    df_h[excess_clip_col] = df_h[excess_col].clip(0.2, 5.0)

    X_num_h = X_num_h.loc[df_h.index]

    print(f"Nb de filings avec {ret_col} et {spx_col} valides : {len(df_h)}")
    print("Années valides :", sorted(df_h["year"].unique()))

    results = []

    # 2) Boucle sur les années de test
    for test_year in range(first_test_year, last_test_year + 1):
        print("\n" + "="*70)
        print(f"Horizon {horizon_label} - FOLD test_year = {test_year}")
        print("="*70)

        train_mask = (df_h["year"] >= start_year) & (df_h["year"] < test_year)
        test_mask  = (df_h["year"] == test_year)

        train_df_full = df_h.loc[train_mask].copy()
        test_df_full  = df_h.loc[test_mask].copy()

        if len(train_df_full) < 200 or len(test_df_full) < 50:
            print(f"[SKIP] train={len(train_df_full)}, test={len(test_df_full)} → pas assez de données.")
            continue

        X_train_full = X_num_h.loc[train_df_full.index].values
        X_test_full  = X_num_h.loc[test_df_full.index].values

        # 3) Filtrage extrêmes (sur cet horizon)
        q_low_train  = train_df_full[excess_col].quantile(extreme_frac)
        q_high_train = train_df_full[excess_col].quantile(1 - extreme_frac)

        q_low_test  = test_df_full[excess_col].quantile(extreme_frac)
        q_high_test = test_df_full[excess_col].quantile(1 - extreme_frac)

        mask_ext_train = (
            (train_df_full[excess_col] <= q_low_train) |
            (train_df_full[excess_col] >= q_high_train)
        ).to_numpy()

        mask_ext_test = (
            (test_df_full[excess_col] <= q_low_test) |
            (test_df_full[excess_col] >= q_high_test)
        ).to_numpy()

        train_df = train_df_full.loc[mask_ext_train].copy()
        test_df  = test_df_full.loc[mask_ext_test].copy()

        if len(train_df) < 100 or len(test_df) < 50:
            print(f"[SKIP EXTREMES] train_ext={len(train_df)}, test_ext={len(test_df)}")
            continue

        X_train = X_train_full[mask_ext_train]
        X_test  = X_test_full[mask_ext_test]

        # Labels : 1 = top extrêmes, 0 = bottom extrêmes
        train_df["y"] = (train_df[excess_col] >= q_high_train).astype(int)
        test_df["y"]  = (test_df[excess_col] >= q_high_test).astype(int)

        y_train = train_df["y"].values
        y_test  = test_df["y"].values

        print(f"Train extrêmes : {len(train_df)}, Test extrêmes : {len(test_df)}")
        print("Répartition des labels sur le TEST (extrêmes) :")
        print(test_df["y"].value_counts(normalize=True).rename("proportion"))

        # 4) Standardisation
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled  = scaler.transform(X_test)

        # 5) LogReg
        lr = LogisticRegression(max_iter=1000, n_jobs=-1)
        lr.fit(X_train_scaled, y_train)
        y_proba_lr = lr.predict_proba(X_test_scaled)[:, 1]
        auc_lr = roc_auc_score(y_test, y_proba_lr)

        # 6) XGBoost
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

        # 7) Portefeuille TOP K% sur les extrêmes de l'année de test
        test_eval = test_df.copy().reset_index(drop=True)
        test_eval["y_proba_xgb"] = y_proba_xgb

        q_top = test_eval["y_proba_xgb"].quantile(1 - top_k_fraction)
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
        print("Perf moyenne vs S&P :")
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

    # Résumé
    print("\n" + "#"*70)
    print(f"RÉSUMÉ HORIZON {horizon_label}")
    print("#"*70)

    if not results:
        print("Aucun fold valide.")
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
# 6. Lancer les expériences sur H60 et H252 avec splits 2013–2020
# -----------------------------------------------------

res_h60 = run_walk_forward_horizon(
    df,
    X_num_all,
    horizon_label="H60",
    ret_col="60_day_return",
    spx_col="spx_fwd_60",
)

res_h252 = run_walk_forward_horizon(
    df,
    X_num_all,
    horizon_label="H252",
    ret_col="252_day_return",
    spx_col="spx_fwd_252",
)

print("\n" + "#"*70)
print("FIN DU SCRIPT - RÉCAP GLOBAL")
print("#"*70)
