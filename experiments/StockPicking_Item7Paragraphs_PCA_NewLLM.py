import numpy as np
import pandas as pd
import yfinance as yf
import warnings

from datasets import load_dataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack, csr_matrix

# -----------------------------------------------------
# 0. Configs générales
# -----------------------------------------------------

PRICE_START = "2010-01-01"

EXTREME_FRAC = 0.3      # top / bottom 30% des perfs vs S&P (40% au centre jeté)
TOP_K_FRACTION = 0.2    # top 20% pour l'analyse portefeuille

warnings.filterwarnings("ignore", category=FutureWarning, module="yfinance")


# -----------------------------------------------------
# 1. Charger le dataset HF + mapping CIK -> Ticker
# -----------------------------------------------------

print("Chargement du dataset SP500-EDGAR-10K...")
ds = load_dataset("jlohding/sp500-edgar-10k", split="train")

def add_texts_and_year(row):
    """
    Concatène Item 1 + 1A + 7 en full_text et ajoute l'année.
    (full_text n'est pas forcément utilisé ici mais peut servir plus tard)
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

# garder un minimum de texte & 252_day_return non nul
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
# 2. S&P 500 pour label (excess return vs index)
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
spx["date"] = pd.to_datetime(spx["date"])

df = df.sort_values("date")
spx = spx.sort_values("date")

print("Merge filings avec S&P 500 (fwd 252j)...")
df = pd.merge_asof(df, spx[["date", "spx_fwd_252"]], on="date", direction="backward")
df = df.dropna(subset=["spx_fwd_252"])

df["excess_252"] = df["252_day_return"] / df["spx_fwd_252"]
df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["excess_252"])

print("Nb de filings après calcul d'excess_252 (toutes années) :", len(df))


# -----------------------------------------------------
# 3. Features de prix AVANT le filing (momentum, vol, drawdown)
# -----------------------------------------------------

def compute_price_features_for_ticker(ticker, sub_df):
    """
    sub_df : sous-dataframe pour un ticker (colonnes 'date', etc.)
    On renvoie un DF indexé comme sub_df avec des colonnes :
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
# 4. Features numériques 10-K + prix (sans retour futur !)
# -----------------------------------------------------

print("Création des features numériques 10-K + prix...")

df["log_mkt_cap"] = np.log(df["mkt_cap"].where(df["mkt_cap"] > 0))
df["covid_flag"] = (df["year"] >= 2020).astype(int)

# ATTENTION : on enlève TOUTES les colonnes de retours futurs (ret, 1d, 3d, ..., 150d)
num_cols = [
    "log_mkt_cap",
    "sic",
    "covid_flag",
    # uniquement des infos disponibles au moment du filing :
    "mom_63",
    "mom_126",
    "mom_252",
    "vol_63",
    "dd_252",
]

X_num_df = df[num_cols].apply(pd.to_numeric, errors="coerce")
X_num_df = X_num_df.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)

print("Colonnes numériques utilisées :")
for col in num_cols:
    print(" -", col)
print("Nombre total de filings après toutes features :", len(df))

df["excess_252_clipped"] = df["excess_252"].clip(0.2, 5.0)


# -----------------------------------------------------
# Helper : TF-IDF sur Item 7 pour un split train/test
# -----------------------------------------------------

def build_text_features(train_df, test_df, text_col="item_7", max_features=8000):
    """
    Construit TF-IDF sur le texte du TRAIN uniquement, puis transforme le TEST.
    """
    vect = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        min_df=5
    )
    X_text_train = vect.fit_transform(train_df[text_col].fillna(""))
    X_text_test  = vect.transform(test_df[text_col].fillna(""))
    return X_text_train, X_text_test, vect


# -----------------------------------------------------
# 5. Split pré-Covid / Covid
# -----------------------------------------------------

df_pre   = df[df["year"] < 2020].copy()
df_covid = df[df["year"] >= 2020].copy()

print("Pré-Covid (year < 2020) :", len(df_pre))
print("Covid    (year >= 2020) :", len(df_covid))


# -----------------------------------------------------
# 6. SPLIT FIXE PRE-COVID (train <= 2017, test >= 2018 & < 2020)
# -----------------------------------------------------

print("\n" + "#"*70)
print("SPLIT FIXE PRE-COVID (train <= 2017, test >= 2018 & < 2020)")
print("#"*70)

train_df_full = df_pre[df_pre["year"] <= 2017].copy()
test_df_full  = df_pre[df_pre["year"] >= 2018].copy()

# seuils extrêmes séparés sur le TRAIN et le TEST
q_low_train  = train_df_full["excess_252"].quantile(EXTREME_FRAC)
q_high_train = train_df_full["excess_252"].quantile(1 - EXTREME_FRAC)

q_low_test  = test_df_full["excess_252"].quantile(EXTREME_FRAC)
q_high_test = test_df_full["excess_252"].quantile(1 - EXTREME_FRAC)

mask_ext_train = (
    (train_df_full["excess_252"] <= q_low_train) |
    (train_df_full["excess_252"] >= q_high_train)
)
mask_ext_test = (
    (test_df_full["excess_252"] <= q_low_test) |
    (test_df_full["excess_252"] >= q_high_test)
)

train_df = train_df_full[mask_ext_train].copy()
test_df  = test_df_full[mask_ext_test].copy()

train_df["y"] = (train_df["excess_252"] >= q_high_train).astype(int)
test_df["y"]  = (test_df["excess_252"] >= q_high_test).astype(int)

y_train = train_df["y"].values
y_test  = test_df["y"].values

X_num_train = X_num_df.loc[train_df.index].values
X_num_test  = X_num_df.loc[test_df.index].values

# texte : TF-IDF appris sur le train uniquement
print("Construction des features texte (TF-IDF sur Item 7, PRE-COVID split fixe)...")
X_text_train, X_text_test, _ = build_text_features(train_df, test_df, text_col="item_7")

print(f"Train extrêmes : {len(train_df)}, Test extrêmes : {len(test_df)}")
print("Répartition des labels sur le TEST (extrêmes) :")
print(test_df["y"].value_counts(normalize=True).rename("proportion"))

# standardisation des num puis concat
scaler = StandardScaler()
X_num_train_scaled = scaler.fit_transform(X_num_train)
X_num_test_scaled  = scaler.transform(X_num_test)

X_train_all = hstack([X_text_train, csr_matrix(X_num_train_scaled)])
X_test_all  = hstack([X_text_test,  csr_matrix(X_num_test_scaled)])

print("Dimensions X_train_all (texte+num) :", X_train_all.shape)
print("Dimensions X_test_all  (texte+num) :", X_test_all.shape)

# LogReg
print("\nEntraînement LogReg (texte + prix, extrêmes, PRE-COVID)...")
lr = LogisticRegression(max_iter=1000, n_jobs=-1)
lr.fit(X_train_all, y_train)

y_proba_lr = lr.predict_proba(X_test_all)[:, 1]
y_pred_lr  = (y_proba_lr > 0.5).astype(int)

print("\n=== LogReg (texte + prix, extrêmes, PRE-COVID) ===")
print("AUC (test) :", roc_auc_score(y_test, y_proba_lr))
print(classification_report(y_test, y_pred_lr))

# XGBoost
print("Entraînement XGBoost (texte + prix, extrêmes, PRE-COVID)...")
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

print("\n=== XGBoost (texte + prix, extrêmes, PRE-COVID) ===")
print("AUC (test) :", roc_auc_score(y_test, y_proba_xgb))
print(classification_report(y_test, y_pred_xgb))

# Portefeuille sur extrêmes (pré-Covid)
test_df_eval = test_df.copy().reset_index(drop=True)
test_df_eval["y_proba_xgb"] = y_proba_xgb
test_df_eval["excess_252_clipped"] = test_df_eval["excess_252"].clip(0.2, 5.0)

q_top = test_df_eval["y_proba_xgb"].quantile(1 - TOP_K_FRACTION)
top = test_df_eval[test_df_eval["y_proba_xgb"] >= q_top]
rest = test_df_eval[test_df_eval["y_proba_xgb"] < q_top]

print("\n=== Portefeuille XGBoost (top 20% vs reste, extrêmes, PRE-COVID) ===")
print(f"Nb obs test : {len(test_df_eval)}, TOP : {len(top)}, RESTE : {len(rest)}")
print("Perf moyenne 1 an vs S&P (excess_252_clipped):")
print(" - TOP  :", top["excess_252_clipped"].mean())
print(" - RESTE:", rest["excess_252_clipped"].mean())
print(" - TOUT :", test_df_eval["excess_252_clipped"].mean())


# -----------------------------------------------------
# 7. WALK-FORWARD PRE-COVID 2010–2019 (Folds 1–6)
# -----------------------------------------------------

print("\n" + "#"*70)
print("WALK-FORWARD VALIDATION 2010–2019 (PRE-COVID)")
print("#"*70)

folds_pre = [
    (2013, 2014),
    (2014, 2015),
    (2015, 2016),
    (2016, 2017),
    (2017, 2018),
    (2018, 2019),
]

results_pre = []

for i, (train_end, test_year) in enumerate(folds_pre, start=1):
    print("\n" + "="*70)
    print(f"FOLD {i} : train 2010–{train_end}, test {test_year}")
    print("="*70)

    train_df_full_fold = df_pre[(df_pre["year"] >= 2010) & (df_pre["year"] <= train_end)].copy()
    test_df_full_fold  = df_pre[df_pre["year"] == test_year].copy()

    if len(train_df_full_fold) < 200 or len(test_df_full_fold) < 50:
        print(f"Fold {i} : trop peu de données, on skip.")
        continue

    # extrêmes
    q_low_train_fold  = train_df_full_fold["excess_252"].quantile(EXTREME_FRAC)
    q_high_train_fold = train_df_full_fold["excess_252"].quantile(1 - EXTREME_FRAC)

    q_low_test_fold  = test_df_full_fold["excess_252"].quantile(EXTREME_FRAC)
    q_high_test_fold = test_df_full_fold["excess_252"].quantile(1 - EXTREME_FRAC)

    mask_ext_train_fold = (
        (train_df_full_fold["excess_252"] <= q_low_train_fold) |
        (train_df_full_fold["excess_252"] >= q_high_train_fold)
    )
    mask_ext_test_fold = (
        (test_df_full_fold["excess_252"] <= q_low_test_fold) |
        (test_df_full_fold["excess_252"] >= q_high_test_fold)
    )

    train_df_fold = train_df_full_fold[mask_ext_train_fold].copy()
    test_df_fold  = test_df_full_fold[mask_ext_test_fold].copy()

    if len(train_df_fold) < 100 or len(test_df_fold) < 50:
        print(f"Fold {i} : trop peu d'extrêmes, on skip.")
        continue

    train_df_fold["y"] = (train_df_fold["excess_252"] >= q_high_train_fold).astype(int)
    test_df_fold["y"]  = (test_df_fold["excess_252"] >= q_high_test_fold).astype(int)

    y_train_fold = train_df_fold["y"].values
    y_test_fold  = test_df_fold["y"].values

    X_num_train_fold = X_num_df.loc[train_df_fold.index].values
    X_num_test_fold  = X_num_df.loc[test_df_fold.index].values

    # texte : TF-IDF sur le train du fold uniquement
    print("Construction des features texte (TF-IDF) pour le fold...")
    X_text_train_fold, X_text_test_fold, _ = build_text_features(train_df_fold, test_df_fold)

    print(f"Train extrêmes : {len(train_df_fold)}, Test extrêmes : {len(test_df_fold)}")
    print("Répartition des labels sur le TEST (extrêmes) :")
    print(test_df_fold["y"].value_counts(normalize=True).rename("proportion"))

    scaler_fold = StandardScaler()
    X_num_train_scaled_fold = scaler_fold.fit_transform(X_num_train_fold)
    X_num_test_scaled_fold  = scaler_fold.transform(X_num_test_fold)

    X_train_scaled_fold = hstack([X_text_train_fold, csr_matrix(X_num_train_scaled_fold)])
    X_test_scaled_fold  = hstack([X_text_test_fold,  csr_matrix(X_num_test_scaled_fold)])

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

    # Portefeuille top 20% (extrêmes)
    test_df_eval_fold = test_df_fold.copy().reset_index(drop=True)
    test_df_eval_fold["y_proba_xgb"] = y_proba_fold
    test_df_eval_fold["excess_252_clipped"] = test_df_eval_fold["excess_252"].clip(0.2, 5.0)

    q_top_fold = test_df_eval_fold["y_proba_xgb"].quantile(1 - TOP_K_FRACTION)
    top_fold = test_df_eval_fold[test_df_eval_fold["y_proba_xgb"] >= q_top_fold]
    rest_fold = test_df_eval_fold[test_df_eval_fold["y_proba_xgb"] < q_top_fold]

    mean_top  = top_fold["excess_252_clipped"].mean()
    mean_rest = rest_fold["excess_252_clipped"].mean()
    mean_all  = test_df_eval_fold["excess_252_clipped"].mean()

    print(f"\n=== Portefeuille XGBoost (fold {i}, top 20% vs reste, EXTRÊMES) ===")
    print(f"Nb obs test extrêmes : {len(test_df_eval_fold)}, TOP : {len(top_fold)}, RESTE : {len(rest_fold)}")
    print("Perf moyenne 1 an vs S&P (excess_252_clipped):")
    print(" - TOP  :", mean_top)
    print(" - RESTE:", mean_rest)
    print(" - TOUT :", mean_all)

    # t-test approx
    top_ret = top_fold["excess_252_clipped"].values
    rest_ret = rest_fold["excess_252_clipped"].values
    mean_diff = top_ret.mean() - rest_ret.mean()
    std_diff = np.sqrt(top_ret.var(ddof=1)/len(top_ret) + rest_ret.var(ddof=1)/len(rest_ret))
    t_stat = mean_diff / (std_diff + 1e-12)

    print("\nTest simple TOP vs RESTE :")
    print("Différence de moyenne :", mean_diff)
    print("t-stat approx         :", t_stat)

    results_pre.append({
        "fold": i,
        "train_end": train_end,
        "test_year": test_year,
        "n_train_ext": len(train_df_fold),
        "n_test_ext": len(test_df_fold),
        "auc": auc_fold,
        "mean_top": mean_top,
        "mean_rest": mean_rest,
        "mean_diff": mean_diff,
        "t_stat": t_stat,
    })

print("\n" + "#"*70)
print("RÉSUMÉ DES FOLDS PRE-COVID")
print("#"*70)

if len(results_pre) == 0:
    print("Aucun fold valide.")
else:
    res_pre_df = pd.DataFrame(results_pre)
    print(res_pre_df[[
        "fold", "train_end", "test_year",
        "auc", "mean_top", "mean_rest", "mean_diff", "t_stat"
    ]])

    print("\nMoyennes globales sur tous les folds :")
    print("AUC moyen        :", res_pre_df["auc"].mean())
    print("Diff TOP-RESTE   :", res_pre_df["mean_diff"].mean())
    print("t-stat moyen     :", res_pre_df["t_stat"].mean())


# -----------------------------------------------------
# 8. STRESS-TEST COVID (2020–2022) : train 2010–2018, test 2020–2022
# -----------------------------------------------------

print("\n" + "#"*70)
print("STRESS-TEST COVID (2020–2022) - train PRE-COVID (2010–2018)")
print("#"*70)

train_df_full_stress = df_pre[(df_pre["year"] >= 2010) & (df_pre["year"] <= 2018)].copy()

q_low_train_stress  = train_df_full_stress["excess_252"].quantile(EXTREME_FRAC)
q_high_train_stress = train_df_full_stress["excess_252"].quantile(1 - EXTREME_FRAC)

mask_ext_train_stress = (
    (train_df_full_stress["excess_252"] <= q_low_train_stress) |
    (train_df_full_stress["excess_252"] >= q_high_train_stress)
)

train_df_stress = train_df_full_stress[mask_ext_train_stress].copy()
train_df_stress["y"] = (train_df_stress["excess_252"] >= q_high_train_stress).astype(int)
y_train_stress = train_df_stress["y"].values

X_num_train_stress = X_num_df.loc[train_df_stress.index].values
X_num_covid        = X_num_df.loc[df_covid.index].values

print(f"Train PRE-COVID extrêmes (2010–2018) : {len(train_df_stress)}")
print(f"Nb obs Covid total (2020–2022)      : {len(df_covid)}")

# TF-IDF : fit sur le train PRE-COVID extrêmes, transform sur tout Covid
X_text_train_stress, X_text_covid, _ = build_text_features(train_df_stress, df_covid)

scaler_stress = StandardScaler()
X_num_train_stress_scaled = scaler_stress.fit_transform(X_num_train_stress)
X_num_covid_scaled        = scaler_stress.transform(X_num_covid)

X_train_stress_scaled = hstack([X_text_train_stress, csr_matrix(X_num_train_stress_scaled)])
X_covid_scaled        = hstack([X_text_covid,        csr_matrix(X_num_covid_scaled)])

xgb_stress = XGBClassifier(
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

xgb_stress.fit(X_train_stress_scaled, y_train_stress)

y_proba_covid = xgb_stress.predict_proba(X_covid_scaled)[:, 1]

covid_eval = df_covid.copy().reset_index(drop=True)
covid_eval["y_proba_xgb"] = y_proba_covid
covid_eval["excess_252_clipped"] = covid_eval["excess_252"].clip(0.2, 5.0)

q_top_covid = covid_eval["y_proba_xgb"].quantile(1 - TOP_K_FRACTION)
top_covid = covid_eval[covid_eval["y_proba_xgb"] >= q_top_covid]
rest_covid = covid_eval[covid_eval["y_proba_xgb"] < q_top_covid]

print(f"Nb obs COVID : {len(covid_eval)}, TOP : {len(top_covid)}, RESTE : {len(rest_covid)}")
print("Perf moyenne 1 an vs S&P (excess_252_clipped):")
print(" - TOP  :", top_covid["excess_252_clipped"].mean())
print(" - RESTE:", rest_covid["excess_252_clipped"].mean())
print(" - TOUT :", covid_eval["excess_252_clipped"].mean())


# -----------------------------------------------------
# 9. WALK-FORWARD COVID 2020–2022 (Folds 7–9)
# -----------------------------------------------------

print("\n" + "#"*70)
print("WALK-FORWARD 2020–2022 (INCLUANT LES ANNÉES COVID)")
print("#"*70)

folds_covid = [
    (2019, 2020),  # train 2010–2019, test 2020
    (2020, 2021),  # train 2010–2020, test 2021
    (2021, 2022),  # train 2010–2021, test 2022
]

results_covid = []

for j, (train_end, test_year) in enumerate(folds_covid, start=7):
    print("\n" + "="*70)
    print(f"FOLD {j} : train 2010–{train_end}, test {test_year} (incluant Covid)")
    print("="*70)

    train_df_full_fold = df[(df["year"] >= 2010) & (df["year"] <= train_end)].copy()
    test_df_full_fold  = df[df["year"] == test_year].copy()

    if len(train_df_full_fold) < 200 or len(test_df_full_fold) < 50:
        print(f"Fold {j} : trop peu de données, on skip.")
        continue

    q_low_train_fold  = train_df_full_fold["excess_252"].quantile(EXTREME_FRAC)
    q_high_train_fold = train_df_full_fold["excess_252"].quantile(1 - EXTREME_FRAC)

    q_low_test_fold  = test_df_full_fold["excess_252"].quantile(EXTREME_FRAC)
    q_high_test_fold = test_df_full_fold["excess_252"].quantile(1 - EXTREME_FRAC)

    mask_ext_train_fold = (
        (train_df_full_fold["excess_252"] <= q_low_train_fold) |
        (train_df_full_fold["excess_252"] >= q_high_train_fold)
    )
    mask_ext_test_fold = (
        (test_df_full_fold["excess_252"] <= q_low_test_fold) |
        (test_df_full_fold["excess_252"] >= q_high_test_fold)
    )

    train_df_fold = train_df_full_fold[mask_ext_train_fold].copy()
    test_df_fold  = test_df_full_fold[mask_ext_test_fold].copy()

    if len(train_df_fold) < 100 or len(test_df_fold) < 50:
        print(f"Fold {j} : trop peu d'extrêmes, on skip.")
        continue

    train_df_fold["y"] = (train_df_fold["excess_252"] >= q_high_train_fold).astype(int)
    test_df_fold["y"]  = (test_df_fold["excess_252"] >= q_high_test_fold).astype(int)

    y_train_fold = train_df_fold["y"].values
    y_test_fold  = test_df_fold["y"].values

    X_num_train_fold = X_num_df.loc[train_df_fold.index].values
    X_num_test_fold  = X_num_df.loc[test_df_fold.index].values

    # TF-IDF par fold
    print("Construction des features texte (TF-IDF) pour le fold Covid...")
    X_text_train_fold, X_text_test_fold, _ = build_text_features(train_df_fold, test_df_fold)

    print(f"Train extrêmes : {len(train_df_fold)}, Test extrêmes : {len(test_df_fold)}")
    print("Répartition des labels sur le TEST (extrêmes) :")
    print(test_df_fold["y"].value_counts(normalize=True).rename("proportion"))

    scaler_fold = StandardScaler()
    X_num_train_scaled_fold = scaler_fold.fit_transform(X_num_train_fold)
    X_num_test_scaled_fold  = scaler_fold.transform(X_num_test_fold)

    X_train_scaled_fold = hstack([X_text_train_fold, csr_matrix(X_num_train_scaled_fold)])
    X_test_scaled_fold  = hstack([X_text_test_fold,  csr_matrix(X_num_test_scaled_fold)])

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
    print(f"\nAUC (test, fold {j}) : {auc_fold:.4f}")
    print(classification_report(y_test_fold, y_pred_fold, digits=3))

    # Portefeuille top 20% (extrêmes)
    test_df_eval_fold = test_df_fold.copy().reset_index(drop=True)
    test_df_eval_fold["y_proba_xgb"] = y_proba_fold
    test_df_eval_fold["excess_252_clipped"] = test_df_eval_fold["excess_252"].clip(0.2, 5.0)

    q_top_fold = test_df_eval_fold["y_proba_xgb"].quantile(1 - TOP_K_FRACTION)
    top_fold = test_df_eval_fold[test_df_eval_fold["y_proba_xgb"] >= q_top_fold]
    rest_fold = test_df_eval_fold[test_df_eval_fold["y_proba_xgb"] < q_top_fold]

    mean_top  = top_fold["excess_252_clipped"].mean()
    mean_rest = rest_fold["excess_252_clipped"].mean()
    mean_all  = test_df_eval_fold["excess_252_clipped"].mean()

    print(f"\n=== Portefeuille XGBoost (fold {j}, top 20% vs reste, EXTRÊMES, ANNÉE {test_year}) ===")
    print(f"Nb obs test extrêmes : {len(test_df_eval_fold)}, TOP : {len(top_fold)}, RESTE : {len(rest_fold)}")
    print("Perf moyenne 1 an vs S&P (excess_252_clipped):")
    print(" - TOP  :", mean_top)
    print(" - RESTE:", mean_rest)
    print(" - TOUT :", mean_all)

    # t-test approx
    top_ret = top_fold["excess_252_clipped"].values
    rest_ret = rest_fold["excess_252_clipped"].values
    mean_diff = top_ret.mean() - rest_ret.mean()
    std_diff = np.sqrt(top_ret.var(ddof=1)/len(top_ret) + rest_ret.var(ddof=1)/len(rest_ret))
    t_stat = mean_diff / (std_diff + 1e-12)

    print("\nTest simple TOP vs RESTE :")
    print("Différence de moyenne :", mean_diff)
    print("t-stat approx         :", t_stat)

    results_covid.append({
        "fold": j,
        "train_end": train_end,
        "test_year": test_year,
        "n_train_ext": len(train_df_fold),
        "n_test_ext": len(test_df_fold),
        "auc": auc_fold,
        "mean_top": mean_top,
        "mean_rest": mean_rest,
        "mean_diff": mean_diff,
        "t_stat": t_stat,
    })

print("\n" + "#"*70)
print("RÉSUMÉ DES FOLDS 2020–2022 (INCLUANT COVID)")
print("#"*70)

if len(results_covid) == 0:
    print("Aucun fold Covid valide.")
else:
    res_covid_df = pd.DataFrame(results_covid)
    print(res_covid_df[[
        "fold", "train_end", "test_year",
        "auc", "mean_top", "mean_rest", "mean_diff", "t_stat"
    ]])

    print("\nMoyennes globales sur 2020–2022 :")
    print("AUC moyen        :", res_covid_df["auc"].mean())
    print("Diff TOP-RESTE   :", res_covid_df["mean_diff"].mean())
    print("t-stat moyen     :", res_covid_df["t_stat"].mean())
