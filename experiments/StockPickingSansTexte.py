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
TEST_START_YEAR = 2018    # train <= 2017, test >= 2018 (pour le split "fixe")
TOP_K_FRACTION = 0.4    # top 40% pour l'analyse portefeuille
EXTREME_FRAC = 0.4       # top / bottom 40% des perfs vs S&P

warnings.filterwarnings("ignore", category=FutureWarning, module="yfinance")


# -----------------------------------------------------
# 1. Charger le dataset HF + mapping CIK -> Ticker
# -----------------------------------------------------

print("Chargement du dataset SP500-EDGAR-10K...")
ds = load_dataset("jlohding/sp500-edgar-10k", split="train")

def add_texts_and_year(row):
    """
    Concatène Item 1 + 1A + 7 en full_text (même si on
    ne l'utilise pas dans le modèle), et ajoute l'année.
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

# on garde les mêmes filtres que la version "avec texte"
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

# On enlève les années Covid (>= 2020)
df = df[df["year"] < 2020].copy()
print("Nb de filings après suppression des années Covid (>= 2020) :", len(df))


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

    if isinstance(px.columns, pd.MultiIndex):
        level0 = px.columns.get_level_values(0)
        if "Adj Close" in level0:
            close = px["Adj Close"][ticker]
        else:
            close = px["Close"][ticker]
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
print(f"Filings après ajout des features de prix : {len(df)}")


# -----------------------------------------------------
# 4. Autres features numériques (proxy fonda SANS TEXTE)
# -----------------------------------------------------

print("Création des autres features numériques (proxy fonda, sans texte)...")

df["log_mkt_cap"] = np.log(df["mkt_cap"].where(df["mkt_cap"] > 0))
df["covid_flag"] = df["year"].between(2020, 2021).astype(int)  # sera 0 ici mais pas grave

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

X_num = df[num_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)

# pour la partie walk-forward plus bas
df["excess_252_clipped"] = df["excess_252"].clip(0.2, 5.0)


# -----------------------------------------------------
# 5. Split temporel train/test "fixe" + filtrage extrêmes
#    (train <= 2017, test >= 2018)
# -----------------------------------------------------

train_mask = df["year"] <= (TEST_START_YEAR - 1)
test_mask  = df["year"] >= TEST_START_YEAR

train_df_full = df[train_mask].copy()
test_df_full  = df[test_mask].copy()

X_num_train_full = X_num.loc[train_df_full.index].values
X_num_test_full  = X_num.loc[test_df_full.index].values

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

print(f"Train extrêmes : {len(train_df)}, Test extrêmes : {len(test_df)}")
print("Répartition des labels sur le TEST (extrêmes) :")
print(test_df["y"].value_counts(normalize=True).rename("proportion"))


# -----------------------------------------------------
# 6. Standardisation des features num (PAS DE TEXTE)
# -----------------------------------------------------

scaler = StandardScaler()
X_train_all = scaler.fit_transform(X_num_train)
X_test_all  = scaler.transform(X_num_test)

print("Dimensions X_train_all :", X_train_all.shape)
print("Dimensions X_test_all  :", X_test_all.shape)


# -----------------------------------------------------
# 7. Modèle LogReg (baseline sans texte)
# -----------------------------------------------------

print("\nEntraînement LogReg (prix + fonda, extrêmes, SANS TEXTE)...")

lr = LogisticRegression(max_iter=1000, n_jobs=-1)
lr.fit(X_train_all, y_train)

y_proba_lr = lr.predict_proba(X_test_all)[:, 1]
y_pred_lr  = (y_proba_lr > 0.5).astype(int)

print("\n=== LogReg (prix + fonda, extrêmes, SANS TEXTE) ===")
print("AUC (test) :", roc_auc_score(y_test, y_proba_lr))
print(classification_report(y_test, y_pred_lr))


# -----------------------------------------------------
# 8. Modèle XGBoost (sans texte)
# -----------------------------------------------------

print("Entraînement XGBoost (prix + fonda, extrêmes, SANS TEXTE)...")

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

print("\n=== XGBoost (prix + fonda, extrêmes, SANS TEXTE) ===")
print("AUC (test) :", roc_auc_score(y_test, y_proba_xgb))
print(classification_report(y_test, y_pred_xgb))


# -----------------------------------------------------
# 9. Analyse portefeuille sur XGBoost (top 10%)
# -----------------------------------------------------

test_df_eval = test_df.copy().reset_index(drop=True)
test_df_eval["y_proba_xgb"] = y_proba_xgb
test_df_eval["excess_252_clipped"] = test_df_eval["excess_252"].clip(0.2, 5.0)

q_top = test_df_eval["y_proba_xgb"].quantile(1 - TOP_K_FRACTION)
top = test_df_eval[test_df_eval["y_proba_xgb"] >= q_top]
rest = test_df_eval[test_df_eval["y_proba_xgb"] < q_top]

print("\n=== Portefeuille XGBoost (top 10% vs reste, extrêmes, SANS TEXTE) ===")
print(f"Nb obs test : {len(test_df_eval)}, TOP : {len(top)}, RESTE : {len(rest)}")
print("Perf moyenne 1 an vs S&P (excess_252_clipped):")
print(" - TOP  :", top["excess_252_clipped"].mean())
print(" - RESTE:", rest["excess_252_clipped"].mean())
print(" - TOUT :", test_df_eval["excess_252_clipped"].mean())


# -----------------------------------------------------
# 10. Walk-forward validation 2010–2019 (6 folds)
# -----------------------------------------------------

print("\n" + "#"*70)
print("WALK-FORWARD VALIDATION 2010–2019")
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

    X_num_train_full_fold = X_num.loc[train_df_full_fold.index].values
    X_num_test_full_fold  = X_num.loc[test_df_full_fold.index].values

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

    # 5) Analyse portefeuille top 10% sur CE fold
    test_df_eval_fold = test_df_fold.copy().reset_index(drop=True)
    test_df_eval_fold["y_proba_xgb"] = y_proba_fold

    q_top_fold = test_df_eval_fold["y_proba_xgb"].quantile(1 - TOP_K_FRACTION)
    top_fold = test_df_eval_fold[test_df_eval_fold["y_proba_xgb"] >= q_top_fold]
    rest_fold = test_df_eval_fold[test_df_eval_fold["y_proba_xgb"] < q_top_fold]

    mean_top  = top_fold["excess_252_clipped"].mean()
    mean_rest = rest_fold["excess_252_clipped"].mean()
    mean_all  = test_df_eval_fold["excess_252_clipped"].mean()

    print(f"\n=== Portefeuille XGBoost (fold {i}, top 10% vs reste) ===")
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
