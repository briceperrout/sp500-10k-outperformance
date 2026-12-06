import numpy as np
import pandas as pd
import yfinance as yf

from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, classification_report

from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier


# -----------------------------------------------------
# 0. Configs générales
# -----------------------------------------------------

PRICE_START = "2010-01-01"
TEST_START_YEAR = 2018      # train <= 2017, test >= 2018
TOP_K_FRACTION = 0.2        # top 20% pour l'analyse portefeuille


# -----------------------------------------------------
# 1. Charger le dataset HF + mapping CIK -> Ticker
# -----------------------------------------------------

print("Chargement du dataset SP500-EDGAR-10K...")
ds = load_dataset("jlohding/sp500-edgar-10k", split="train")

def add_text_and_year(row):
    parts = []
    for key in ["item_1", "item_1A", "item_7"]:
        txt = row.get(key)
        if txt is not None:
            parts.append(txt)
    row["full_text"] = "\n\n".join(parts)
    row["year"] = pd.to_datetime(row["date"]).year
    return row

ds = ds.map(add_text_and_year)
ds = ds.filter(lambda x: x["full_text"] is not None and len(x["full_text"]) > 200)

df = pd.DataFrame(ds)
df["date"] = pd.to_datetime(df["date"])
df = df.dropna(subset=["252_day_return"])
print(f"Filings après filtrage texte + 252_day_return : {len(df)}")

print("Chargement du mapping CIK -> ticker...")

# 1) Lire le CSV brut
map_df = pd.read_csv("cik_ticker.csv")
print("Colonnes mapping brutes :", map_df.columns.tolist())

# 2) Normaliser les noms de colonnes (minuscule, sans espaces)
map_df.columns = [c.strip().lower() for c in map_df.columns]
df.columns     = [c.strip().lower() for c in df.columns]

print("Colonnes df normalisées      :", df.columns.tolist())
print("Colonnes mapping normalisées :", map_df.columns.tolist())

# 3) Maintenant qu'on a 'symbol' en minuscule, on le renomme en 'ticker'
map_df = map_df.rename(columns={"symbol": "ticker"})
print("Colonnes mapping après rename symbol->ticker :", map_df.columns.tolist())

# 4) S'assurer que 'cik' existe et que les types sont les mêmes
df["cik"] = df["cik"].astype(int)
map_df["cik"] = map_df["cik"].astype(int)

# 5) Ne garder que ce qui nous sert
map_df = map_df[["cik", "ticker"]]

# 6) Merge sur 'cik'
df = df.merge(map_df, on="cik", how="inner")
print("Filings après merge avec tickers :", len(df))
print(df[["cik", "ticker", "company"]].head())


# -----------------------------------------------------
# 2. Récupérer le S&P 500 pour le label (comme avant)
# -----------------------------------------------------

print("Téléchargement du S&P 500 (^GSPC)...")
raw_spx = yf.download("^GSPC", start=PRICE_START, progress=False)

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

df["y"] = (df["excess_252"] > 1.0).astype(int)
print("Répartition des labels (1 = bat le S&P) :")
print(df["y"].value_counts(normalize=True))


# -----------------------------------------------------
# 3. Features de prix AVANT le filing (momentum, vol, drawdown)
# -----------------------------------------------------

def compute_price_features_for_ticker(ticker, sub_df):
    
    """sub_df : sous-dataframe pour un ticker (colonnes 'date', etc.)
    On renvoie un DF indexé comme sub_df avec des colonnes 
    mom_63, mom_126, mom_252, vol_63, dd_252"""
    
    start = sub_df["date"].min() - pd.Timedelta(days=400)
    end   = sub_df["date"].max() + pd.Timedelta(days=1)

    try:
        px = yf.download(ticker, start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"),
                         progress=False)
    except Exception:
        return pd.DataFrame(index=sub_df.index)  # vide si erreur

    if px.empty:
        return pd.DataFrame(index=sub_df.index)

    # Récupérer un prix propre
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

    # Fonctions rolling pour chaque date de filing
    feats = []
    for idx, row in sub_df.iterrows():
        d = row["date"]
        # On prend les données strictement AVANT la date du 10-K
        hist = close[close.index < d]

        if len(hist) < 260:
            feats.append({"mom_63": np.nan,
                          "mom_126": np.nan,
                          "mom_252": np.nan,
                          "vol_63": np.nan,
                          "dd_252": np.nan})
            continue

        # Fenêtres
        h_63  = hist.iloc[-63:]
        h_126 = hist.iloc[-126:]
        h_252 = hist.iloc[-252:]

        # Momentum = ratio de prix (fin / début)
        mom_63  = h_63["close"].iloc[-1] / h_63["close"].iloc[0]
        mom_126 = h_126["close"].iloc[-1] / h_126["close"].iloc[0]
        mom_252 = h_252["close"].iloc[-1] / h_252["close"].iloc[0]

        # Volatilité = std des retours journaliers sur 63 j
        vol_63 = h_63["ret"].std()

        # Drawdown max sur 252 j
        running_max = h_252["close"].cummax()
        drawdowns = h_252["close"] / running_max - 1
        dd_252 = drawdowns.min()  # valeur négative

        feats.append({
            "mom_63": mom_63,
            "mom_126": mom_126,
            "mom_252": mom_252,
            "vol_63": vol_63,
            "dd_252": dd_252,
        })

    feats_df = pd.DataFrame(feats, index=sub_df.index)
    return feats_df


print("Calcul des features de prix (peut prendre du temps)...")
price_feats_list = []
for ticker, sub in df.groupby("ticker"):
    feats_t = compute_price_features_for_ticker(ticker, sub)
    price_feats_list.append(feats_t)

price_feats = pd.concat(price_feats_list).sort_index()
df = pd.concat([df, price_feats], axis=1)

# Nettoyage des NaN
df = df.dropna(subset=["mom_63", "mom_126", "mom_252", "vol_63", "dd_252"])
print(f"Filings après ajout des features de prix : {len(df)}")


# -----------------------------------------------------
# 4. Autres features num (fondamentaux simples + texte global)
# -----------------------------------------------------

print("Création des autres features numériques...")

df["len_text"] = df["full_text"].str.len()
df["n_words"] = df["full_text"].str.split().str.len()
df["log_mkt_cap"] = np.log(df["mkt_cap"].where(df["mkt_cap"] > 0))
df["covid_flag"] = df["year"].between(2020, 2021).astype(int)

risk_words = ["risk", "uncertain", "uncertainty", "volatility", "downturn", "adverse", "decline"]
pos_words  = ["growth", "opportunity", "strong", "improve", "increase", "expansion", "record"]

def count_words(text, vocab):
    t = text.lower()
    return sum(t.count(w) for w in vocab)

df["risk_count"] = df["full_text"].apply(lambda t: count_words(t, risk_words))
df["pos_count"]  = df["full_text"].apply(lambda t: count_words(t, pos_words))
df["risk_ratio"] = df["risk_count"] / (df["n_words"] + 1)
df["pos_ratio"]  = df["pos_count"]  / (df["n_words"] + 1)

num_cols = [
    "log_mkt_cap",
    "len_text",
    "n_words",
    "sic",
    "covid_flag",
    "risk_ratio",
    "pos_ratio",
    "mom_63",
    "mom_126",
    "mom_252",
    "vol_63",
    "dd_252",
]

X_num = df[num_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
y = df["y"].values

# -----------------------------------------------------
# 5. Split temporel train/test
# -----------------------------------------------------

train_mask = df["year"] <= (TEST_START_YEAR - 1)
test_mask  = df["year"] >= TEST_START_YEAR

train_df = df[train_mask].copy()
test_df  = df[test_mask].copy()

X_num_train = X_num[train_mask].values
X_num_test  = X_num[test_mask].values

y_train = y[train_mask]
y_test  = y[test_mask]

print(f"Train : {len(train_df)}, Test : {len(test_df)}")


# -----------------------------------------------------
# 6. Embeddings du texte (Item 1+1A+7) + concat avec features num
# -----------------------------------------------------

print("Chargement du modèle d'embeddings (MiniLM)...")
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

print("Encodage des textes (train)...")
emb_train = embedder.encode(train_df["full_text"].tolist(),
                            batch_size=16, show_progress_bar=True)
print("Encodage des textes (test)...")
emb_test = embedder.encode(test_df["full_text"].tolist(),
                           batch_size=16, show_progress_bar=True)

# Standardiser X_num
scaler = StandardScaler()
X_num_train_scaled = scaler.fit_transform(X_num_train)
X_num_test_scaled  = scaler.transform(X_num_test)

# Concat embeddings + num features
X_train_all = np.hstack([emb_train, X_num_train_scaled])
X_test_all  = np.hstack([emb_test,  X_num_test_scaled])


# -----------------------------------------------------
# 7. Modèle LogReg (baseline avancée)
# -----------------------------------------------------

print("Entraînement LogReg...")

lr = LogisticRegression(max_iter=1000, n_jobs=-1)
lr.fit(X_train_all, y_train)

y_proba_lr = lr.predict_proba(X_test_all)[:, 1]
y_pred_lr  = lr.predict(X_test_all)

print("\n=== LogReg (texte + prix + fonda) ===")
print("AUC :", roc_auc_score(y_test, y_proba_lr))
print(classification_report(y_test, y_pred_lr))


# -----------------------------------------------------
# 8. Modèle XGBoost (non linéaire)
# -----------------------------------------------------

print("Entraînement XGBoost...")

xgb = XGBClassifier(
    n_estimators=400,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="binary:logistic",
    eval_metric="auc",
    n_jobs=-1,
    random_state=0,
)

xgb.fit(X_train_all, y_train)

y_proba_xgb = xgb.predict_proba(X_test_all)[:, 1]
y_pred_xgb  = (y_proba_xgb > 0.5).astype(int)

print("\n=== XGBoost (texte + prix + fonda) ===")
print("AUC :", roc_auc_score(y_test, y_proba_xgb))
print(classification_report(y_test, y_pred_xgb))


# -----------------------------------------------------
# 9. Analyse portefeuille sur XGBoost (top 20%)
# -----------------------------------------------------

test_df = test_df.reset_index(drop=True)
test_df["y_proba_xgb"] = y_proba_xgb
test_df["excess_252_clipped"] = test_df["excess_252"].clip(0.2, 5.0)

q = test_df["y_proba_xgb"].quantile(1 - TOP_K_FRACTION)
top = test_df[test_df["y_proba_xgb"] >= q]
rest = test_df[test_df["y_proba_xgb"] < q]

print("\n=== Portefeuille XGBoost (top 20% vs reste) ===")
print(f"Nb obs test : {len(test_df)}, TOP : {len(top)}, RESTE : {len(rest)}")
print("Perf moyenne 1 an vs S&P (excess_252_clipped):")
print(" - TOP  :", top["excess_252_clipped"].mean())
print(" - RESTE:", rest["excess_252_clipped"].mean())
print(" - TOUT :", test_df["excess_252_clipped"].mean())
