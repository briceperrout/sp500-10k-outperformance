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

PRICE_START      = "2010-01-01"

TRAIN_END_YEAR   = 2015
VAL_START_YEAR   = 2016
VAL_END_YEAR     = 2017
TEST_START_YEAR  = 2018

TOP_K_FRACTION   = 0.2   # top 20% pour l'analyse portefeuille


# -----------------------------------------------------
# 1. Charger le dataset HF + mapping CIK -> Ticker
# -----------------------------------------------------

print("Chargement du dataset SP500-EDGAR-10K...")
ds = load_dataset("jlohding/sp500-edgar-10k", split="train")

def add_text_and_year(row):
    parts = []
    # on concatène Item 1, 1A et 7
    for key in ["item_1", "item_1a", "item_7"]:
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

map_df = pd.read_csv("cik_ticker.csv")
print("Colonnes mapping brutes :", map_df.columns.tolist())

# Normalisation noms de colonnes (minuscule)
map_df.columns = [c.strip().lower() for c in map_df.columns]
df.columns     = [c.strip().lower() for c in df.columns]

print("Colonnes df normalisées      :", df.columns.tolist())
print("Colonnes mapping normalisées :", map_df.columns.tolist())

# symbol -> ticker
map_df = map_df.rename(columns={"symbol": "ticker"})
print("Colonnes mapping après rename symbol->ticker :", map_df.columns.tolist())

# Alignement des types de CIK
df["cik"] = df["cik"].astype(int)
map_df["cik"] = map_df["cik"].astype(int)

# On garde seulement ce qui est utile
map_df = map_df[["cik", "ticker"]]

# Merge dataset HF + mapping CIK-ticker
df = df.merge(map_df, on="cik", how="inner")
print("Filings après merge avec tickers :", len(df))
print(df[["cik", "ticker", "company"]].head())


# -----------------------------------------------------
# 2. Récupérer le S&P 500 pour le label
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


# -----------------------------------------------------
# 2bis. Redéfinition de la tâche : extrêmes top/bottom 30%
# -----------------------------------------------------

print("\nRedéfinition de la tâche : top/bottom 30 % sur excess_252")

train_mask_full = df["year"] <= TRAIN_END_YEAR

q_low = df.loc[train_mask_full, "excess_252"].quantile(0.3)
q_high = df.loc[train_mask_full, "excess_252"].quantile(0.7)

print(f"Quantiles train sur excess_252 : q30 = {q_low:.4f}, q70 = {q_high:.4f}")

# On garde uniquement les extrêmes
df = df[(df["excess_252"] <= q_low) | (df["excess_252"] >= q_high)].copy()

# Label : 1 = forte surperformance (top 30%), 0 = forte sous-performance (bottom 30%)
df["y"] = (df["excess_252"] >= q_high).astype(int)

print("Taille dataset après filtrage extrêmes :", len(df))
print("Répartition des labels (1 = forte surperf) :")
print(df["y"].value_counts(normalize=True))


# -----------------------------------------------------
# 3. Features de prix AVANT le filing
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
        px = yf.download(ticker, start=start.strftime("%Y-%m-%d"),
                         end=end.strftime("%Y-%m-%d"),
                         progress=False)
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
        dd_252 = drawdowns.min()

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

df = df.dropna(subset=["mom_63", "mom_126", "mom_252", "vol_63", "dd_252"])
print(f"Filings après ajout des features de prix : {len(df)}")


# -----------------------------------------------------
# 4. Autres features num (fondamentaux simples + texte global)
# -----------------------------------------------------

print("Création des autres features numériques...")

df["len_text"]   = df["full_text"].str.len()
df["n_words"]    = df["full_text"].str.split().str.len()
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
# 5. Split temporel train / val / test
# -----------------------------------------------------

train_mask = df["year"] <= TRAIN_END_YEAR
val_mask   = df["year"].between(VAL_START_YEAR, VAL_END_YEAR)
test_mask  = df["year"] >= TEST_START_YEAR

train_df = df[train_mask].copy()
val_df   = df[val_mask].copy()
test_df  = df[test_mask].copy()

X_num_train = X_num[train_mask].values
X_num_val   = X_num[val_mask].values
X_num_test  = X_num[test_mask].values

y_train = y[train_mask]
y_val   = y[val_mask]
y_test  = y[test_mask]

print(f"Train (extrêmes) : {len(train_df)}, Val : {len(val_df)}, Test : {len(test_df)}")
print("Répartition train :")
print(train_df["y"].value_counts(normalize=True))
print("Répartition val :")
print(val_df["y"].value_counts(normalize=True))
print("Répartition test :")
print(test_df["y"].value_counts(normalize=True))


# -----------------------------------------------------
# 6. Embeddings du texte (Item 1+1A+7) + concat avec features num
# -----------------------------------------------------

print("Chargement du modèle d'embeddings (MiniLM)...")
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

print("Encodage des textes (train)...")
emb_train = embedder.encode(train_df["full_text"].tolist(),
                            batch_size=16, show_progress_bar=True)
print("Encodage des textes (val)...")
emb_val = embedder.encode(val_df["full_text"].tolist(),
                          batch_size=16, show_progress_bar=True)
print("Encodage des textes (test)...")
emb_test = embedder.encode(test_df["full_text"].tolist(),
                           batch_size=16, show_progress_bar=True)

scaler = StandardScaler()
X_num_train_scaled = scaler.fit_transform(X_num_train)
X_num_val_scaled   = scaler.transform(X_num_val)
X_num_test_scaled  = scaler.transform(X_num_test)

X_train_all = np.hstack([emb_train, X_num_train_scaled])
X_val_all   = np.hstack([emb_val,   X_num_val_scaled])
X_test_all  = np.hstack([emb_test,  X_num_test_scaled])


# -----------------------------------------------------
# 7. Modèle LogReg (baseline avancée)
# -----------------------------------------------------

print("Entraînement LogReg...")

lr = LogisticRegression(max_iter=1000, n_jobs=-1, class_weight="balanced")
lr.fit(X_train_all, y_train)

y_proba_lr_val = lr.predict_proba(X_val_all)[:, 1]
y_proba_lr     = lr.predict_proba(X_test_all)[:, 1]

y_pred_lr = (y_proba_lr > 0.5).astype(int)

print("\n=== LogReg (texte + prix + fonda, extrêmes, seuil 0.5) ===")
print("AUC (test) :", roc_auc_score(y_test, y_proba_lr))
print(classification_report(y_test, y_pred_lr))


# -----------------------------------------------------
# 8. Modèle XGBoost (non linéaire)
# -----------------------------------------------------

print("Entraînement XGBoost...")

ratio = (y_train == 0).sum() / (y_train == 1).sum()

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
    scale_pos_weight=ratio,  # gestion du déséquilibre de classes
)

xgb.fit(X_train_all, y_train)

y_proba_xgb_val = xgb.predict_proba(X_val_all)[:, 1]
y_proba_xgb     = xgb.predict_proba(X_test_all)[:, 1]

# --- XGBoost avec seuil 0.5 (classique) ---
y_pred_xgb_05 = (y_proba_xgb > 0.5).astype(int)

print("\n=== XGBoost (texte + prix + fonda, extrêmes, seuil 0.5) ===")
print("AUC (test) :", roc_auc_score(y_test, y_proba_xgb))
print(classification_report(y_test, y_pred_xgb_05))


# -----------------------------------------------------
# 8bis. Choix du meilleur seuil sur la validation
# -----------------------------------------------------

best_thr = 0.5
best_acc = 0.0

for thr in np.linspace(0.1, 0.9, 81):
    y_pred_val_thr = (y_proba_xgb_val > thr).astype(int)
    acc = (y_pred_val_thr == y_val).mean()
    if acc > best_acc:
        best_acc = acc
        best_thr = thr

print(f"\nSeuil optimisé sur la validation : {best_thr:.3f}, accuracy val = {best_acc:.3f}")

y_pred_xgb_best = (y_proba_xgb > best_thr).astype(int)

print("\n=== XGBoost (seuil optimisé sur val) ===")
print("AUC (test) :", roc_auc_score(y_test, y_proba_xgb))
print(classification_report(y_test, y_pred_xgb_best))


# -----------------------------------------------------
# 9. Analyse portefeuille sur XGBoost (top 20% des scores test)
# -----------------------------------------------------

test_df = test_df.reset_index(drop=True)
test_df["y_proba_xgb"] = y_proba_xgb
test_df["excess_252_clipped"] = test_df["excess_252"].clip(0.2, 5.0)

q = test_df["y_proba_xgb"].quantile(1 - TOP_K_FRACTION)
top = test_df[test_df["y_proba_xgb"] >= q]
rest = test_df[test_df["y_proba_xgb"] < q]

print("\n=== Portefeuille XGBoost (top 20% vs reste, extrêmes) ===")
print(f"Nb obs test : {len(test_df)}, TOP : {len(top)}, RESTE : {len(rest)}")
print("Perf moyenne 1 an vs S&P (excess_252_clipped):")
print(" - TOP  :", top["excess_252_clipped"].mean())
print(" - RESTE:", rest["excess_252_clipped"].mean())
print(" - TOUT :", test_df["excess_252_clipped"].mean())
