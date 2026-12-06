import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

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
TEST_START_YEAR  = 2018      # train <= 2017, test >= 2018
TOP_K_FRACTION   = 0.2       # top 20% pour l'analyse portefeuille
EXTREME_Q        = 0.30      # on garde top/bottom 30% des perfs vs S&P


# -----------------------------------------------------
# 1. Charger le dataset HF, garder uniquement Item 7
# -----------------------------------------------------

print("Chargement du dataset SP500-EDGAR-10K...")
ds = load_dataset("jlohding/sp500-edgar-10k", split="train")

def add_year(row):
    row["year"] = pd.to_datetime(row["date"]).year
    return row

# Ajout de la colonne 'year'
ds = ds.map(add_year)

# Garder seulement les filings avec un Item 7 consistant
ds = ds.filter(lambda x: x["item_7"] is not None and len(x["item_7"]) > 200)

# Convertir en DataFrame pandas
df = pd.DataFrame(ds)
df["date"] = pd.to_datetime(df["date"])

# On garde uniquement les lignes avec un retour 252 jours non NaN
df = df.dropna(subset=["252_day_return"])
print(f"Filings après filtrage Item 7 + 252_day_return : {len(df)}")


# -----------------------------------------------------
# 2. Charger le mapping CIK -> ticker
# -----------------------------------------------------

print("Chargement du mapping CIK -> ticker...")

# Adapter le chemin si besoin
map_df = pd.read_csv("cik_ticker.csv")

# Normaliser les noms de colonnes (minuscule)
map_df.columns = [c.strip().lower() for c in map_df.columns]
df.columns     = [c.strip().lower() for c in df.columns]

# Renommer la colonne 'symbol' en 'ticker'
if "symbol" in map_df.columns:
    map_df = map_df.rename(columns={"symbol": "ticker"})

# S'assurer que 'cik' existe et est de même type des deux côtés
df["cik"]     = df["cik"].astype(int)
map_df["cik"] = map_df["cik"].astype(int)

# Ne garder que ce qui sert
map_df = map_df[["cik", "ticker"]]

# Merge pour ajouter le ticker dans df
df = df.merge(map_df, on="cik", how="inner")
print("Filings après merge avec tickers :", len(df))
print(df[["cik", "ticker", "company"]].head())


# -----------------------------------------------------
# 3. Récupérer le S&P 500 pour le label (excess return 1 an)
# -----------------------------------------------------

print("Téléchargement du S&P 500 (^GSPC)...")
raw_spx = yf.download("^GSPC", start=PRICE_START, progress=False)

# Gérer les colonnes simples ou MultiIndex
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

# Excess return vs S&P sur 1 an
df["excess_252"] = df["252_day_return"] / df["spx_fwd_252"]
df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["excess_252"])

# Label brut : 1 si surperforme le S&P, 0 sinon
df["y"] = (df["excess_252"] > 1.0).astype(int)
print("Répartition des labels (1 = bat le S&P) :")
print(df["y"].value_counts(normalize=True))


# -----------------------------------------------------
# 4. Features de prix AVANT le filing (momentum, vol, drawdown)
# -----------------------------------------------------

def compute_price_features_for_ticker(ticker, sub_df):
    """
    sub_df : sous-dataframe pour un ticker (colonnes 'date', etc.)
    On renvoie un DF indexé comme sub_df avec les colonnes :
    mom_63, mom_126, mom_252, vol_63, dd_252
    """
    start = sub_df["date"].min() - pd.Timedelta(days=400)
    end   = sub_df["date"].max() + pd.Timedelta(days=1)

    try:
        px = yf.download(
            ticker,
            start=start.strftime("%Y-%m-%d"),
            end=end.strftime("%Y-%m-%d"),
            progress=False,
        )
    except Exception:
        return pd.DataFrame(index=sub_df.index)

    if px.empty:
        return pd.DataFrame(index=sub_df.index)

    # Gérer MultiIndex ou simple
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
            feats.append({
                "mom_63":  np.nan,
                "mom_126": np.nan,
                "mom_252": np.nan,
                "vol_63":  np.nan,
                "dd_252":  np.nan,
            })
            continue

        h_63  = hist.iloc[-63:]
        h_126 = hist.iloc[-126:]
        h_252 = hist.iloc[-252:]

        mom_63  = h_63["close"].iloc[-1]  / h_63["close"].iloc[0]
        mom_126 = h_126["close"].iloc[-1] / h_126["close"].iloc[0]
        mom_252 = h_252["close"].iloc[-1] / h_252["close"].iloc[0]

        vol_63 = h_63["ret"].std()

        running_max = h_252["close"].cummax()
        drawdowns = h_252["close"] / running_max - 1
        dd_252 = drawdowns.min()

        feats.append({
            "mom_63":  mom_63,
            "mom_126": mom_126,
            "mom_252": mom_252,
            "vol_63":  vol_63,
            "dd_252":  dd_252,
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
# 5. Autres features numériques simples (fondas proxy + texte)
# -----------------------------------------------------

print("Création des autres features numériques (proxy fonda + texte)...")

# Longueur du texte et nombre de mots sur Item 7
df["len_item7"]  = df["item_7"].str.len()
df["n_words_7"]  = df["item_7"].str.split().str.len()

# Taille (proxy fonda) : log(mkt_cap)
df["log_mkt_cap"] = np.log(df["mkt_cap"].where(df["mkt_cap"] > 0))

# Drapeau Covid
df["covid_flag"] = df["year"].between(2020, 2021).astype(int)

# Comptage de mots "positifs"/"risque" dans Item 7
risk_words = ["risk", "uncertain", "uncertainty", "volatility", "downturn", "adverse", "decline"]
pos_words  = ["growth", "opportunity", "strong", "improve", "increase", "expansion", "record"]

def count_words(text, vocab):
    t = text.lower()
    return sum(t.count(w) for w in vocab)

df["risk_count"] = df["item_7"].apply(lambda t: count_words(t, risk_words))
df["pos_count"]  = df["item_7"].apply(lambda t: count_words(t, pos_words))
df["risk_ratio"] = df["risk_count"] / (df["n_words_7"] + 1)
df["pos_ratio"]  = df["pos_count"]  / (df["n_words_7"] + 1)

num_cols = [
    "log_mkt_cap",
    "len_item7",
    "n_words_7",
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
y     = df["y"].values


# -----------------------------------------------------
# 6. Split temporel + filtrage sur les extrêmes (top/bottom 30 %)
# -----------------------------------------------------

train_mask = df["year"] <= (TEST_START_YEAR - 1)
test_mask  = df["year"] >= TEST_START_YEAR

# Seuils d'extrêmes calculés sur le TRAIN uniquement (plus propre)
q_low, q_high = df.loc[train_mask, "excess_252"].quantile([EXTREME_Q, 1 - EXTREME_Q])
extreme_mask = (df["excess_252"] <= q_low) | (df["excess_252"] >= q_high)

train_mask_ext = train_mask & extreme_mask
test_mask_ext  = test_mask  & extreme_mask

train_df = df[train_mask_ext].copy()
test_df  = df[test_mask_ext].copy()

X_num_train = X_num[train_mask_ext].values
X_num_test  = X_num[test_mask_ext].values

y_train = y[train_mask_ext]
y_test  = y[test_mask_ext]

print(f"Train extrêmes : {len(train_df)}, Test extrêmes : {len(test_df)}")
print("Répartition des labels sur le TEST (extrêmes) :")
print(pd.Series(y_test).value_counts(normalize=True))


# -----------------------------------------------------
# 7. Embeddings par paragraphes d'Item 7
# -----------------------------------------------------

print("Chargement du modèle d'embeddings (MiniLM)...")
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
emb_dim  = embedder.get_sentence_embedding_dimension()

def encode_item7_paragraphs(texts, max_first=5, max_last=5):
    """
    Pour chaque texte d'Item 7, on :
      - le découpe en paragraphes (\n\n),
      - prend jusqu'à max_first premiers + max_last derniers,
      - encode chaque paragraphe,
      - construit un vecteur = [mean_pool, max_pool, first_paragraph].
    Retourne un array (n_docs, 3 * emb_dim)
    """
    all_vecs = []

    for t in texts:
        if t is None or len(t.strip()) == 0:
            all_vecs.append(np.zeros(3 * emb_dim, dtype=np.float32))
            continue

        # Split en paragraphes
        paras = [p.strip() for p in t.split("\n\n") if len(p.strip()) > 0]
        if len(paras) == 0:
            all_vecs.append(np.zeros(3 * emb_dim, dtype=np.float32))
            continue

        # Sélection des paragraphes : début + fin
        selected = []
        # Début
        selected.extend(paras[:max_first])
        # Fin
        if len(paras) > max_first:
            selected.extend(paras[-max_last:])

        # Encodage des paragraphes sélectionnés
        emb_paras = embedder.encode(
            selected,
            batch_size=8,
            show_progress_bar=False,
        )
        emb_paras = np.asarray(emb_paras, dtype=np.float32)

        # Agrégations
        emb_mean  = emb_paras.mean(axis=0)
        emb_max   = emb_paras.max(axis=0)
        emb_first = emb_paras[0]

        vec = np.concatenate([emb_mean, emb_max, emb_first], axis=0)
        all_vecs.append(vec)

    return np.vstack(all_vecs)


print("Encodage Item 7 (paragraphes) pour le train...")
emb_train = encode_item7_paragraphs(train_df["item_7"].tolist())

print("Encodage Item 7 (paragraphes) pour le test...")
emb_test  = encode_item7_paragraphs(test_df["item_7"].tolist())


# -----------------------------------------------------
# 8. Standardisation des features numériques + concat
# -----------------------------------------------------

scaler = StandardScaler()
X_num_train_scaled = scaler.fit_transform(X_num_train)
X_num_test_scaled  = scaler.transform(X_num_test)

X_train_all = np.hstack([emb_train, X_num_train_scaled])
X_test_all  = np.hstack([emb_test,  X_num_test_scaled])

print("Dimensions X_train_all :", X_train_all.shape)
print("Dimensions X_test_all  :", X_test_all.shape)


# -----------------------------------------------------
# 9. Modèle LogReg (baseline avancée)
# -----------------------------------------------------

print("\nEntraînement LogReg (texte Item 7 par paragraphes + prix + num)...")
lr = LogisticRegression(max_iter=1000, n_jobs=-1)
lr.fit(X_train_all, y_train)

y_proba_lr = lr.predict_proba(X_test_all)[:, 1]
y_pred_lr  = lr.predict(X_test_all)

print("\n=== LogReg (texte + prix + fonda, extrêmes, parag Item7) ===")
print("AUC (test) :", roc_auc_score(y_test, y_proba_lr))
print(classification_report(y_test, y_pred_lr))


# -----------------------------------------------------
# 10. Modèle XGBoost (non linéaire, même features)
# -----------------------------------------------------

print("Entraînement XGBoost (texte + prix + fonda, extrêmes, parag Item7)...")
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

print("\n=== XGBoost (texte + prix + fonda, extrêmes, parag Item7) ===")
print("AUC (test) :", roc_auc_score(y_test, y_proba_xgb))
print(classification_report(y_test, y_pred_xgb))


# -----------------------------------------------------
# 11. Analyse portefeuille XGBoost (top 20 % des scores)
# -----------------------------------------------------

test_df = test_df.reset_index(drop=True)
test_df["y_proba_xgb"] = y_proba_xgb

# On tronque les extreme returns pour éviter que quelques points explosent la moyenne
test_df["excess_252_clipped"] = test_df["excess_252"].clip(0.2, 5.0)

q = test_df["y_proba_xgb"].quantile(1 - TOP_K_FRACTION)
top  = test_df[test_df["y_proba_xgb"] >= q]
rest = test_df[test_df["y_proba_xgb"] < q]

print("\n=== Portefeuille XGBoost (top 20% vs reste, extrêmes, parag Item7) ===")
print(f"Nb obs test : {len(test_df)}, TOP : {len(top)}, RESTE : {len(rest)}")
print("Perf moyenne 1 an vs S&P (excess_252_clipped):")
print(" - TOP  :", top["excess_252_clipped"].mean())
print(" - RESTE:", rest["excess_252_clipped"].mean())
print(" - TOUT :", test_df["excess_252_clipped"].mean())
