import os
import numpy as np
import pandas as pd
import yfinance as yf
import warnings
import torch

from datasets import load_dataset
from transformers import AutoTokenizer, AutoModel

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    classification_report,
)
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

# -------------------------------------------------------------------
# 0. Configs générales
# -------------------------------------------------------------------

PRICE_START = "2010-01-01"

# Pour la VARIANTE sectorielle extrêmes
EXTREME_FRAC_SECTOR = 0.25   # top/bottom 25% par année & secteur

# Pour le portefeuille, si tu veux analyser plus tard
TOP_K_FRACTION = 0.2         # top 20% en score

warnings.filterwarnings("ignore", category=FutureWarning, module="yfinance")

# Si tu veux limiter l’usage CPU par torch:
torch.set_num_threads(4)


# -------------------------------------------------------------------
# 1. Modèle de texte : FinBERT + helpers embeddings
#    -> embeddings Item 7 par paragraphes (first + mean + max)
# -------------------------------------------------------------------

model_name = "ProsusAI/finbert"
print(f"Chargement du modèle BERT : {model_name}")
tok = AutoTokenizer.from_pretrained(model_name)
bert = AutoModel.from_pretrained(model_name)
bert.eval()


def embed_finbert(sentences, max_length=256):
    """
    Encode une liste de textes avec FinBERT.
    Retourne un numpy array (n_docs, hidden_dim) basé sur le token [CLS].
    """
    if len(sentences) == 0:
        return np.zeros((0, bert.config.hidden_size), dtype="float32")

    inputs = tok(
        sentences,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt"
    )

    with torch.no_grad():
        out = bert(**inputs)
        cls = out.last_hidden_state[:, 0, :]  # (batch, hidden_dim)

    return cls.cpu().numpy().astype("float32")


def split_paragraphs(text, max_paras=8):
    """
    Découpe Item 7 en paragraphes.
    - Split simple sur doubles retours à la ligne.
    - Limite à max_paras paragraphes.
    """
    if not isinstance(text, str):
        return [""]

    t = text.replace("\r", "\n")
    paras = [p.strip() for p in t.split("\n\n") if p.strip()]

    if len(paras) == 0:
        paras = [text.strip()]

    return paras[:max_paras]


def compute_item7_doc_embeddings(df, cache_path, max_paras=8, batch_size=8):
    """
    Pour chaque filing, on calcule :
      - emb_first : embedding du 1er paragraphe
      - emb_mean  : moyenne des embeddings de paragraphes
      - emb_max   : max pool des embeddings de paragraphes
    On concatène [first, mean, max] -> vecteur 3*hidden_dim.

    On met tout dans un gros array (n_docs, 3*hidden_dim) et on le sauvegarde.
    """
    if os.path.exists(cache_path):
        print(f"Chargement des embeddings Item7 paragraphes depuis le cache : {cache_path}")
        emb = np.load(cache_path)
        print("Shape emb_paragraphs_all :", emb.shape)
        return emb

    print("Calcul des embeddings Item 7 par paragraphes (FinBERT)...")
    all_embeds = []
    texts = df["item_7"].fillna("").tolist()
    n = len(texts)

    for i, txt in enumerate(texts, start=1):
        paras = split_paragraphs(txt, max_paras=max_paras)

        # encode par batches de paragraphes
        para_embs_list = []
        for j in range(0, len(paras), batch_size):
            batch_paras = paras[j:j + batch_size]
            emb_batch = embed_finbert(batch_paras, max_length=256)
            para_embs_list.append(emb_batch)

        para_embs = np.vstack(para_embs_list)  # (n_paras, hidden_dim)

        emb_first = para_embs[0]
        emb_mean = para_embs.mean(axis=0)
        emb_max = para_embs.max(axis=0)

        agg = np.concatenate([emb_first, emb_mean, emb_max])  # (3*hidden_dim,)
        all_embeds.append(agg)

        if i % 100 == 0:
            print(f"  -> {i}/{n} filings traités")

    emb_all = np.vstack(all_embeds).astype("float32")
    np.save(cache_path, emb_all)
    print(f"Embeddings Item7 paragraphes sauvegardés : {cache_path}, shape = {emb_all.shape}")
    return emb_all


# -------------------------------------------------------------------
# 2. Charger le dataset HF + mapping CIK -> Ticker + Secteur
# -------------------------------------------------------------------

print("Chargement du dataset HF : jlohding/sp500-edgar-10k ...")
ds = load_dataset("jlohding/sp500-edgar-10k", split="train")


def add_year(row):
    row["year"] = pd.to_datetime(row["date"]).year
    return row


ds = ds.map(add_year)

# garder ceux qui ont du texte Item 7 suffisant + 252_day_return non nul
ds = ds.filter(lambda x: x["item_7"] is not None and len(x["item_7"]) > 200 and x["252_day_return"] is not None)
df = pd.DataFrame(ds)

df["date"] = pd.to_datetime(df["date"])

print(f"Filings après filtrage Item7 + 252_day_return : {len(df)}")

print("Chargement du mapping CIK -> ticker (cik_ticker.csv)...")
map_df = pd.read_csv("cik_ticker.csv")
print("Colonnes mapping brutes :", map_df.columns.tolist())

# normaliser les noms de colonnes
map_df.columns = [c.strip().lower() for c in map_df.columns]
df.columns = [c.strip().lower() for c in df.columns]

print("Colonnes df normalisées      :", df.columns.tolist())
print("Colonnes mapping normalisées :", map_df.columns.tolist())

if "symbol" in map_df.columns:
    map_df = map_df.rename(columns={"symbol": "ticker"})

# identifier la colonne secteur
sector_col = None
if "gics sector" in map_df.columns:
    sector_col = "gics sector"
elif "gics_sector" in map_df.columns:
    sector_col = "gics_sector"

cols_map = ["cik", "ticker"]
if sector_col is not None:
    cols_map.append(sector_col)

map_df = map_df[cols_map]

if sector_col is not None:
    map_df = map_df.rename(columns={sector_col: "gics_sector"})
else:
    # fallback si pas de sector -> tu auras une seule "pseudo sector"
    map_df["gics_sector"] = "UNKNOWN"

df["cik"] = df["cik"].astype(int)
map_df["cik"] = map_df["cik"].astype(int)

df = df.merge(map_df, on="cik", how="inner")
print("Filings après merge avec tickers+secteur :", len(df))
print(df[["cik", "ticker", "gics_sector", "company"]].head())


# -------------------------------------------------------------------
# 3. S&P 500 pour label (excess return vs index)
# -------------------------------------------------------------------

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

# On garde pré-Covid : 2010–2019
df = df[df["year"] < 2020].copy()
print("Nb de filings après suppression années Covid (>= 2020) :", len(df))


# -------------------------------------------------------------------
# 4. Features de prix AVANT le filing (momentum, vol, drawdown)
# -------------------------------------------------------------------

def compute_price_features_for_ticker(ticker, sub_df):
    """
    sub_df : lignes pour un ticker (colonnes 'date', etc.)
    Retourne un DF indexé comme sub_df avec colonnes :
      mom_63, mom_126, mom_252, vol_63, dd_252
    """
    start = sub_df["date"].min() - pd.Timedelta(days=400)
    end = sub_df["date"].max() + pd.Timedelta(days=1)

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
            feats.append({
                "mom_63": np.nan,
                "mom_126": np.nan,
                "mom_252": np.nan,
                "vol_63": np.nan,
                "dd_252": np.nan
            })
            continue

        h_63 = hist.iloc[-63:]
        h_126 = hist.iloc[-126:]
        h_252 = hist.iloc[-252:]

        mom_63 = h_63["close"].iloc[-1] / h_63["close"].iloc[0]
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


print("Calcul des features de prix (peut prendre un peu de temps)...")
price_feats_list = []
for ticker, sub in df.groupby("ticker"):
    feats_t = compute_price_features_for_ticker(ticker, sub)
    price_feats_list.append(feats_t)

price_feats = pd.concat(price_feats_list).sort_index()
df = pd.concat([df, price_feats], axis=1)
df = df.dropna(subset=["mom_63", "mom_126", "mom_252", "vol_63", "dd_252"])

print("Filings après ajout des features de prix :", len(df))


# -------------------------------------------------------------------
# 5. Autres features numériques (proxy fonda + texte simple)
# -------------------------------------------------------------------

print("Création des autres features numériques (proxy fonda + texte)...")

df["len_item7"] = df["item_7"].fillna("").str.len()
df["n_words_item7"] = df["item_7"].fillna("").str.split().str.len()
df["log_mkt_cap"] = np.log(df["mkt_cap"].where(df["mkt_cap"] > 0))

# petit dictionnaire de mots "risque" / "positifs" dans Item7
risk_words = ["risk", "uncertain", "uncertainty", "volatility", "downturn", "adverse", "decline"]
pos_words = ["growth", "opportunity", "strong", "improve", "increase", "expansion", "record"]


def count_words(text, vocab):
    t = text.lower()
    return sum(t.count(w) for w in vocab)


df["risk_count"] = df["item_7"].fillna("").apply(lambda t: count_words(t, risk_words))
df["pos_count"] = df["item_7"].fillna("").apply(lambda t: count_words(t, pos_words))
df["risk_ratio"] = df["risk_count"] / (df["n_words_item7"] + 1)
df["pos_ratio"] = df["pos_count"] / (df["n_words_item7"] + 1)

# cible principale : battre le S&P (excess_252 > 1)
df["beat_spx"] = (df["excess_252"] > 1.0).astype(int)

# On clip pour éviter les extrêmes si besoin pour du portefeuille plus tard
df["excess_252_clipped"] = df["excess_252"].clip(0.2, 5.0)

# On trie et on reset index pour aligner avec les embeddings
df = df.sort_values("date").reset_index(drop=True)

num_cols = [
    "log_mkt_cap",
    "len_item7",
    "n_words_item7",
    "sic",
    "risk_ratio",
    "pos_ratio",
    "mom_63",
    "mom_126",
    "mom_252",
    "vol_63",
    "dd_252",
]

X_num_all = df[num_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)


# -------------------------------------------------------------------
# 6. Embeddings Item 7 (paragraphes) pour tout l'échantillon
# -------------------------------------------------------------------

print("Pré-calcul embeddings Item 7 par paragraphes pour tout l'échantillon...")
emb_all = compute_item7_doc_embeddings(
    df,
    cache_path="emb_item7_paragraphs_agg_finbert.npy",
    max_paras=8,
    batch_size=8,
)
print("Shape emb_all (Item7 paragraphs agg) :", emb_all.shape)


# -------------------------------------------------------------------
# 7. Tâche principale : battre le S&P (classification globale)
#    Split temporel : train <= 2016, test 2017–2019
# -------------------------------------------------------------------

print("\n" + "#" * 70)
print("TÂCHE PRINCIPALE : Battre le S&P sur 1 an après le 10-K")
print("Split temporel : train <= 2016, test 2017–2019")
print("#" * 70)

train_mask_main = df["year"] <= 2016
test_mask_main = df["year"].between(2017, 2019)

X_num_train_main = X_num_all[train_mask_main].values
X_num_test_main = X_num_all[test_mask_main].values

emb_train_main_raw = emb_all[train_mask_main.to_numpy()]
emb_test_main_raw = emb_all[test_mask_main.to_numpy()]

y_train_main = df.loc[train_mask_main, "beat_spx"].values
y_test_main = df.loc[test_mask_main, "beat_spx"].values

print(f"Train main : {len(y_train_main)} obs, Test main : {len(y_test_main)} obs")

# PCA sur embeddings (fit sur train)
pca_main = PCA(n_components=64, random_state=0)
emb_train_main_pca = pca_main.fit_transform(emb_train_main_raw)
emb_test_main_pca = pca_main.transform(emb_test_main_raw)

# standardisation des features numériques
scaler_main = StandardScaler()
X_num_train_main_scaled = scaler_main.fit_transform(X_num_train_main)
X_num_test_main_scaled = scaler_main.transform(X_num_test_main)

X_train_main = np.hstack([emb_train_main_pca, X_num_train_main_scaled])
X_test_main = np.hstack([emb_test_main_pca, X_num_test_main_scaled])

print("Dimensions X_train_main :", X_train_main.shape)
print("Dimensions X_test_main  :", X_test_main.shape)

# ---- Logistic Regression ----
print("\nEntraînement LogReg (main task : beat_spx)...")
lr_main = LogisticRegression(max_iter=1000, n_jobs=-1)
lr_main.fit(X_train_main, y_train_main)

y_proba_lr_main = lr_main.predict_proba(X_test_main)[:, 1]
y_pred_lr_main = (y_proba_lr_main > 0.5).astype(int)

auc_lr_main = roc_auc_score(y_test_main, y_proba_lr_main)
acc_lr_main = accuracy_score(y_test_main, y_pred_lr_main)

print("\n=== LogReg (Beat S&P, global) ===")
print("AUC (test)       :", auc_lr_main)
print("Accuracy (test)  :", acc_lr_main)
print(classification_report(y_test_main, y_pred_lr_main, digits=3))

# ---- XGBoost Classifier ----
print("Entraînement XGBoost (main task : beat_spx)...")
xgb_main = XGBClassifier(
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

xgb_main.fit(X_train_main, y_train_main)

y_proba_xgb_main = xgb_main.predict_proba(X_test_main)[:, 1]
y_pred_xgb_main = (y_proba_xgb_main > 0.5).astype(int)

auc_xgb_main = roc_auc_score(y_test_main, y_proba_xgb_main)
acc_xgb_main = accuracy_score(y_test_main, y_pred_xgb_main)

print("\n=== XGBoost (Beat S&P, global) ===")
print("AUC (test)       :", auc_xgb_main)
print("Accuracy (test)  :", acc_xgb_main)
print(classification_report(y_test_main, y_pred_xgb_main, digits=3))


# -------------------------------------------------------------------
# 8. VARIANTE : Sectorielle extrêmes (top/bottom 25% par année & secteur)
#    -> label 1 (top 25%), 0 (bottom 25%)
#    -> split temporel train (<=2016) / test (2017–2019)
# -------------------------------------------------------------------

print("\n" + "#" * 70)
print("VARIANTE SECTORIELLE EXTRÊMES : top/bottom 25% par année & secteur")
print("label 1 = top 25%, label 0 = bottom 25%")
print("#" * 70)

dfs_ext = []
years = sorted(df["year"].unique())
sectors = df["gics_sector"].unique()

for year in years:
    for sec in sectors:
        mask_grp = (df["year"] == year) & (df["gics_sector"] == sec)
        grp = df[mask_grp]

        if len(grp) < 30:
            continue

        q_low = grp["excess_252"].quantile(EXTREME_FRAC_SECTOR)
        q_high = grp["excess_252"].quantile(1 - EXTREME_FRAC_SECTOR)

        low = grp[grp["excess_252"] <= q_low].copy()
        high = grp[grp["excess_252"] >= q_high].copy()

        if len(low) == 0 or len(high) == 0:
            continue

        low["y_sec"] = 0
        high["y_sec"] = 1

        dfs_ext.append(low)
        dfs_ext.append(high)

if len(dfs_ext) == 0:
    print("⚠ Aucun groupe (année, secteur) avec assez d'observations pour les extrêmes.")
else:
    df_sec = pd.concat(dfs_ext)
    df_sec = df_sec.sort_values("date")
    print(f"Nb d'observations sectorielles extrêmes (top/bottom 25%) : {len(df_sec)}")

    # On garde l'index original pour aligner embeddings + X_num
    idx_orig_all_sec = df_sec.index.to_numpy()

    emb_sec_all_raw = emb_all[idx_orig_all_sec]
    X_num_sec_all = X_num_all.loc[idx_orig_all_sec].values
    y_sec_all = df_sec["y_sec"].values

    # Split temporel train <= 2016 / test 2017–2019
    train_mask_sec = df_sec["year"] <= 2016
    test_mask_sec = df_sec["year"].between(2017, 2019)

    X_num_train_sec = X_num_sec_all[train_mask_sec.to_numpy()]
    X_num_test_sec = X_num_sec_all[test_mask_sec.to_numpy()]

    emb_train_sec_raw = emb_sec_all_raw[train_mask_sec.to_numpy()]
    emb_test_sec_raw = emb_sec_all_raw[test_mask_sec.to_numpy()]

    y_train_sec = y_sec_all[train_mask_sec.to_numpy()]
    y_test_sec = y_sec_all[test_mask_sec.to_numpy()]

    print(f"Train sectoriel extrêmes : {len(y_train_sec)} obs, Test : {len(y_test_sec)} obs")

    # PCA sur embeddings (fit sur train sectoriel)
    pca_sec = PCA(n_components=64, random_state=0)
    emb_train_sec_pca = pca_sec.fit_transform(emb_train_sec_raw)
    emb_test_sec_pca = pca_sec.transform(emb_test_sec_raw)

    # standardisation num
    scaler_sec = StandardScaler()
    X_num_train_sec_scaled = scaler_sec.fit_transform(X_num_train_sec)
    X_num_test_sec_scaled = scaler_sec.transform(X_num_test_sec)

    X_train_sec = np.hstack([emb_train_sec_pca, X_num_train_sec_scaled])
    X_test_sec = np.hstack([emb_test_sec_pca, X_num_test_sec_scaled])

    print("Dimensions X_train_sec :", X_train_sec.shape)
    print("Dimensions X_test_sec  :", X_test_sec.shape)

    # ---- Logistic Regression (sectoriel extrêmes) ----
    print("\nEntraînement LogReg (sectoriel extrêmes)...")
    lr_sec = LogisticRegression(max_iter=1000, n_jobs=-1)
    lr_sec.fit(X_train_sec, y_train_sec)

    y_proba_lr_sec = lr_sec.predict_proba(X_test_sec)[:, 1]
    y_pred_lr_sec = (y_proba_lr_sec > 0.5).astype(int)

    auc_lr_sec = roc_auc_score(y_test_sec, y_proba_lr_sec)
    acc_lr_sec = accuracy_score(y_test_sec, y_pred_lr_sec)

    print("\n=== LogReg (Sectoriel extrêmes) ===")
    print("AUC (test)       :", auc_lr_sec)
    print("Accuracy (test)  :", acc_lr_sec)
    print(classification_report(y_test_sec, y_pred_lr_sec, digits=3))

    # ---- XGBoost (sectoriel extrêmes) ----
    print("Entraînement XGBoost (sectoriel extrêmes)...")
    xgb_sec = XGBClassifier(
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
    xgb_sec.fit(X_train_sec, y_train_sec)

    y_proba_xgb_sec = xgb_sec.predict_proba(X_test_sec)[:, 1]
    y_pred_xgb_sec = (y_proba_xgb_sec > 0.5).astype(int)

    auc_xgb_sec = roc_auc_score(y_test_sec, y_proba_xgb_sec)
    acc_xgb_sec = accuracy_score(y_test_sec, y_pred_xgb_sec)

    print("\n=== XGBoost (Sectoriel extrêmes) ===")
    print("AUC (test)       :", auc_xgb_sec)
    print("Accuracy (test)  :", acc_xgb_sec)
    print(classification_report(y_test_sec, y_pred_xgb_sec, digits=3))

print("\nScript terminé.")
