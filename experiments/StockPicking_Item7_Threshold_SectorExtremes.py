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
    classification_report,
    accuracy_score,
)
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

# =====================================================
# 0. CONFIG GLOBALE
# =====================================================

os.environ["TOKENIZERS_PARALLELISM"] = "false"

PRICE_START = "2010-01-01"

# pour la tâche globale "beat_SPX"
TOP_FRACTION_PORTF = 0.10   # top 10% pour la métrique portefeuille (on fera aussi 20%)

# pour la variante sectorielle extrêmes :
EXTREME_FRAC_SECTOR = 0.20  # top/bottom 20% par année & secteur (tu peux essayer 0.15 aussi)

# restriction sectorielle (colonnes GICS Sector du CSV)
# mets None pour ne pas filtrer
ALLOWED_SECTORS = [
    "Information Technology",
    "Health Care",
    "Consumer Discretionary",
    # "Financials",
    # "Industrials",
]

warnings.filterwarnings("ignore", category=FutureWarning, module="yfinance")


# =====================================================
# 1. MODELE TEXTE : FINBERT + HELPERS
# =====================================================

model_name = "ProsusAI/finbert"
print(f"Chargement du modèle BERT : {model_name}")
tok = AutoTokenizer.from_pretrained(model_name)
bert = AutoModel.from_pretrained(model_name)
bert.eval()


def embed_finbert(sentences, max_length=256):
    """
    Encode une liste de textes avec FinBERT.
    Retourne un array (n_docs, hidden_dim) basé sur le token [CLS].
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


def compute_and_cache_embeddings(texts, cache_path, batch_size=16):
    """
    - Si cache_path existe -> on charge simplement le .npy
    - Sinon -> on encode par batches avec FinBERT, on concatène,
      on sauvegarde dans cache_path, et on renvoie la matrice.
    """
    if os.path.exists(cache_path):
        print(f"Chargement des embeddings depuis le cache : {cache_path}")
        return np.load(cache_path)

    print(f"Calcul des embeddings FinBERT et sauvegarde dans {cache_path} ...")
    all_embeds = []

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i + batch_size]
        emb_batch = embed_finbert(batch_texts)
        all_embeds.append(emb_batch)

    embeds = np.vstack(all_embeds)
    np.save(cache_path, embeds)
    print(f"Embeddings sauvegardés : {cache_path}, shape = {embeds.shape}")
    return embeds


# =====================================================
# 2. CHARGEMENT DATASET HF + MAPPING CIK -> TICKER
# =====================================================

print("Chargement du dataset HF : jlohding/sp500-edgar-10k ...")
ds = load_dataset("jlohding/sp500-edgar-10k", split="train")


def add_texts_and_year(row):
    """
    Concatène Item 1 + 1A + 7 en full_text
    et ajoute la colonne 'year'.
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
ds = ds.filter(lambda x: x["full_text"] is not None and len(x["full_text"]) > 200)
df = pd.DataFrame(ds)

df["date"] = pd.to_datetime(df["date"])
df = df.dropna(subset=["252_day_return"])

print(f"Filings après filtrage texte + 252_day_return : {len(df)}")

print("Chargement du mapping CIK -> ticker (cik_ticker.csv)...")
map_df = pd.read_csv("cik_ticker.csv")
print("Colonnes mapping brutes :", map_df.columns.tolist())

# normalisation colonnes
map_df.columns = [c.strip().lower() for c in map_df.columns]
df.columns = [c.strip().lower() for c in df.columns]

print("Colonnes df normalisées      :", df.columns.tolist())
print("Colonnes mapping normalisées :", map_df.columns.tolist())

# renommer 'symbol' en 'ticker' au besoin
if "symbol" in map_df.columns:
    map_df = map_df.rename(columns={"symbol": "ticker"})
print("Colonnes mapping après rename symbol->ticker :", map_df.columns.tolist())

df["cik"] = df["cik"].astype(int)
map_df["cik"] = map_df["cik"].astype(int)

# on garde CIK, ticker et GICS sector
map_df = map_df[["cik", "ticker", "gics sector"]]

df = df.merge(map_df, on="cik", how="inner")
print("Filings après merge avec tickers :", len(df))
print(df[["cik", "ticker", "company", "gics sector"]].head())


# =====================================================
# 3. S&P 500 POUR LABEL (EXCESS RETURN VS INDEX)
# =====================================================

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

# on garde seulement pré-Covid (< 2020)
df = df[df["year"] < 2020].copy()
print("Nb de filings après suppression des années Covid (>= 2020) :", len(df))


# =====================================================
# 4. FEATURES DE PRIX AVANT LE FILING
# =====================================================

def compute_price_features_for_ticker(ticker, sub_df):
    """
    sub_df : sous-dataframe pour un ticker (colonnes 'date', etc.)
    On renvoie un DF indexé comme sub_df avec :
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

    # Récupération du prix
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
                "dd_252": np.nan,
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
print(f"Filings après ajout des features de prix : {len(df)}")


# =====================================================
# 5. AUTRES FEATURES NUM + EMBEDDINGS ITEM 7
# =====================================================

print("Création des autres features numériques (proxy fonda + texte global)...")

df["len_text"] = df["full_text"].str.len()
df["n_words"] = df["full_text"].str.split().str.len()
df["log_mkt_cap"] = np.log(df["mkt_cap"].where(df["mkt_cap"] > 0))
df["covid_flag"] = 0  # tout est pré-Covid ici

risk_words = ["risk", "uncertain", "uncertainty", "volatility", "downturn", "adverse", "decline"]
pos_words = ["growth", "opportunity", "strong", "improve", "increase", "expansion", "record"]


def count_words(text, vocab):
    t = text.lower()
    return sum(t.count(w) for w in vocab)


df["risk_count"] = df["full_text"].apply(lambda t: count_words(t, risk_words))
df["pos_count"] = df["full_text"].apply(lambda t: count_words(t, pos_words))
df["risk_ratio"] = df["risk_count"] / (df["n_words"] + 1)
df["pos_ratio"] = df["pos_count"] / (df["n_words"] + 1)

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

df = df.sort_values("date").reset_index(drop=True)
X_num_raw = df[num_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)

# label principal : battre le S&P sur 1 an
df["excess_252_clipped"] = df["excess_252"].clip(0.2, 5.0)
df["beat_spx"] = (df["excess_252"] > 1.0).astype(int)

print("Pré-calcul embeddings Item 7 pour tout l'échantillon (FinBERT)...")
all_item7 = df["item_7"].fillna("").tolist()
emb_all = compute_and_cache_embeddings(
    all_item7,
    cache_path="emb_item7_all_finbert.npy",
    batch_size=16,
)
print("Shape emb_all :", emb_all.shape)

# PCA globale sur les embeddings
print("Réduction de dimension des embeddings avec PCA (global)...")
pca = PCA(n_components=64, random_state=0)
emb_all_pca = pca.fit_transform(emb_all)
print("Shape emb_all_pca :", emb_all_pca.shape)

# base features = [embeddings_pca, features numériques]
X_base = np.hstack([emb_all_pca, X_num_raw.values])
y_global = df["beat_spx"].values


# =====================================================
# 6. HELPER POUR PORTFOLIO & SEUIL OPTIMAL
# =====================================================

def portfolio_stats(scores, excess, top_fraction=0.10):
    """
    scores : proba ou score de ranking
    excess : vecteur de excess_252_clipped
    top_fraction : fraction (0.1 => top 10%)

    Retourne (mean_top, mean_rest, diff).
    """
    q_top = np.quantile(scores, 1 - top_fraction)
    top_mask = scores >= q_top
    rest_mask = ~top_mask

    mean_top = excess[top_mask].mean()
    mean_rest = excess[rest_mask].mean()
    diff = mean_top - mean_rest
    return mean_top, mean_rest, diff, top_mask.sum(), rest_mask.sum()


def find_best_threshold(y_true, y_proba, metric="accuracy"):
    """
    Balaye un grid de seuils et retourne le seuil qui maximise
    accuracy (par défaut) ou F1.
    """
    best_thr = 0.5
    best_val = -np.inf

    grid = np.linspace(0.3, 0.7, 41)  # tu peux ajuster

    for thr in grid:
        y_pred = (y_proba >= thr).astype(int)
        if metric == "accuracy":
            val = accuracy_score(y_true, y_pred)
        elif metric == "f1":
            from sklearn.metrics import f1_score
            val = f1_score(y_true, y_pred)
        else:
            raise ValueError("metric doit être 'accuracy' ou 'f1'.")

        if val > best_val:
            best_val = val
            best_thr = thr

    return best_thr, best_val


# =====================================================
# 7. MAIN TASK : BEAT S&P (train/valid/test + seuil optimisé)
# =====================================================

print("\n" + "#" * 70)
print("TÂCHE PRINCIPALE : BEAT S&P SUR 1 AN (avec seuil optimisé)")
print("#" * 70)

# on se concentre sur 2012–2019 pour éviter les petits folds
mask_main_years = (df["year"] >= 2012) & (df["year"] <= 2019)
df_main = df[mask_main_years].copy()
X_main = X_base[mask_main_years.values]
y_main = y_global[mask_main_years.values]
excess_main = df_main["excess_252_clipped"].values
years_main = df_main["year"].values

# split temporel : train <=2015, valid 2016, test 2017–2019
train_mask = years_main <= 2015
valid_mask = years_main == 2016
test_mask = (years_main >= 2017) & (years_main <= 2019)

X_train = X_main[train_mask]
y_train = y_main[train_mask]

X_valid = X_main[valid_mask]
y_valid = y_main[valid_mask]

X_test = X_main[test_mask]
y_test = y_main[test_mask]
excess_test = excess_main[test_mask]

print(f"Train size : {len(y_train)}, Valid : {len(y_valid)}, Test : {len(y_test)}")

# standardisation sur X_train
scaler_main = StandardScaler()
X_train_scaled = scaler_main.fit_transform(X_train)
X_valid_scaled = scaler_main.transform(X_valid)
X_test_scaled = scaler_main.transform(X_test)

# ---------- LOGREG ----------
print("\nEntraînement LogReg (Beat S&P, global)...")
lr_main = LogisticRegression(max_iter=1000, n_jobs=-1)
lr_main.fit(X_train_scaled, y_train)

proba_valid_lr = lr_main.predict_proba(X_valid_scaled)[:, 1]
proba_test_lr = lr_main.predict_proba(X_test_scaled)[:, 1]

thr_lr, best_acc_lr = find_best_threshold(y_valid, proba_valid_lr, metric="accuracy")
print(f"Seuil optimal LogReg (validation) : {thr_lr:.3f}, accuracy val = {best_acc_lr:.3f}")

y_pred_test_lr = (proba_test_lr >= thr_lr).astype(int)
auc_test_lr = roc_auc_score(y_test, proba_test_lr)
acc_test_lr = accuracy_score(y_test, y_pred_test_lr)

print("\n=== LogReg (Beat S&P, global, seuil optimisé) ===")
print("AUC (test)      :", auc_test_lr)
print("Accuracy (test) :", acc_test_lr)
print(classification_report(y_test, y_pred_test_lr, digits=3))

# métrique portefeuille (top 10% et 20%)
print("\n--- Portefeuille LogReg (Beat S&P) ---")
for frac in [0.10, 0.20]:
    m_top, m_rest, diff, n_top, n_rest = portfolio_stats(proba_test_lr, excess_test, top_fraction=frac)
    print(f"Top {int(frac*100)}% : n={n_top}, Mean TOP={m_top:.3f}, REST={m_rest:.3f}, DIFF={diff:.3f}")

# ---------- XGBOOST ----------
print("\nEntraînement XGBoost (Beat S&P, global)...")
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
xgb_main.fit(X_train_scaled, y_train)

proba_valid_xgb = xgb_main.predict_proba(X_valid_scaled)[:, 1]
proba_test_xgb = xgb_main.predict_proba(X_test_scaled)[:, 1]

thr_xgb, best_acc_xgb = find_best_threshold(y_valid, proba_valid_xgb, metric="accuracy")
print(f"\nSeuil optimal XGBoost (validation) : {thr_xgb:.3f}, accuracy val = {best_acc_xgb:.3f}")

y_pred_test_xgb = (proba_test_xgb >= thr_xgb).astype(int)
auc_test_xgb = roc_auc_score(y_test, proba_test_xgb)
acc_test_xgb = accuracy_score(y_test, y_pred_test_xgb)

print("\n=== XGBoost (Beat S&P, global, seuil optimisé) ===")
print("AUC (test)      :", auc_test_xgb)
print("Accuracy (test) :", acc_test_xgb)
print(classification_report(y_test, y_pred_test_xgb, digits=3))

print("\n--- Portefeuille XGBoost (Beat S&P) ---")
for frac in [0.10, 0.20]:
    m_top, m_rest, diff, n_top, n_rest = portfolio_stats(proba_test_xgb, excess_test, top_fraction=frac)
    print(f"Top {int(frac*100)}% : n={n_top}, Mean TOP={m_top:.3f}, REST={m_rest:.3f}, DIFF={diff:.3f}")


# =====================================================
# 8. VARIANTE SECTORIELLE EXTRÊMES
# =====================================================

print("\n" + "#" * 70)
print("VARIANTE SECTORIELLE EXTRÊMES : top/bottom 20% par année & secteur")
print("label 1 = top 20%, label 0 = bottom 20%")
print("#" * 70)

df_sec = df_main.copy()  # même fenêtre 2012–2019
df_sec["sec_extreme_label"] = np.nan

# on applique éventuellement la restriction de secteurs dès maintenant
if ALLOWED_SECTORS is not None:
    df_sec = df_sec[df_sec["gics sector"].isin(ALLOWED_SECTORS)].copy()
    print("Secteurs retenus :", sorted(df_sec["gics sector"].unique().tolist()))

# on reconstruit X_base aligné avec df_sec
# (on passe par les index d'origine de df_main)
mask_sec = df_main.index.isin(df_sec.index)
X_sec_all = X_main[mask_sec]
y_dummy = df_sec["beat_spx"].values  # pas utilisé comme label ici
excess_sec_all = df_sec["excess_252_clipped"].values
years_sec = df_sec["year"].values

# label sectoriel extrêmes : par (année, secteur)
for (year, sector), g in df_sec.groupby(["year", "gics sector"]):
    if len(g) < 20:
        continue
    q_low = g["excess_252"].quantile(EXTREME_FRAC_SECTOR)
    q_high = g["excess_252"].quantile(1 - EXTREME_FRAC_SECTOR)

    low_idx = g.index[g["excess_252"] <= q_low]
    high_idx = g.index[g["excess_252"] >= q_high]

    df_sec.loc[low_idx, "sec_extreme_label"] = 0
    df_sec.loc[high_idx, "sec_extreme_label"] = 1

df_sec = df_sec.dropna(subset=["sec_extreme_label"]).copy()
df_sec["sec_extreme_label"] = df_sec["sec_extreme_label"].astype(int)

print("Nb d'observations sectorielles extrêmes (top/bottom) :", len(df_sec))

# on recalcule X_sec_all, etc, pour ne garder que les lignes extrêmes
mask_sec_ext = df_main.index.isin(df_sec.index)
X_sec_ext = X_main[mask_sec_ext]
y_sec_ext = df_sec["sec_extreme_label"].values
excess_sec_ext = df_sec["excess_252_clipped"].values
years_sec_ext = df_sec["year"].values

# split temporel : train <= 2015, valid 2016, test 2017–2019
train_mask_sec = years_sec_ext <= 2015
valid_mask_sec = years_sec_ext == 2016
test_mask_sec = (years_sec_ext >= 2017) & (years_sec_ext <= 2019)

X_train_sec = X_sec_ext[train_mask_sec]
y_train_sec = y_sec_ext[train_mask_sec]

X_valid_sec = X_sec_ext[valid_mask_sec]
y_valid_sec = y_sec_ext[valid_mask_sec]

X_test_sec = X_sec_ext[test_mask_sec]
y_test_sec = y_sec_ext[test_mask_sec]
excess_test_sec = excess_sec_ext[test_mask_sec]

print(f"Train sectoriel extrêmes : {len(y_train_sec)} obs, "
      f"Valid : {len(y_valid_sec)}, Test : {len(y_test_sec)}")

# standardisation
scaler_sec = StandardScaler()
X_train_sec_scaled = scaler_sec.fit_transform(X_train_sec)
X_valid_sec_scaled = scaler_sec.transform(X_valid_sec)
X_test_sec_scaled = scaler_sec.transform(X_test_sec)

# ---------- LOGREG sectoriel ----------
print("\nEntraînement LogReg (sectoriel extrêmes)...")
lr_sec = LogisticRegression(max_iter=1000, n_jobs=-1)
lr_sec.fit(X_train_sec_scaled, y_train_sec)

proba_valid_sec_lr = lr_sec.predict_proba(X_valid_sec_scaled)[:, 1]
proba_test_sec_lr = lr_sec.predict_proba(X_test_sec_scaled)[:, 1]

thr_sec_lr, acc_val_sec_lr = find_best_threshold(y_valid_sec, proba_valid_sec_lr, metric="accuracy")
print(f"Seuil optimal LogReg sectoriel (validation) : {thr_sec_lr:.3f}, accuracy val = {acc_val_sec_lr:.3f}")

y_pred_sec_test_lr = (proba_test_sec_lr >= thr_sec_lr).astype(int)
auc_sec_test_lr = roc_auc_score(y_test_sec, proba_test_sec_lr)
acc_sec_test_lr = accuracy_score(y_test_sec, y_pred_sec_test_lr)

print("\n=== LogReg (Sectoriel extrêmes, seuil optimisé) ===")
print("AUC (test)      :", auc_sec_test_lr)
print("Accuracy (test) :", acc_sec_test_lr)
print(classification_report(y_test_sec, y_pred_sec_test_lr, digits=3))

print("\n--- Portefeuille LogReg (Sectoriel extrêmes) ---")
for frac in [0.10, 0.20]:
    m_top, m_rest, diff, n_top, n_rest = portfolio_stats(proba_test_sec_lr, excess_test_sec, top_fraction=frac)
    print(f"Top {int(frac*100)}% : n={n_top}, Mean TOP={m_top:.3f}, REST={m_rest:.3f}, DIFF={diff:.3f}")

# ---------- XGBOOST sectoriel ----------
print("\nEntraînement XGBoost (sectoriel extrêmes)...")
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
xgb_sec.fit(X_train_sec_scaled, y_train_sec)

proba_valid_sec_xgb = xgb_sec.predict_proba(X_valid_sec_scaled)[:, 1]
proba_test_sec_xgb = xgb_sec.predict_proba(X_test_sec_scaled)[:, 1]

thr_sec_xgb, acc_val_sec_xgb = find_best_threshold(y_valid_sec, proba_valid_sec_xgb, metric="accuracy")
print(f"\nSeuil optimal XGBoost sectoriel (validation) : {thr_sec_xgb:.3f}, accuracy val = {acc_val_sec_xgb:.3f}")

y_pred_sec_test_xgb = (proba_test_sec_xgb >= thr_sec_xgb).astype(int)
auc_sec_test_xgb = roc_auc_score(y_test_sec, proba_test_sec_xgb)
acc_sec_test_xgb = accuracy_score(y_test_sec, y_pred_sec_test_xgb)

print("\n=== XGBoost (Sectoriel extrêmes, seuil optimisé) ===")
print("AUC (test)      :", auc_sec_test_xgb)
print("Accuracy (test) :", acc_sec_test_xgb)
print(classification_report(y_test_sec, y_pred_sec_test_xgb, digits=3))

print("\n--- Portefeuille XGBoost (Sectoriel extrêmes) ---")
for frac in [0.10, 0.20]:
    m_top, m_rest, diff, n_top, n_rest = portfolio_stats(proba_test_sec_xgb, excess_test_sec, top_fraction=frac)
    print(f"Top {int(frac*100)}% : n={n_top}, Mean TOP={m_top:.3f}, REST={m_rest:.3f}, DIFF={diff:.3f}")

print("\nFIN DU SCRIPT.")
