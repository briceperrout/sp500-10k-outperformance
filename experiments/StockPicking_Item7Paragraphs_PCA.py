import numpy as np
import pandas as pd
import yfinance as yf
import warnings



from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.linear_model import LogisticRegression

from xgboost import XGBClassifier



# -----------------------------------------------------
# 0. Configs générales
# -----------------------------------------------------

PRICE_START = "2010-01-01"
TEST_START_YEAR = 2017      # train <= 2019, test >= 2020
TOP_K_FRACTION = 0.4      # top 40% pour l'analyse portefeuille
EXTREME_FRAC = 0.4         # top / bottom 40% des perfs vs S&P

warnings.filterwarnings("ignore", category=FutureWarning, module="yfinance")


# -----------------------------------------------------
# 1. Charger le dataset HF + mapping CIK -> Ticker
# -----------------------------------------------------

print("Chargement du dataset SP500-EDGAR-10K...")
ds = load_dataset("jlohding/sp500-edgar-10k", split="train")

def add_texts_and_year(row):
    """
    Concatène Item 1 + 1A + 7 en full_text,
    garde item_7 brut et ajoute l'année.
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

# garder seulement ceux qui ont du texte suffisamment long + 252_day_return
ds = ds.filter(lambda x: x["full_text"] is not None and len(x["full_text"]) > 200)
df = pd.DataFrame(ds)

df["date"] = pd.to_datetime(df["date"])
df = df.dropna(subset=["252_day_return"])

print(f"Filings après filtrage texte + 252_day_return : {len(df)}")

print("Chargement du mapping CIK -> ticker...")

# 1) Lire le CSV brut (doit être dans le même dossier que ce script)
map_df = pd.read_csv("cik_ticker.csv")
print("Colonnes mapping brutes :", map_df.columns.tolist())

# 2) Normaliser les noms de colonnes (minuscule, sans espaces)
map_df.columns = [c.strip().lower() for c in map_df.columns]
df.columns     = [c.strip().lower() for c in df.columns]

print("Colonnes df normalisées      :", df.columns.tolist())
print("Colonnes mapping normalisées :", map_df.columns.tolist())

# 3) Renommer 'symbol' en 'ticker'
if "symbol" in map_df.columns:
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
# On filtre pour ne garder que les années < 2020 (hors Covid)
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


print("Calcul des features de prix (peut prendre un peu de temps)...")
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
# 4. Autres features num (proxy fonda + texte global)
# -----------------------------------------------------

print("Création des autres features numériques (proxy fonda + texte)...")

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


# -----------------------------------------------------
# 5. Split temporel train/test puis filtrage sur les extrêmes
# -----------------------------------------------------

train_mask = df["year"] <= (TEST_START_YEAR - 1)
test_mask  = df["year"] >= TEST_START_YEAR

train_df_full = df[train_mask].copy()
test_df_full  = df[test_mask].copy()

X_num_train_full = X_num.loc[train_df_full.index].values
X_num_test_full  = X_num.loc[test_df_full.index].values

# Seuils extrêmes sur le TRAIN et le TEST séparément (pas de leakage)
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

# Labels : 1 = top extrêmes, 0 = bottom extrêmes (par split)
train_df["y"] = (train_df["excess_252"] >= q_high_train).astype(int)
test_df["y"]  = (test_df["excess_252"] >= q_high_test).astype(int)

y_train = train_df["y"].values
y_test  = test_df["y"].values

print(f"Train extrêmes : {len(train_df)}, Test extrêmes : {len(test_df)}")
print("Répartition des labels sur le TEST (extrêmes) :")
print(test_df["y"].value_counts(normalize=True).rename("proportion"))


# -----------------------------------------------------
# 6. Embeddings du texte (Item 7 par paragraphes)
# -----------------------------------------------------

def encode_item7_paragraphs(text_list, embedder, min_chars=50,
                            max_head=5, max_tail=5):
    """
    Découpe Item 7 en paragraphes, encode chaque paragraphe,
    puis fait mean + max + first pooling → vecteur 3*dim.
    """
    dim = embedder.get_sentence_embedding_dimension()
    flat_paragraphs = []
    doc_slices = []  # (start, end) indices dans flat_paragraphs

    for t in text_list:
        if t is None or (isinstance(t, float) and pd.isna(t)):
            t = ""
        paras = [p.strip() for p in t.split("\n\n") if len(p.strip()) >= min_chars]

        if len(paras) == 0:
            # Pas de paragraphes → on traitera plus tard avec zéro-vector
            doc_slices.append((len(flat_paragraphs), len(flat_paragraphs)))
            continue

        head = paras[:max_head]
        tail = paras[-max_tail:] if len(paras) > max_head else []
        selected = head + tail

        start = len(flat_paragraphs)
        flat_paragraphs.extend(selected)
        end = len(flat_paragraphs)
        doc_slices.append((start, end))

    if flat_paragraphs:
        par_embs = embedder.encode(
            flat_paragraphs,
            batch_size=16,
            show_progress_bar=True
        )
        par_embs = np.asarray(par_embs)
    else:
        par_embs = np.zeros((0, dim), dtype=np.float32)

    doc_embs = []
    for (start, end) in doc_slices:
        if end <= start:
            # Aucun paragraphe valide
            doc_embs.append(np.zeros(3 * dim, dtype=np.float32))
            continue
        emb_doc = par_embs[start:end]
        mean_vec = emb_doc.mean(axis=0)
        max_vec  = emb_doc.max(axis=0)
        first_vec = emb_doc[0]
        doc_embs.append(np.concatenate([mean_vec, max_vec, first_vec]))

    return np.vstack(doc_embs)


print("Chargement du modèle d'embeddings (MiniLM)...")
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

print("Encodage Item 7 (paragraphes) pour le train...")
emb_train = encode_item7_paragraphs(train_df["item_7"].tolist(), embedder)

print("Encodage Item 7 (paragraphes) pour le test...")
emb_test = encode_item7_paragraphs(test_df["item_7"].tolist(), embedder)

print("Dimensions embeddings bruts :", emb_train.shape, emb_test.shape)


# -----------------------------------------------------
# 7. PCA sur les embeddings pour réduire la dimension
# -----------------------------------------------------

print("Réduction de dimension des embeddings avec PCA...")
pca = PCA(n_components=64, random_state=0)
emb_train_pca = pca.fit_transform(emb_train)
emb_test_pca  = pca.transform(emb_test)

print("Dimensions après PCA :", emb_train_pca.shape, emb_test_pca.shape)

# Standardiser X_num
scaler = StandardScaler()
X_num_train_scaled = scaler.fit_transform(X_num_train)
X_num_test_scaled  = scaler.transform(X_num_test)

# Concat embeddings PCA + num features
X_train_all = np.hstack([emb_train_pca, X_num_train_scaled])
X_test_all  = np.hstack([emb_test_pca,  X_num_test_scaled])

print("Dimensions X_train_all :", X_train_all.shape)
print("Dimensions X_test_all  :", X_test_all.shape)


# -----------------------------------------------------
# 8. Modèle LogReg (baseline avancée)
# -----------------------------------------------------

print("\nEntraînement LogReg (texte Item 7 par paragraphes + PCA + prix + num)...")

lr = LogisticRegression(max_iter=1000, n_jobs=-1)
lr.fit(X_train_all, y_train)

y_proba_lr = lr.predict_proba(X_test_all)[:, 1]
y_pred_lr  = (y_proba_lr > 0.5).astype(int)

print("\n=== LogReg (texte + prix + fonda, extrêmes, parag Item7 + PCA) ===")
print("AUC (test) :", roc_auc_score(y_test, y_proba_lr))
print(classification_report(y_test, y_pred_lr))


# -----------------------------------------------------
# 9. Modèle XGBoost (non linéaire + régularisation)
# -----------------------------------------------------

print("Entraînement XGBoost (texte + prix + fonda, extrêmes, parag Item7 + PCA)...")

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

print("\n=== XGBoost (texte + prix + fonda, extrêmes, parag Item7 + PCA) ===")
print("AUC (test) :", roc_auc_score(y_test, y_proba_xgb))
print(classification_report(y_test, y_pred_xgb))


# -----------------------------------------------------
# 10. Analyse portefeuille sur XGBoost (top 20%)
# -----------------------------------------------------

test_df_eval = test_df.copy().reset_index(drop=True)
test_df_eval["y_proba_xgb"] = y_proba_xgb
test_df_eval["excess_252_clipped"] = test_df_eval["excess_252"].clip(0.2, 5.0)

q_top = test_df_eval["y_proba_xgb"].quantile(1 - TOP_K_FRACTION)
top = test_df_eval[test_df_eval["y_proba_xgb"] >= q_top]
rest = test_df_eval[test_df_eval["y_proba_xgb"] < q_top]

print("\n=== Portefeuille XGBoost (top 20% vs reste, extrêmes, parag Item7 + PCA) ===")
print(f"Nb obs test : {len(test_df_eval)}, TOP : {len(top)}, RESTE : {len(rest)}")
print("Perf moyenne 1 an vs S&P (excess_252_clipped):")
print(" - TOP  :", top["excess_252_clipped"].mean())
print(" - RESTE:", rest["excess_252_clipped"].mean())
print(" - TOUT :", test_df_eval["excess_252_clipped"].mean())
