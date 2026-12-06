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
from sklearn.metrics import r2_score
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor

# -----------------------------------------------------
# 0. Configs générales
# -----------------------------------------------------

PRICE_START = "2010-01-01"
TOP_K_FRACTION = 0.2      # top 20% pour le portefeuille
warnings.filterwarnings("ignore", category=FutureWarning, module="yfinance")

# -----------------------------------------------------
# 1. Modèle de texte : FinBERT (+ helpers embeddings)
# -----------------------------------------------------

model_name = "ProsusAI/finbert"
print(f"Chargement du modèle BERT : {model_name}")
tok = AutoTokenizer.from_pretrained(model_name)
bert = AutoModel.from_pretrained(model_name)
bert.eval()  # mode évaluation


def embed_finbert(sentences, max_length=256):
    """
    Encode une liste de textes avec FinBERT.
    Renvoie un numpy array (n_docs, hidden_dim) basé sur le token [CLS].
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
        cls = out.last_hidden_state[:, 0, :]  # (batch, hidden)

    return cls.cpu().numpy().astype("float32")


def compute_and_cache_embeddings(texts, cache_path, batch_size=16):
    """
    - Si cache_path existe -> on charge simplement le .npy
    - Sinon -> on encode par batch avec FinBERT, on concatène,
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


# -----------------------------------------------------
# 2. Charger le dataset HF + mapping CIK -> Ticker
# -----------------------------------------------------

print("Chargement du dataset HF : jlohding/sp500-edgar-10k ...")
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

print("Chargement du mapping CIK -> ticker (cik_ticker.csv)...")

map_df = pd.read_csv("cik_ticker.csv")
print("Colonnes mapping brutes :", map_df.columns.tolist())

# Normaliser les noms de colonnes
map_df.columns = [c.strip().lower() for c in map_df.columns]
df.columns = [c.strip().lower() for c in df.columns]

print("Colonnes df normalisées      :", df.columns.tolist())
print("Colonnes mapping normalisées :", map_df.columns.tolist())

# Renommer 'symbol' en 'ticker' si besoin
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
# 3. S&P 500 pour label (excess return vs index)
# -----------------------------------------------------

print("Téléchargement du S&P 500 (^GSPC)...")
raw_spx = yf.download("^GSPC", start=PRICE_START, auto_adjust=False, progress=False)

if isinstance(raw_spx.columns, pd.MultiIndex):
    level0 = raw_spx.columns.get_level_values(0)
    if "Adj Close" in level0:
        try:
            px_spx = raw_spx["Adj Close"]["^GSPC"]
        except KeyError:
            px_spx = raw_spx["Adj Close"].iloc[:, 0]
    else:
        try:
            px_spx = raw_spx["Close"]["^GSPC"]
        except KeyError:
            px_spx = raw_spx["Close"].iloc[:, 0]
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

# On filtre pour ne garder que les années < 2020 (pré-Covid)
df = df[df["year"] < 2020].copy()
print("Nb de filings après suppression des années Covid (>= 2020) :", len(df))


# -----------------------------------------------------
# 4. Features de prix AVANT le filing (momentum, vol, drawdown)
# -----------------------------------------------------

def compute_price_features_for_ticker(ticker, sub_df):
    """
    sub_df : sous-dataframe pour un ticker (colonnes 'date', etc.)
    On renvoie un DF indexé comme sub_df avec des colonnes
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

    # Récupérer un prix propre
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
# 5. Autres features num (proxy fonda + texte global)
# -----------------------------------------------------

print("Création des autres features numériques (proxy fonda + texte)...")

df["len_text"] = df["full_text"].str.len()
df["n_words"] = df["full_text"].str.split().str.len()
df["log_mkt_cap"] = np.log(df["mkt_cap"].where(df["mkt_cap"] > 0))

# Covid flag (sera 0 ici, mais on garde la colonne)
df["covid_flag"] = df["year"].between(2020, 2021).astype(int)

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

# Trier par date et reset index pour bien aligner emb_all
df = df.sort_values("date").reset_index(drop=True)
X_num = df[num_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)

# Target de régression : log(excess_252_clipped)
df["excess_252_clipped"] = df["excess_252"].clip(0.2, 5.0)
df["y_reg"] = np.log(df["excess_252_clipped"])

print("Pré-calcul embeddings Item 7 pour tout l'échantillon (FinBERT)...")
all_item7 = df["item_7"].fillna("").tolist()
emb_all = compute_and_cache_embeddings(
    all_item7,
    cache_path="emb_item7_all_finbert.npy",
    batch_size=16,
)
print("Shape emb_all :", emb_all.shape)


# -----------------------------------------------------
# 6. Walk-forward par année (train < test_year, test = test_year)
# -----------------------------------------------------

years = sorted(df["year"].unique())
print("Années disponibles dans df :", years)

fold_results = []

MIN_TRAIN = 400   # seuil minimal d'observations train
MIN_TEST = 80     # seuil minimal d'observations test

for test_year in years:
    # On saute les premières années si train trop petit
    train_mask_full = df["year"] < test_year
    test_mask_full = df["year"] == test_year

    n_train_full = train_mask_full.sum()
    n_test_full = test_mask_full.sum()

    print("\n======================================================================")
    print(f"FOLD YEAR {test_year} : train < {test_year}, test = {test_year}")
    print(f"Train obs : {n_train_full}, Test obs : {n_test_full}")

    if (n_train_full < MIN_TRAIN) or (n_test_full < MIN_TEST):
        print(f"⚠ Fold trop petit (train={n_train_full}, test={n_test_full}), on skip.")
        continue

    train_df_full = df[train_mask_full].copy()
    test_df_full = df[test_mask_full].copy()

    # Features numériques
    X_num_train_full = X_num.loc[train_df_full.index].values
    X_num_test_full = X_num.loc[test_df_full.index].values

    y_train = train_df_full["y_reg"].values
    y_test = test_df_full["y_reg"].values

    # Standardiser les features numériques
    scaler_num = StandardScaler()
    X_num_train_scaled = scaler_num.fit_transform(X_num_train_full)
    X_num_test_scaled = scaler_num.transform(X_num_test_full)

    # Embeddings FinBERT alignés sur df (index)
    emb_train = emb_all[train_df_full.index.to_numpy()]
    emb_test = emb_all[test_df_full.index.to_numpy()]

    print("Dimensions embeddings bruts :", emb_train.shape, emb_test.shape)

    # PCA sur les embeddings pour réduire la dimension
    print("Réduction de dimension des embeddings avec PCA...")
    pca = PCA(n_components=64, random_state=0)
    emb_train_pca = pca.fit_transform(emb_train)
    emb_test_pca = pca.transform(emb_test)

    print("Dimensions après PCA :", emb_train_pca.shape, emb_test_pca.shape)

    # Concat embeddings PCA + num features
    X_train_all = np.hstack([emb_train_pca, X_num_train_scaled])
    X_test_all = np.hstack([emb_test_pca, X_num_test_scaled])

    print("Dimensions X_train_all :", X_train_all.shape)
    print("Dimensions X_test_all  :", X_test_all.shape)

    # -------------------------------------------------
    # 7. Modèle Ridge (régression)
    # -------------------------------------------------
    print("\nEntraînement Ridge (Item7 FinBERT + PCA + num)...")
    ridge = Ridge(alpha=1.0, random_state=0)
    ridge.fit(X_train_all, y_train)

    y_pred_ridge = ridge.predict(X_test_all)
    r2_ridge = r2_score(y_test, y_pred_ridge)
    print(f"Ridge - R² (test, {test_year}) : {r2_ridge:.4f}")

    # -------------------------------------------------
    # 8. Modèle XGBoost Regressor
    # -------------------------------------------------
    print("\nEntraînement XGBoostReg (Item7 FinBERT + PCA + num)...")
    xgb_reg = XGBRegressor(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.6,
        reg_lambda=1.0,
        reg_alpha=0.1,
        objective="reg:squarederror",
        n_jobs=-1,
        random_state=0,
    )
    xgb_reg.fit(X_train_all, y_train)

    y_pred_xgb = xgb_reg.predict(X_test_all)
    r2_xgb = r2_score(y_test, y_pred_xgb)
    print(f"XGBReg - R² (test, {test_year}) : {r2_xgb:.4f}")

    # -------------------------------------------------
    # 9. Analyse portefeuille (ranking sur y_pred_xgb)
    # -------------------------------------------------
    test_df_eval = test_df_full.copy().reset_index(drop=True)
    test_df_eval["y_pred_ridge"] = y_pred_ridge
    test_df_eval["y_pred_xgb"] = y_pred_xgb
    test_df_eval["excess_252_clipped"] = test_df_eval["excess_252"].clip(0.2, 5.0)

    q_top = test_df_eval["y_pred_xgb"].quantile(1 - TOP_K_FRACTION)
    top = test_df_eval[test_df_eval["y_pred_xgb"] >= q_top]
    rest = test_df_eval[test_df_eval["y_pred_xgb"] < q_top]

    top_mean = top["excess_252_clipped"].mean()
    rest_mean = rest["excess_252_clipped"].mean()
    mean_diff = top_mean - rest_mean

    # t-stat approx
    top_ret = top["excess_252_clipped"].values
    rest_ret = rest["excess_252_clipped"].values
    std_diff = np.sqrt(top_ret.var(ddof=1)/len(top_ret) + rest_ret.var(ddof=1)/len(rest_ret))
    t_stat = mean_diff / (std_diff + 1e-12)

    print("\n=== Portefeuille XGBReg (top 20% vs reste) ===")
    print(f"Année test : {test_year}")
    print(f"Nb obs test : {len(test_df_eval)}, TOP : {len(top)}, RESTE : {len(rest)}")
    print("Perf moyenne 1 an vs S&P (excess_252_clipped):")
    print(" - TOP  :", top_mean)
    print(" - RESTE:", rest_mean)
    print(" - DIFF :", mean_diff)
    print("t-stat approx     :", t_stat)

    fold_results.append({
        "test_year": test_year,
        "n_train": n_train_full,
        "n_test": n_test_full,
        "r2_ridge": r2_ridge,
        "r2_xgb": r2_xgb,
        "top_mean_excess": top_mean,
        "rest_mean_excess": rest_mean,
        "mean_diff": mean_diff,
        "t_stat": t_stat,
    })


# -----------------------------------------------------
# 10. Résumé global des folds
# -----------------------------------------------------

if fold_results:
    results_df = pd.DataFrame(fold_results)
    print("\n================ Résultats par année (Ridge + XGBReg) ================\n")
    print(results_df)

    print("\nMoyennes globales sur les folds :")
    print("R² moyen Ridge        :", results_df["r2_ridge"].mean())
    print("R² moyen XGBReg       :", results_df["r2_xgb"].mean())
    print("Diff TOP-RESTE moyen  :", results_df["mean_diff"].mean())
    print("t-stat moyen          :", results_df["t_stat"].mean())
else:
    print("Aucun fold valide.")
