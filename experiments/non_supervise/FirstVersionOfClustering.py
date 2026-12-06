import numpy as np
import pandas as pd
import yfinance as yf
import warnings

from datasets import load_dataset
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# -----------------------------------------------------
# 0. Configs générales
# -----------------------------------------------------

PRICE_START = "2010-01-01"

# On se concentre sur une période "normale" pré-Covid
MIN_YEAR = 2010
MAX_YEAR = 2019

N_CLUSTERS = 4  # nombre de profils / styles d’entreprises
CLIP_EXCESS_LOW = 0.2
CLIP_EXCESS_HIGH = 5.0

warnings.filterwarnings("ignore", category=FutureWarning, module="yfinance")


# -----------------------------------------------------
# 1. Charger le dataset HF + mapping CIK -> Ticker
# -----------------------------------------------------

print("Chargement du dataset SP500-EDGAR-10K...")
ds = load_dataset("jlohding/sp500-edgar-10k", split="train")

def add_texts_and_year(row):
    """
    Concatène Item 1 + 1A + 7 en full_text et ajoute l'année.
    On reste simple côté texte pour la tâche non supervisée.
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

# On garde uniquement la fenêtre temporelle choisie
df = df[(df["year"] >= MIN_YEAR) & (df["year"] <= MAX_YEAR)]
print(f"Filings après filtrage texte + 252_day_return + fenêtre {MIN_YEAR}-{MAX_YEAR} : {len(df)}")

print("Chargement du mapping CIK -> ticker...")

# 1) Lire le CSV brut (doit être dans le même dossier que ce script)
map_df = pd.read_csv("cik_ticker.csv")
print("Colonnes mapping brutes :", map_df.columns.tolist())

# 2) Normaliser les noms de colonnes (minuscule, sans espaces)
map_df.columns = [c.strip().lower() for c in map_df.columns]
df.columns     = [c.strip().lower() for c in df.columns]

print("Colonnes df normalisées      :", df.columns.tolist())
print("Colonnes mapping normalisées :", map_df.columns.tolist())

# 3) Renommer 'symbol' en 'ticker' si nécessaire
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
# 2. S&P 500 pour label d’évaluation (excess return)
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

# future 1-year return relatif à l'index (pour évaluer les clusters ex-post)
df["excess_252"] = df["252_day_return"] / df["spx_fwd_252"]
df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["excess_252"])

print(f"Nb de filings après merge S&P et nettoyage : {len(df)}")


# -----------------------------------------------------
# 3. Features de prix AVANT le filing (momentum, vol, drawdown)
# -----------------------------------------------------

def compute_price_features_for_ticker(ticker, sub_df):
    """
    sub_df : sous-dataframe pour un ticker (colonnes 'date', etc.)
    On renvoie un DF indexé comme sub_df avec des colonnes 
    mom_63, mom_126, mom_252, vol_63, dd_252
    basées uniquement sur les prix AVANT le filing.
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
# 4. Autres features num (proxy "fonda" + texte très simple)
# -----------------------------------------------------

print("Création des autres features numériques (proxy fonda + texte)...")

df["len_text"] = df["full_text"].str.len()
df["n_words"] = df["full_text"].str.split().str.len()
df["log_mkt_cap"] = np.log(df["mkt_cap"].where(df["mkt_cap"] > 0))

# petits lexiques maison (tu peux dire dans le rapport que ce sont des proxys simples)
risk_words = ["risk", "uncertain", "uncertainty", "volatility", "downturn", "adverse", "decline"]
pos_words  = ["growth", "opportunity", "strong", "improve", "increase", "expansion", "record"]

def count_words(text, vocab):
    t = text.lower()
    return sum(t.count(w) for w in vocab)

df["risk_count"] = df["full_text"].apply(lambda t: count_words(t, risk_words))
df["pos_count"]  = df["full_text"].apply(lambda t: count_words(t, pos_words))
df["risk_ratio"] = df["risk_count"] / (df["n_words"] + 1)
df["pos_ratio"]  = df["pos_count"]  / (df["n_words"] + 1)

# Features pour le clustering (non supervisé)
num_cols = [
    "log_mkt_cap",   # taille
    "len_text",      # complexité/longueur disclosure
    "n_words",
    "risk_ratio",    # ton "risque"
    "pos_ratio",     # ton "positif"
    "mom_63",        # momentum court terme
    "mom_126",       # momentum moyen
    "mom_252",       # momentum long terme
    "vol_63",        # risque (volatilité)
    "dd_252",        # drawdown (profil de risque)
]

X = df[num_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).values

# Variable de performance future utilisée uniquement pour diagnostiquer les clusters
future_excess = df["excess_252"].values


# -----------------------------------------------------
# 5. Standardisation, éventuellement PCA, puis clustering KMeans
# -----------------------------------------------------

print("Standardisation des features...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Optionnel : PCA pour réduction de dimension (utile pour visualisation, pas obligatoire)
print("PCA (2 composantes) pour interprétation/visualisation...")
pca = PCA(n_components=2, random_state=0)
X_pca = pca.fit_transform(X_scaled)

print(f"Variance expliquée par les 2 premières composantes PCA : {pca.explained_variance_ratio_.sum():.2%}")

print(f"Lancement du clustering KMeans avec {N_CLUSTERS} clusters...")
kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=0, n_init=20)
cluster_labels = kmeans.fit_predict(X_scaled)

df["cluster"] = cluster_labels

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
)

# -------------------------------------------------------------------
# 1) Recherche du K "optimal" pour KMeans (2 <= K <= 8 par exemple)
# -------------------------------------------------------------------

print("\n######################################################################")
print("RECHERCHE DU K OPTIMAL POUR KMEANS")
print("######################################################################")

def grid_search_kmeans_k(X_scaled, k_min=2, k_max=8, random_state=0):
    results = []

    for k in range(k_min, k_max + 1):
        print(f"\n>>> Test K = {k}")
        kmeans = KMeans(
            n_clusters=k,
            random_state=random_state,
            n_init=20
        )
        labels = kmeans.fit_predict(X_scaled)

        # Inertia (somme des distances au centre du cluster)
        inertia = kmeans.inertia_

        # Silhouette
        sil = silhouette_score(X_scaled, labels)

        # Calinski-Harabasz
        ch = calinski_harabasz_score(X_scaled, labels)

        # Davies-Bouldin
        db = davies_bouldin_score(X_scaled, labels)

        print(f"  Inertia          : {inertia:.0f}")
        print(f"  Silhouette       : {sil:.3f}")
        print(f"  Calinski-Harabasz: {ch:.1f}")
        print(f"  Davies-Bouldin   : {db:.3f}")

        results.append({
            "k": k,
            "inertia": inertia,
            "silhouette": sil,
            "calinski_harabasz": ch,
            "davies_bouldin": db,
        })

    res_df = pd.DataFrame(results)
    print("\n######################################################################")
    print("RÉSULTATS KMEANS (triés par silhouette décroissante)")
    print("######################################################################")
    print(res_df.sort_values("silhouette", ascending=False))

    print("\n######################################################################")
    print("RÉSULTATS KMEANS (triés par Davies-Bouldin croissant)")
    print("######################################################################")
    print(res_df.sort_values("davies_bouldin", ascending=True))

    return res_df

res_k = grid_search_kmeans_k(X_scaled, k_min=2, k_max=8, random_state=0)



# -----------------------------------------------------
# 6. Analyse des clusters : taille, profil moyen, perf boursière
# -----------------------------------------------------

print("\n=== Résumé des clusters (non supervisé) ===")
print("Nombre d'observations par cluster :")
print(df["cluster"].value_counts().sort_index())

# On clippe les excess returns pour éviter les valeurs extrêmes
df["excess_252_clipped"] = df["excess_252"].clip(CLIP_EXCESS_LOW, CLIP_EXCESS_HIGH)

cluster_summary = (
    df.groupby("cluster")
      .agg(
          n_obs=("cluster", "size"),
          mean_excess_252=("excess_252_clipped", "mean"),
          std_excess_252=("excess_252_clipped", "std"),
          mean_log_mkt_cap=("log_mkt_cap", "mean"),
          mean_mom_252=("mom_252", "mean"),
          mean_vol_63=("vol_63", "mean"),
          mean_dd_252=("dd_252", "mean"),
          mean_risk_ratio=("risk_ratio", "mean"),
          mean_pos_ratio=("pos_ratio", "mean"),
      )
)

print("\n=== Profil moyen de chaque cluster (style d'entreprise) ===")
print(cluster_summary)

print("\nInterprétation possible :")
print(" - Cluster avec log_mkt_cap élevé, faible vol_63, drawdown modéré : style 'grande capi défensive / quality'.")
print(" - Cluster avec mom_252 élevé, pos_ratio élevé : style 'growth / momentum optimiste'.")
print(" - Cluster avec risk_ratio élevé, vol_63 et dd_252 très négatifs : style 'profil risqué / en difficulté'.")
print("Tu peux affiner cette interprétation dans ton rapport en regardant les stats ci-dessus.")

print("\nMoyenne globale d'excess_252_clipped sur tout l'échantillon :",
      df["excess_252_clipped"].mean())
print("Cela permet de voir si certains clusters surperforment systématiquement l'univers moyen.")
