import numpy as np
import pandas as pd
import yfinance as yf
import warnings

from datasets import load_dataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from pandas_datareader import data as web
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

from datetime import datetime
from pandas.tseries.offsets import MonthEnd

# -----------------------------------------------------
# 0. Configs générales
# -----------------------------------------------------

PRICE_START = "2010-01-01"

# Valeurs par défaut (seront overridées par le grid search ensuite)
EXTREME_FRAC_DEFAULT = 0.30
TOP_K_FRACTION_DEFAULT = 0.20

warnings.filterwarnings("ignore", category=FutureWarning, module="yfinance")


# -----------------------------------------------------
# 1. Charger le dataset HF + mapping CIK -> Ticker
# -----------------------------------------------------

print("Chargement du dataset SP500-EDGAR-10K...")
ds = load_dataset("jlohding/sp500-edgar-10k", split="train")

def add_texts_and_year(row):
    """
    Concatène Item 1 + 1A + 7 en full_text, et ajoute l'année.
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

# On garde uniquement les filings avec texte "suffisant" + 252_day_return non nul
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
# 2. S&P 500 : fwd 1 an (252j)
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
df = pd.merge_asof(
    df,
    spx[["date", "spx_fwd_252"]],
    on="date",
    direction="backward"
)
print("Nb de filings après merge SPX :", len(df))


# -----------------------------------------------------
# 3. Features de prix AVANT le filing (momentum, vol, drawdown)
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

    # Récupération du 'close' (Adj Close si dispo, sinon Close)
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
# 4. Features MACRO : VIX, slope 10Y-2Y, facteurs Fama-French
# -----------------------------------------------------

print("Ajout des features macro (VIX, courbe de taux, Fama-French)...")

macro_start = PRICE_START
macro_end = (df["date"].max() + pd.Timedelta(days=7)).strftime("%Y-%m-%d")

# 4.1 VIX
print("Téléchargement du VIX (^VIX)...")
vix_raw = yf.download("^VIX", start=macro_start, end=macro_end, auto_adjust=False, progress=False)

if isinstance(vix_raw.columns, pd.MultiIndex):
    level0 = vix_raw.columns.get_level_values(0)
    if "Adj Close" in level0:
        vix_close = vix_raw["Adj Close"]["^VIX"]
    else:
        vix_close = vix_raw["Close"]["^VIX"]
else:
    if "Adj Close" in vix_raw.columns:
        vix_close = vix_raw["Adj Close"]
    else:
        vix_close = vix_raw["Close"]

vix_df = vix_close.to_frame("vix_close")
vix_df["vix_63d_ma"] = vix_df["vix_close"].rolling(63).mean()
vix_df["vix_63d_vol"] = vix_df["vix_close"].pct_change().rolling(63).std()
vix_df = vix_df.dropna(how="all").reset_index().rename(columns={"Date": "date"})
vix_df["date"] = pd.to_datetime(vix_df["date"])

df = df.sort_values("date")
vix_df = vix_df.sort_values("date")
df = pd.merge_asof(
    df,
    vix_df[["date", "vix_close", "vix_63d_ma", "vix_63d_vol"]],
    on="date",
    direction="backward"
)

# 4.2 Courbe de taux 10Y-2Y (FRED : DGS10, DGS2)
print("Téléchargement des taux US 2Y et 10Y (FRED)...")
try:
    rates_2y = web.DataReader("DGS2", "fred", macro_start, macro_end)
    rates_10y = web.DataReader("DGS10", "fred", macro_start, macro_end)
    yc = pd.concat([rates_2y, rates_10y], axis=1)
    yc.columns = ["yield_2y", "yield_10y"]
    yc["slope_2y10y"] = yc["yield_10y"] - yc["yield_2y"]
    yc = yc.ffill().reset_index().rename(columns={"DATE": "date"})
    yc["date"] = pd.to_datetime(yc["date"])
    yc = yc.sort_values("date")

    df = pd.merge_asof(
        df.sort_values("date"),
        yc[["date", "yield_2y", "yield_10y", "slope_2y10y"]],
        on="date",
        direction="backward"
    )
except Exception as e:
    print("⚠️ Erreur FRED (taux) :", e)
    df["yield_2y"] = np.nan
    df["yield_10y"] = np.nan
    df["slope_2y10y"] = np.nan

# 4.3 Facteurs Fama-French 5F + RF
print("Téléchargement des facteurs Fama-French 5F (pandas_datareader famafrench)...")
try:
    ff_dict = web.DataReader("F-F_Research_Data_5_Factors_2x3", "famafrench", start=PRICE_START)
    ff = ff_dict[0].copy()
    # index = périodes mensuelles -> on les convertit en fin de mois
    ff.index = ff.index.to_timestamp(how="end")
    # % -> décimales
    ff = ff / 100.0
    ff = ff.reset_index().rename(columns={"index": "date"})
    ff["date"] = pd.to_datetime(ff["date"])
    ff = ff.sort_values("date")

    # Colonnes : Mkt-RF, SMB, HML, RMW, CMA, RF
    ff_cols = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"]
    ff = ff[["date"] + ff_cols]

    df = pd.merge_asof(
        df.sort_values("date"),
        ff,
        on="date",
        direction="backward"
    )

    # Renommer pour plus de clarté
    df = df.rename(columns={
        "Mkt-RF": "ff_mktrf",
        "SMB": "ff_smb",
        "HML": "ff_hml",
        "RMW": "ff_rmw",
        "CMA": "ff_cma",
        "RF": "ff_rf",
    })

except Exception as e:
    print("⚠️ Erreur téléchargement Fama-French :", e)
    for col in ["ff_mktrf", "ff_smb", "ff_hml", "ff_rmw", "ff_cma", "ff_rf"]:
        df[col] = np.nan

print("Exemple de lignes avec features macro :")
print(df[["date", "vix_close", "slope_2y10y", "ff_mktrf", "ff_smb"]].head())


# -----------------------------------------------------
# 5. Label : excess_252 + log + z-score par année
# -----------------------------------------------------

print("Création du label excess_252 + transformations (log, z-score année)...")

# excess_252 brut
df["excess_252"] = df["252_day_return"] / df["spx_fwd_252"]
df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["excess_252"])

# version log (avec clipping pour éviter outliers extrêmes)
df["excess_252_log"] = np.log(df["excess_252"].clip(1e-3, 10))

# z-score par année (on retire le niveau macro)
df["excess_252_year_z"] = df.groupby("year")["excess_252_log"].transform(
    lambda x: (x - x.mean()) / (x.std() + 1e-8)
)

# version clipped pour les perfs de portefeuille (en ratio vs S&P)
df["excess_252_clipped"] = df["excess_252"].clip(0.2, 5.0)

print("Exemple de stats sur le label z-score par année :")
print(df.groupby("year")["excess_252_year_z"].agg(["mean", "std"]).head())


# -----------------------------------------------------
# 6. Features TEXTE : TF-IDF + SVD sur full_text
# -----------------------------------------------------

print("Création des features texte (TF-IDF + SVD)...")

# On utilise full_text (Item 1 + 1A + 7). On pourrait aussi restreindre à 1A+7 si tu veux.
text_corpus = df["full_text"].fillna("")

# TF-IDF (simple, anglais ; pour un truc plus propre il faudrait gérer la langue / stopwords de manière plus fine)
tfidf = TfidfVectorizer(
    max_features=2000,      # limite le vocabulaire
    stop_words="english",   # 10-K US
    min_df=5                # ignore mots ultra rares
)
X_tfidf = tfidf.fit_transform(text_corpus)

# Réduction de dimension pour ne pas exploser la taille du modèle
n_components_text = 50
svd = TruncatedSVD(n_components=n_components_text, random_state=0)
X_text = svd.fit_transform(X_tfidf)

text_cols = [f"text_svd_{i+1}" for i in range(n_components_text)]
text_df = pd.DataFrame(X_text, index=df.index, columns=text_cols)

df = pd.concat([df, text_df], axis=1)

print(f"Features texte ajoutées : {len(text_cols)} dimensions")
print("Exemple de colonnes texte :", text_cols[:5])


# -----------------------------------------------------
# 7. Features numériques combinant 10-K simple + prix + macro + texte
# -----------------------------------------------------

print("Création des autres features numériques...")

df["log_mkt_cap"] = np.log(df["mkt_cap"].where(df["mkt_cap"] > 0))
df["covid_flag"] = (df["year"] >= 2020).astype(int)  # flag Covid/post-Covid

# Colonnes de base (entreprise + price features)
base_cols = [
    "log_mkt_cap",
    "sic",
    "covid_flag",
    "mom_63",
    "mom_126",
    "mom_252",
    "vol_63",
    "dd_252",
]

# Colonnes macro
macro_cols = [
    "vix_close",
    "vix_63d_ma",
    "vix_63d_vol",
    "yield_2y",
    "yield_10y",
    "slope_2y10y",
    "ff_mktrf",
    "ff_smb",
    "ff_hml",
    "ff_rmw",
    "ff_cma",
    "ff_rf",
]

# Colonnes texte (SVD)
text_feature_cols = text_cols  # déjà définies

num_cols = base_cols + macro_cols + text_feature_cols

X_all_features = df[num_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)

print("Features numériques utilisées (base + macro + texte) :")
print(base_cols)
print("Macro :", macro_cols)
print(f"Texte ({len(text_feature_cols)} dims) : ex. {text_feature_cols[:5]}")
print("Shape X_all_features :", X_all_features.shape)


# -----------------------------------------------------
# 8. Fonction générique : walk-forward 1 an pour un SCÉNARIO
#    avec paramètres EXTREME_FRAC / TOP_K_FRACTION
# -----------------------------------------------------

def run_walk_forward_1y_scenario(
    df,
    X_all,
    train_start,
    test_start,
    test_end,
    scenario_name,
    extreme_frac=EXTREME_FRAC_DEFAULT,
    top_k_fraction=TOP_K_FRACTION_DEFAULT,
    verbose=True,
):
    """
    Walk-forward 1 an pour un scénario donné :
    - train_start : première année incluse en TRAIN (année >= train_start)
    - test_start, test_end : années de TEST incluses
    - Label = extrêmes (top/bottom) de excess_252_year_z (selon extreme_frac)
    - Perf portefeuille = excess_252_clipped
    - top_k_fraction : fraction des extrêmes pour construire le portefeuille TOP
    """
    if verbose:
        print("\n" + "#"*70)
        print(f"WALK-FORWARD 1 AN - SCÉNARIO: {scenario_name}")
        print(f"Train_start={train_start}, Test={test_start}–{test_end}")
        print(f"EXTREME_FRAC={extreme_frac}, TOP_K_FRACTION={top_k_fraction}")
        print("#"*70)

    years = sorted(df["year"].unique())
    if verbose:
        print("Années disponibles dans df :", years)

    results = []

    for test_year in years:
        if test_year < test_start or test_year > test_end:
            continue

        if verbose:
            print("\n" + "="*70)
            print(f"FOLD test_year = {test_year}")
            print("="*70)

        # Train : toutes les années >= train_start et < test_year
        train_mask = (df["year"] >= train_start) & (df["year"] < test_year)
        test_mask  = (df["year"] == test_year)

        train_df_full = df.loc[train_mask].copy()
        test_df_full  = df.loc[test_mask].copy()

        if len(train_df_full) < 200 or len(test_df_full) < 50:
            if verbose:
                print(f"[SKIP] train={len(train_df_full)}, test={len(test_df_full)}")
            continue

        # Filtrage extrêmes sur le label z-score
        q_low_train  = train_df_full["excess_252_year_z"].quantile(extreme_frac)
        q_high_train = train_df_full["excess_252_year_z"].quantile(1 - extreme_frac)

        q_low_test   = test_df_full["excess_252_year_z"].quantile(extreme_frac)
        q_high_test  = test_df_full["excess_252_year_z"].quantile(1 - extreme_frac)

        mask_ext_train = (
            (train_df_full["excess_252_year_z"] <= q_low_train) |
            (train_df_full["excess_252_year_z"] >= q_high_train)
        ).to_numpy()

        mask_ext_test = (
            (test_df_full["excess_252_year_z"] <= q_low_test) |
            (test_df_full["excess_252_year_z"] >= q_high_test)
        ).to_numpy()

        train_df = train_df_full.loc[mask_ext_train].copy()
        test_df  = test_df_full.loc[mask_ext_test].copy()

        if len(train_df) < 100 or len(test_df) < 50:
            if verbose:
                print(f"[SKIP-ext] train_ext={len(train_df)}, test_ext={len(test_df)}")
            continue

        X_train = X_all.loc[train_df.index].values
        X_test  = X_all.loc[test_df.index].values

        # Labels : 1 = top extrêmes, 0 = bottom extrêmes
        train_df["y"] = (train_df["excess_252_year_z"] >= q_high_train).astype(int)
        test_df["y"]  = (test_df["excess_252_year_z"] >= q_high_test).astype(int)

        y_train = train_df["y"].values
        y_test  = test_df["y"].values

        if verbose:
            print(f"Train extrêmes : {len(train_df)}, Test extrêmes : {len(test_df)}")
            print("Répartition des labels sur le TEST (extrêmes) :")
            print(test_df["y"].value_counts(normalize=True).rename("proportion"))

        # Standardisation
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled  = scaler.transform(X_test)

        # LogReg
        lr = LogisticRegression(max_iter=1000, n_jobs=-1)
        lr.fit(X_train_scaled, y_train)
        y_proba_lr = lr.predict_proba(X_test_scaled)[:, 1]
        auc_lr = roc_auc_score(y_test, y_proba_lr)

        # XGBoost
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
        xgb.fit(X_train_scaled, y_train)
        y_proba_xgb = xgb.predict_proba(X_test_scaled)[:, 1]
        y_pred_xgb  = (y_proba_xgb > 0.5).astype(int)
        auc_xgb = roc_auc_score(y_test, y_proba_xgb)

        if verbose:
            print(f"\nAUC LogReg (test {test_year}) : {auc_lr:.4f}")
            print(f"AUC XGBoost (test {test_year}) : {auc_xgb:.4f}")
            print(classification_report(y_test, y_pred_xgb, digits=3))

        # Portefeuille TOP X% dans les extrêmes pour cette année
        test_eval = test_df.copy().reset_index(drop=True)
        test_eval["y_proba_xgb"] = y_proba_xgb

        excess_clip_col = "excess_252_clipped"

        q_top = test_eval["y_proba_xgb"].quantile(1 - top_k_fraction)
        top = test_eval[test_eval["y_proba_xgb"] >= q_top]
        rest = test_eval[test_eval["y_proba_xgb"] < q_top]

        mean_top  = top[excess_clip_col].mean()
        mean_rest = rest[excess_clip_col].mean()
        mean_all  = test_eval[excess_clip_col].mean()
        mean_diff = mean_top - mean_rest

        # t-stat approx
        top_ret  = top[excess_clip_col].values
        rest_ret = rest[excess_clip_col].values
        std_diff = np.sqrt(
            top_ret.var(ddof=1) / len(top_ret) +
            rest_ret.var(ddof=1) / len(rest_ret)
        )
        t_stat = mean_diff / (std_diff + 1e-12)

        if verbose:
            print("\n=== Portefeuille XGBoost (TOP vs reste, extrêmes, année", test_year, ") ===")
            print(f"Nb obs test extrêmes : {len(test_eval)}, TOP : {len(top)}, RESTE : {len(rest)}")
            print("Perf moyenne 1 an vs S&P (excess_252_clipped):")
            print(" - TOP  :", mean_top)
            print(" - RESTE:", mean_rest)
            print(" - TOUT :", mean_all)
            print("Diff TOP-RESTE :", mean_diff)
            print("t-stat approx  :", t_stat)

        results.append({
            "test_year": test_year,
            "n_train_ext": len(train_df),
            "n_test_ext": len(test_df),
            "auc_lr": auc_lr,
            "auc_xgb": auc_xgb,
            "mean_top": mean_top,
            "mean_rest": mean_rest,
            "mean_all": mean_all,
            "mean_diff": mean_diff,
            "t_stat": t_stat,
        })

    if not results:
        if verbose:
            print("\nAucun fold valide pour ce scénario.")
        return None

    res_df = pd.DataFrame(results)

    if verbose:
        print("\n" + "#"*70)
        print(f"RÉSUMÉ GLOBAL WALK-FORWARD 1 AN - {scenario_name}")
        print("#"*70)
        print(res_df[[
            "test_year", "n_train_ext", "n_test_ext",
            "auc_lr", "auc_xgb", "mean_top", "mean_rest", "mean_diff", "t_stat"
        ]])

        print("\nMoyennes globales :")
        print("AUC LogReg moyen :", res_df["auc_lr"].mean())
        print("AUC XGBoost moyen :", res_df["auc_xgb"].mean())
        print("Diff TOP-RESTE   :", res_df["mean_diff"].mean())
        print("t-stat moyen     :", res_df["t_stat"].mean())

    return res_df


# -----------------------------------------------------
# 9. GRID SEARCH EXTREME_FRAC / TOP_K_FRACTION
#    sur le scénario Train>=2010, Test=2014–2020
# -----------------------------------------------------

print("\n" + "#"*70)
print("GRID SEARCH EXTREME_FRAC / TOP_K_FRACTION")
print("Scénario utilisé pour le tuning : Train_start=2010, Test=2014–2020")
print("#"*70)

extreme_frac_values = [0.30, 0.25, 0.20, 0.15]
top_k_fraction_values = [0.30, 0.25, 0.20, 0.15, 0.10]

grid_results_rows = []

for ef in extreme_frac_values:
    for tk in top_k_fraction_values:
        print(f"\n>>> Test combinaison EXTREME_FRAC={ef}, TOP_K_FRACTION={tk}")
        res_df = run_walk_forward_1y_scenario(
            df,
            X_all_features,
            train_start=2010,
            test_start=2014,
            test_end=2020,
            scenario_name=f"Tuning_EXT{ef}_TOP{tk}",
            extreme_frac=ef,
            top_k_fraction=tk,
            verbose=False,   # on ne spam pas les folds pour le tuning
        )

        if (res_df is None) or res_df.empty:
            mean_t = np.nan
            mean_diff = np.nan
        else:
            mean_t = res_df["t_stat"].mean()
            mean_diff = res_df["mean_diff"].mean()

        print(f"   -> t-stat moyen = {mean_t:.3f}, diff TOP-RESTE moyen = {mean_diff:.3f}")

        grid_results_rows.append({
            "extreme_frac": ef,
            "top_k_fraction": tk,
            "mean_t_stat": mean_t,
            "mean_diff": mean_diff,
        })

grid_results = pd.DataFrame(grid_results_rows)
grid_results_sorted = grid_results.sort_values("mean_t_stat", ascending=False)

print("\n" + "#"*70)
print("RÉSULTATS GRID SEARCH (triés par t-stat moyen décroissant)")
print("#"*70)
print(grid_results_sorted)

best_row = grid_results_sorted.iloc[0]
BEST_EXTREME_FRAC = float(best_row["extreme_frac"])
BEST_TOP_K_FRACTION = float(best_row["top_k_fraction"])
BEST_TSTAT = float(best_row["mean_t_stat"])
BEST_DIFF = float(best_row["mean_diff"])

print("\nMeilleure combinaison selon t-stat moyen :")
print(f"  EXTREME_FRAC   = {BEST_EXTREME_FRAC}")
print(f"  TOP_K_FRACTION = {BEST_TOP_K_FRACTION}")
print(f"  t-stat moyen   = {BEST_TSTAT:.3f}")
print(f"  diff moyen     = {BEST_DIFF:.3f}")

print("\n" + "#"*70)
print("Hyperparamètres retenus pour les scénarios détaillés :")
print(f"EXTREME_FRAC   = {BEST_EXTREME_FRAC}")
print(f"TOP_K_FRACTION = {BEST_TOP_K_FRACTION}")
print("#"*70)


# -----------------------------------------------------
# 10. Lancer les 3 scénarios (avec hyperparams optimisés)
# -----------------------------------------------------

all_results = {}

# Scénario 1 : Train >= 2010, Test 2014–2022 (setup principal)
all_results["Train>=2010_Test_2014_2022"] = run_walk_forward_1y_scenario(
    df,
    X_all_features,
    train_start=2010,
    test_start=2014,
    test_end=2022,
    scenario_name="Train>=2010_Test_2014_2022",
    extreme_frac=BEST_EXTREME_FRAC,
    top_k_fraction=BEST_TOP_K_FRACTION,
    verbose=True,
)

# Scénario 2 : Train >= 2012, Test 2014–2022 (train plus récent)
all_results["Train>=2012_Test_2014_2022"] = run_walk_forward_1y_scenario(
    df,
    X_all_features,
    train_start=2012,
    test_start=2014,
    test_end=2022,
    scenario_name="Train>=2012_Test_2014_2022",
    extreme_frac=BEST_EXTREME_FRAC,
    top_k_fraction=BEST_TOP_K_FRACTION,
    verbose=True,
)

# Scénario 3 : Train >= 2014, Test 2016–2022 (train très récent, peu de data)
all_results["Train>=2014_Test_2016_2022"] = run_walk_forward_1y_scenario(
    df,
    X_all_features,
    train_start=2014,
    test_start=2016,
    test_end=2022,
    scenario_name="Train>=2014_Test_2016_2022",
    extreme_frac=BEST_EXTREME_FRAC,
    top_k_fraction=BEST_TOP_K_FRACTION,
    verbose=True,
)

print("\n" + "#"*70)
print("FIN DU SCRIPT - GRID SEARCH + SCÉNARIOS TERMINÉS")
print("#"*70)
