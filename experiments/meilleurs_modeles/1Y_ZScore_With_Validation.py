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
EXTREME_FRAC = 0.3        # top / bottom 30% des perfs vs S&P
TOP_K_FRACTION = 0.2      # top 20% pour l'analyse portefeuille

warnings.filterwarnings("ignore", category=FutureWarning, module="yfinance")


# -----------------------------------------------------
# 1. Charger le dataset HF + mapping CIK -> Ticker
# -----------------------------------------------------

print("Chargement du dataset SP500-EDGAR-10K...")
ds = load_dataset("jlohding/sp500-edgar-10k", split="train")

def add_texts_and_year(row):
    """
    Concatène Item 1 + 1A + 7 en full_text, et ajoute l'année.
    (Même si on n'utilise pas le texte ici, ça homogénéise les traitements.)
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
# 4. Label : excess_252 + log + z-score par année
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
# 5. Features numériques combinant 10-K simple + prix
# -----------------------------------------------------

print("Création des autres features numériques...")

df["log_mkt_cap"] = np.log(df["mkt_cap"].where(df["mkt_cap"] > 0))
df["covid_flag"] = (df["year"] >= 2020).astype(int)  # flag Covid/post-Covid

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

X_num_all = df[num_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
print("Features numériques utilisées :", num_cols)
print("Shape X_num_all :", X_num_all.shape)


# -----------------------------------------------------
# 6. Fonction générique : walk-forward 1 an pour un SCÉNARIO
# -----------------------------------------------------

def run_walk_forward_1y_scenario(df, X_num, train_start, test_start, test_end, scenario_name):
    """
    Walk-forward 1 an pour un scénario donné :
    - train_start : première année incluse en TRAIN (année >= train_start)
    - test_start, test_end : années de TEST incluses
    - Label = extrêmes (top/bottom) de excess_252_year_z
    - Perf portefeuille = excess_252_clipped

    Ajout : split TRAIN en (train_core, validation) par année :
      - validation = dernière année de train (test_year - 1)
      - train_core = années < (test_year - 1)
      - fallback : split aléatoire 80/20 si validation trop petite.
    """
    print("\n" + "#"*70)
    print(f"WALK-FORWARD 1 AN - SCÉNARIO: {scenario_name}")
    print(f"Train_start={train_start}, Test={test_start}–{test_end}")
    print("#"*70)

    years = sorted(df["year"].unique())
    print("Années disponibles dans df :", years)

    results = []

    for test_year in years:
        if test_year < test_start or test_year > test_end:
            continue

        print("\n" + "="*70)
        print(f"FOLD test_year = {test_year}")
        print("="*70)

        # ------------------------------
        # 1) Séparation temporelle brute
        # ------------------------------
        train_mask = (df["year"] >= train_start) & (df["year"] < test_year)
        test_mask  = (df["year"] == test_year)

        train_df_full = df.loc[train_mask].copy()
        test_df_full  = df.loc[test_mask].copy()

        # ------------------------------
        # 2) Filtre extrêmes sur le label z-score
        # ------------------------------
        q_low_train  = train_df_full["excess_252_year_z"].quantile(EXTREME_FRAC)
        q_high_train = train_df_full["excess_252_year_z"].quantile(1 - EXTREME_FRAC)

        q_low_test   = test_df_full["excess_252_year_z"].quantile(EXTREME_FRAC)
        q_high_test  = test_df_full["excess_252_year_z"].quantile(1 - EXTREME_FRAC)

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
            print(f"[SKIP] train_ext={len(train_df)}, test_ext={len(test_df)}")
            continue

        # ------------------------------
        # 3) Création du label binaire (sur extrêmes)
        # ------------------------------
        train_df["y"] = (train_df["excess_252_year_z"] >= q_high_train).astype(int)
        test_df["y"]  = (test_df["excess_252_year_z"] >= q_high_test).astype(int)

        # ------------------------------
        # 4) Split TRAIN en (train_core, validation)
        #    - validation = dernière année de train (test_year - 1)
        #    - train_core = années plus anciennes
        # ------------------------------
        val_year = test_year - 1
        train_core_mask = (train_df["year"] < val_year)
        val_mask        = (train_df["year"] == val_year)

        train_core_df = train_df.loc[train_core_mask].copy()
        val_df        = train_df.loc[val_mask].copy()

        # Si pas assez de données / une seule classe en validation -> fallback split aléatoire
        if len(train_core_df) < 50 or len(val_df) < 30 or len(val_df["y"].unique()) < 2:
            print(f"[INFO] Fold {test_year}: validation temporelle insuffisante, "
                  f"on bascule sur un split aléatoire 80/20 dans le train.")
            train_core_df, val_df = train_test_split(
                train_df,
                test_size=0.2,
                stratify=train_df["y"],
                random_state=42
            )

        X_train = X_num.loc[train_core_df.index].values
        X_val   = X_num.loc[val_df.index].values
        X_test  = X_num.loc[test_df.index].values

        y_train = train_core_df["y"].values
        y_val   = val_df["y"].values
        y_test  = test_df["y"].values

        print(f"Train extrêmes (core) : {len(train_core_df)}, "
              f"Val extrêmes : {len(val_df)}, Test extrêmes : {len(test_df)}")
        print("Répartition des labels sur le TEST (extrêmes) :")
        print(test_df["y"].value_counts(normalize=True).rename("proportion"))

        # ------------------------------
        # 5) Standardisation (fit sur TRAIN uniquement)
        # ------------------------------
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled   = scaler.transform(X_val)
        X_test_scaled  = scaler.transform(X_test)

        # ------------------------------
        # 6) LogReg : train -> eval val -> eval test
        # ------------------------------
        lr = LogisticRegression(max_iter=1000, n_jobs=-1)
        lr.fit(X_train_scaled, y_train)

        y_proba_val_lr = lr.predict_proba(X_val_scaled)[:, 1]
        y_proba_lr     = lr.predict_proba(X_test_scaled)[:, 1]

        try:
            auc_val_lr = roc_auc_score(y_val, y_proba_val_lr)
        except ValueError:
            auc_val_lr = np.nan
        auc_lr = roc_auc_score(y_test, y_proba_lr)

        # ------------------------------
        # 7) XGBoost : train -> eval val -> eval test
        # ------------------------------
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

        y_proba_val_xgb = xgb.predict_proba(X_val_scaled)[:, 1]
        y_proba_xgb     = xgb.predict_proba(X_test_scaled)[:, 1]
        y_pred_xgb      = (y_proba_xgb > 0.5).astype(int)

        try:
            auc_val_xgb = roc_auc_score(y_val, y_proba_val_xgb)
        except ValueError:
            auc_val_xgb = np.nan
        auc_xgb = roc_auc_score(y_test, y_proba_xgb)

        print(f"\nAUC LogReg VAL (fold {test_year}) : {auc_val_lr:.4f}")
        print(f"AUC XGBoost VAL (fold {test_year}) : {auc_val_xgb:.4f}")
        print(f"AUC LogReg TEST (fold {test_year}) : {auc_lr:.4f}")
        print(f"AUC XGBoost TEST (fold {test_year}) : {auc_xgb:.4f}")
        print(classification_report(y_test, y_pred_xgb, digits=3))

        # ------------------------------
        # 8) Analyse portefeuille (TOP 20% dans les extrêmes, comme avant)
        # ------------------------------
        test_eval = test_df.copy().reset_index(drop=True)
        test_eval["y_proba_xgb"] = y_proba_xgb

        excess_clip_col = "excess_252_clipped"

        q_top = test_eval["y_proba_xgb"].quantile(1 - TOP_K_FRACTION)
        top = test_eval[test_eval["y_proba_xgb"] >= q_top]
        rest = test_eval[test_eval["y_proba_xgb"] < q_top]

        mean_top  = top[excess_clip_col].mean()
        mean_rest = rest[excess_clip_col].mean()
        mean_all  = test_eval[excess_clip_col].mean()
        mean_diff = mean_top - mean_rest

        top_ret  = top[excess_clip_col].values
        rest_ret = rest[excess_clip_col].values
        std_diff = np.sqrt(
            top_ret.var(ddof=1) / len(top_ret) +
            rest_ret.var(ddof=1) / len(rest_ret)
        )
        t_stat = mean_diff / (std_diff + 1e-12)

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
            "n_train_core": len(train_core_df),
            "n_val_ext": len(val_df),
            "n_test_ext": len(test_df),
            "auc_val_lr": auc_val_lr,
            "auc_val_xgb": auc_val_xgb,
            "auc_lr": auc_lr,
            "auc_xgb": auc_xgb,
            "mean_top": mean_top,
            "mean_rest": mean_rest,
            "mean_all": mean_all,
            "mean_diff": mean_diff,
            "t_stat": t_stat,
        })

    print("\n" + "#"*70)
    print(f"RÉSUMÉ GLOBAL WALK-FORWARD 1 AN - {scenario_name}")
    print("#"*70)

    if not results:
        print("Aucun fold valide pour ce scénario.")
        return None

    res_df = pd.DataFrame(results)
    print(res_df[[
        "test_year", "n_train_ext", "n_train_core", "n_val_ext", "n_test_ext",
        "auc_val_lr", "auc_val_xgb", "auc_lr", "auc_xgb",
        "mean_top", "mean_rest", "mean_diff", "t_stat"
    ]])

    print("\nMoyennes globales :")
    print("AUC VAL LogReg moyen  :", res_df["auc_val_lr"].mean())
    print("AUC VAL XGBoost moyen :", res_df["auc_val_xgb"].mean())
    print("AUC TEST LogReg moyen :", res_df["auc_lr"].mean())
    print("AUC TEST XGBoost moyen:", res_df["auc_xgb"].mean())
    print("Diff TOP-RESTE        :", res_df["mean_diff"].mean())
    print("t-stat moyen          :", res_df["t_stat"].mean())

    return res_df



# -----------------------------------------------------
# 7. Lancer les 3 scénarios (mêmes qu'avant mais test étendu jusqu'à 2022)
# -----------------------------------------------------

all_results = {}

# Scénario 1 : Train >= 2010, Test 2014–2022 (setup principal)
all_results["Train>=2010_Test_2014_2022"] = run_walk_forward_1y_scenario(
    df,
    X_num_all,
    train_start=2010,
    test_start=2014,
    test_end=2022,
    scenario_name="Train>=2010_Test_2014_2022",
)

# Scénario 2 : Train >= 2012, Test 2014–2022 (train plus récent)
all_results["Train>=2012_Test_2014_2022"] = run_walk_forward_1y_scenario(
    df,
    X_num_all,
    train_start=2012,
    test_start=2014,
    test_end=2022,
    scenario_name="Train>=2012_Test_2014_2022",
)

# Scénario 3 : Train >= 2014, Test 2016–2022 (train très récent, peu de data)
all_results["Train>=2014_Test_2016_2022"] = run_walk_forward_1y_scenario(
    df,
    X_num_all,
    train_start=2014,
    test_start=2016,
    test_end=2022,
    scenario_name="Train>=2014_Test_2016_2022",
)

print("\n" + "#"*70)
print("FIN DU SCRIPT - TOUS SCÉNARIOS TERMINÉS")
print("#"*70)
