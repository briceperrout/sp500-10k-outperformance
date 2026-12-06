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

# Grilles à tester pour les hyperparamètres
EXTREME_FRAC_GRID = [0.30, 0.25, 0.20, 0.15]            # top/bottom p% des perfs vs S&P
TOP_K_FRACTION_GRID = [0.30, 0.25, 0.20, 0.15, 0.10]    # top p% des scores pour le portefeuille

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

def run_walk_forward_1y_scenario(
    df,
    X_num,
    train_start,
    test_start,
    test_end,
    scenario_name,
    extreme_frac,
    top_k_fraction,
    verbose=True,
):
    """
    Walk-forward 1 an pour un scénario donné :
    - train_start : première année incluse en TRAIN (année >= train_start)
    - test_start, test_end : années de TEST incluses
    - extreme_frac : fraction pour sélectionner les extrêmes (top/bottom)
    - top_k_fraction : fraction pour construire le portefeuille TOP
    - Label = extrêmes (top/bottom) de excess_252_year_z
    - Perf portefeuille = excess_252_clipped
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

        if len(train_df_full) == 0 or len(test_df_full) == 0:
            if verbose:
                print(f"[SKIP] pas de données pour train/test (year={test_year})")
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
                print(f"[SKIP] train_ext={len(train_df)}, test_ext={len(test_df)}")
            continue

        X_train = X_num.loc[train_df.index].values
        X_test  = X_num.loc[test_df.index].values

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

        # Portefeuille TOP k% dans les extrêmes pour cette année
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
# 7. Grid search sur EXTREME_FRAC et TOP_K_FRACTION
#    (sur le scénario principal : Train>=2010, Test 2014–2020)
# -----------------------------------------------------

def grid_search_hyperparams(
    df,
    X_num,
    train_start,
    test_start,
    test_end,
    extreme_frac_grid,
    top_k_grid,
):
    print("\n" + "#"*70)
    print("GRID SEARCH EXTREME_FRAC / TOP_K_FRACTION")
    print(f"Scénario utilisé pour le tuning : Train_start={train_start}, Test={test_start}–{test_end}")
    print("#"*70)

    combos_results = []

    for ef in extreme_frac_grid:
        for tk in top_k_grid:
            print(f"\n>>> Test combinaison EXTREME_FRAC={ef}, TOP_K_FRACTION={tk}")
            res_df = run_walk_forward_1y_scenario(
                df,
                X_num,
                train_start=train_start,
                test_start=test_start,
                test_end=test_end,
                scenario_name=f"Tuning_EF{ef}_TK{tk}",
                extreme_frac=ef,
                top_k_fraction=tk,
                verbose=False,   # silencieux pendant le grid search
            )
            if res_df is None or res_df.empty:
                print("   -> Aucun résultat (folds insuffisants), on ignore cette combinaison.")
                continue

            mean_t = res_df["t_stat"].mean()
            mean_diff = res_df["mean_diff"].mean()

            print(f"   -> t-stat moyen = {mean_t:.3f}, diff TOP-RESTE moyen = {mean_diff:.3f}")

            combos_results.append({
                "extreme_frac": ef,
                "top_k_fraction": tk,
                "mean_t_stat": mean_t,
                "mean_diff": mean_diff,
            })

    if not combos_results:
        print("\nAucune combinaison valide trouvée dans le grid search.")
        return None, None

    grid_df = pd.DataFrame(combos_results)
    grid_df_sorted = grid_df.sort_values(by="mean_t_stat", ascending=False)

    print("\n" + "#"*70)
    print("RÉSULTATS GRID SEARCH (triés par t-stat moyen décroissant)")
    print("#"*70)
    print(grid_df_sorted)

    best_row = grid_df_sorted.iloc[0]
    print(f"\nMeilleure combinaison selon t-stat moyen :")
    print(f"  EXTREME_FRAC   = {best_row['extreme_frac']}")
    print(f"  TOP_K_FRACTION = {best_row['top_k_fraction']}")
    print(f"  t-stat moyen   = {best_row['mean_t_stat']:.3f}")
    print(f"  diff moyen     = {best_row['mean_diff']:.3f}")

    return grid_df_sorted, best_row


# Grid search sur le scénario principal (pré/post Covid inclus)
# Si tu veux tuner seulement sur 2014–2020 (sans 2021–2022),
# change test_end=2020.
grid_df, best_row = grid_search_hyperparams(
    df,
    X_num_all,
    train_start=2010,
    test_start=2014,
    test_end=2020,   # tuning sur 2014–2020 ; mets 2022 si tu veux tout
    extreme_frac_grid=EXTREME_FRAC_GRID,
    top_k_grid=TOP_K_FRACTION_GRID,
)

if best_row is None:
    # Fallback : valeurs par défaut si le grid search n'a rien donné
    best_extreme_frac = 0.30
    best_top_k_fraction = 0.20
    print("\n[WARNING] Grid search sans résultat, on utilise les valeurs par défaut :")
    print(f"EXTREME_FRAC={best_extreme_frac}, TOP_K_FRACTION={best_top_k_fraction}")
else:
    best_extreme_frac = float(best_row["extreme_frac"])
    best_top_k_fraction = float(best_row["top_k_fraction"])

print("\n" + "#"*70)
print(f"Hyperparamètres retenus pour les scénarios détaillés :")
print(f"EXTREME_FRAC   = {best_extreme_frac}")
print(f"TOP_K_FRACTION = {best_top_k_fraction}")
print("#"*70)


# -----------------------------------------------------
# 8. Lancer les 3 scénarios avec les meilleurs hyperparamètres
# -----------------------------------------------------

all_results = {}

# Scénario 1 : Train >= 2010, Test 2014–2020 (setup principal étendu)
all_results["Train>=2010_Test_2014_2020"] = run_walk_forward_1y_scenario(
    df,
    X_num_all,
    train_start=2010,
    test_start=2014,
    test_end=2020,
    scenario_name="Train>=2010_Test_2014_2020",
    extreme_frac=best_extreme_frac,
    top_k_fraction=best_top_k_fraction,
    verbose=True,
)




print("\n" + "#"*70)
print("FIN DU SCRIPT - GRID SEARCH + SCÉNARIOS TERMINÉS")
print("#"*70)
