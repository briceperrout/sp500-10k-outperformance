#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
from datetime import timedelta

import numpy as np
import pandas as pd
import yfinance as yf
from datasets import load_dataset


# -------------------------------------------------------------------
# 1) Chargement du mapping CIK -> ticker
# -------------------------------------------------------------------
def load_cik_mapping(path: str) -> pd.DataFrame:
    print(f"Chargement du mapping CIK -> ticker depuis {path}...")
    mapping = pd.read_csv(path)

    # Normalisation des noms de colonnes
    mapping = mapping.rename(columns={c: c.lower() for c in mapping.columns})

    if "cik" not in mapping.columns:
        raise ValueError("La colonne 'CIK' manque dans le fichier de mapping.")
    if "symbol" not in mapping.columns:
        raise ValueError("La colonne 'Symbol' manque dans le fichier de mapping.")

    mapping = mapping[["cik", "symbol"]].copy()
    mapping["cik"] = (
        mapping["cik"]
        .astype(str)
        .str.strip()
        .str.lstrip("0")
    )
    mapping["ticker"] = (
        mapping["symbol"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    mapping = mapping[["cik", "ticker"]].dropna().drop_duplicates()
    print(f"  Mapping chargé : {len(mapping)} lignes uniques (CIK, ticker)")
    return mapping


# -------------------------------------------------------------------
# 2) Ajout des features de prix
# -------------------------------------------------------------------
def add_price_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ajoute :
      - date = 30/06 de l'année du filing
      - spx_fwd_252 : S&P 500 fwd return 252 jours
      - 252_day_return : prix(t+252) / prix(t)
      - excess_252 : 252_day_return / spx_fwd_252
      - mom_63, mom_126, mom_252
      - vol_63 (volatilité realized)
      - dd_252 (max drawdown sur 252 jours)

    ⚠ On n'exige PLUS que toutes les features soient non-NaN :
       on ne garde que les lignes où excess_252 n'est pas NaN.
    """
    if df.empty:
        print("  ⚠ df vide dans add_price_features, rien à faire.")
        return df

    df = df.copy()

    # Ici on fixe la date de filing au 30/06 de l'année (à adapter si tu as la vraie date)
    df["date"] = pd.to_datetime(df["year"].astype(str) + "-06-30")

    tickers = sorted(df["ticker"].unique())
    print(f"  Nb de tickers uniques : {len(tickers)}")

    # Fenêtre de prix autour de la période
    start_date = df["date"].min() - timedelta(days=400)
    end_date = df["date"].max() + timedelta(days=400)
    print(
        f"  Téléchargement des prix YFinance pour {len(tickers)} tickers "
        f"entre {start_date.date()} et {end_date.date()}..."
    )

    # Téléchargement des prix des tickers
    try:
        px_all = yf.download(
            tickers,
            start=start_date.strftime("%Y-%m-%d"),
            end=end_date.strftime("%Y-%m-%d"),
            auto_adjust=True,
            progress=False,
        )
    except Exception as e:
        print(f"  ⚠ Erreur YFinance (tickers) : {e}")
        return pd.DataFrame()

    if isinstance(px_all, pd.DataFrame) and "Close" in px_all.columns:
        prices = px_all["Close"]
    else:
        prices = px_all

    # Gestion du cas ticker unique
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=tickers[0])

    prices = prices.sort_index()

    # Téléchargement S&P500
    try:
        spx = yf.download(
            "^GSPC",
            start=start_date.strftime("%Y-%m-%d"),
            end=end_date.strftime("%Y-%m-%d"),
            auto_adjust=True,
            progress=False,
        )["Close"]
    except Exception as e:
        print(f"  ⚠ Erreur YFinance pour ^GSPC : {e}")
        return pd.DataFrame()

    spx = spx.sort_index()

    # Fonctions utilitaires ------------------------------------------
    def forward_return(series, days):
        return series.shift(-days) / series

    def momentum(series, days):
        return series / series.shift(days)

    def rolling_vol(series, days):
        return series.pct_change().rolling(days).std()

    def max_drawdown(series, days):
        roll = series.rolling(days)
        rolling_max = roll.max()
        dd = series / rolling_max - 1.0
        return dd.rolling(days).min()

    # Pré-calcul des features pour chaque ticker ----------------------
    features = {}
    for tkr in tickers:
        if tkr not in prices.columns:
            continue
        s = prices[tkr].dropna()
        if s.empty:
            continue

        f = pd.DataFrame(index=s.index)
        f["price"] = s
        f["ret_252"] = forward_return(s, 252)
        f["mom_63"] = momentum(s, 63)
        f["mom_126"] = momentum(s, 126)
        f["mom_252"] = momentum(s, 252)
        f["vol_63"] = rolling_vol(s, 63)
        f["dd_252"] = max_drawdown(s, 252)

        features[tkr] = f

    spx_fwd_252 = forward_return(spx, 252)

    # Construction des lignes finales --------------------------------
    rows = []

    for _, row in df.iterrows():
        tkr = row["ticker"]
        d = row["date"]

        if tkr not in features:
            continue

        f_tkr = features[tkr]

        # On cherche la date de cotation la plus proche pour le ticker
        if d < f_tkr.index.min() or d > f_tkr.index.max():
            continue
        idx_t = f_tkr.index.get_indexer([d], method="nearest")[0]
        date_t = f_tkr.index[idx_t]

        # Pour le S&P, même principe : date la plus proche
        if d < spx_fwd_252.index.min() or d > spx_fwd_252.index.max():
            continue
        idx_s = spx_fwd_252.index.get_indexer([d], method="nearest")[0]
        date_spx = spx_fwd_252.index[idx_s]

        ft_row = f_tkr.loc[date_t]
        if isinstance(ft_row, pd.DataFrame):
            ft_row = ft_row.iloc[0]

        # Extraction en scalaires
        ret_252_val = ft_row["ret_252"]
        spx_val = spx_fwd_252.loc[date_spx]

        # Conversion en float et filtrage NaN
        try:
            ret_252_val = float(ret_252_val)
        except Exception:
            continue

        try:
            spx_val = float(spx_val)
        except Exception:
            continue

        if np.isnan(ret_252_val) or np.isnan(spx_val) or spx_val == 0.0:
            continue

        row_data = row.to_dict()  # on garde la date "théorique" (30/06)

        # Ajout des features de prix (on autorise les NaN sur les mom/vol/dd)
        def safe_float(x):
            try:
                return float(x)
            except Exception:
                return np.nan

        row_data.update(
            {
                "spx_fwd_252": spx_val,
                "252_day_return": ret_252_val,
                "excess_252": ret_252_val / spx_val,
                "mom_63": safe_float(ft_row["mom_63"]),
                "mom_126": safe_float(ft_row["mom_126"]),
                "mom_252": safe_float(ft_row["mom_252"]),
                "vol_63": safe_float(ft_row["vol_63"]),
                "dd_252": safe_float(ft_row["dd_252"]),
            }
        )

        rows.append(row_data)

    if not rows:
        print("  ⚠ Aucune ligne finale avec features de prix.")
        return pd.DataFrame()

    df_features = pd.DataFrame(rows)

    # On exige seulement excess_252 non-NaN, on laisse les autres features éventuellement NaN
    before = len(df_features)
    df_features = df_features.dropna(subset=["excess_252"])
    after = len(df_features)

    print(
        f"  Filings après ajout des features prix : {after} "
        f"(avant filtrage NaN excess_252 : {before})"
    )

    df_features = df_features.sort_values("date").reset_index(drop=True)
    return df_features


# -------------------------------------------------------------------
# 3) Traitement d'une année
# -------------------------------------------------------------------
def process_year(year: int, mapping: pd.DataFrame,
                 max_filings: int = 5000,
                 min_word_count: int = 1000,
                 out_dir: str = "data_pleias_sec") -> None:
    print("\n" + "=" * 70)
    print(f"ANNÉE {year} =================")
    print("=" * 70)

    os.makedirs(out_dir, exist_ok=True)

    # Chargement streaming du parquet de l'année
    print(
        f"Chargement du dataset PleIAs/SEC, année {year} "
        f"(streaming, max {max_filings} filings)..."
    )
    try:
        ds_stream = load_dataset(
            "PleIAs/SEC",
            data_files={"train": f"{year}.parquet"},
            split="train",
            streaming=True,
        )
    except Exception as e:
        print(f"  ⚠ Impossible de charger l'année {year} : {e}")
        return

    rows = []
    for i, ex in enumerate(ds_stream):
        if i >= max_filings:
            break

        text = ex.get("text") or ""
        wc = ex.get("word_count")
        if wc is None:
            wc = len(str(text).split())

        if (not isinstance(wc, (int, float))) or np.isnan(wc):
            wc = 0

        # Filtre : texte non vide + un minimum de mots
        if not text or wc < min_word_count:
            continue

        rows.append(
            {
                "filename": ex.get("filename"),
                "id": ex.get("id"),
                "year": ex.get("year", year),
                "cik": ex.get("cik"),
                "text": text,
                "word_count": int(wc),
                "character_count": ex.get("character_count"),
            }
        )

    if not rows:
        print(f"  Aucun filing valable pour l'année {year}.")
        return

    df_year = pd.DataFrame(rows)

    print(f"  Nombre brut de filings dans l'échantillon : {len(df_year)}")
    print(f"  Colonnes disponibles : {list(df_year.columns)}")
    print(
        f"  word_count min / max / median : "
        f"{df_year['word_count'].min()} / "
        f"{df_year['word_count'].max()} / "
        f"{df_year['word_count'].median()}"
    )

    # Nettoyage CIK et merge avec le mapping
    df_year["cik"] = (
        df_year["cik"].astype(str).str.strip().str.lstrip("0")
    )

    df_tickers = df_year.merge(mapping, on="cik", how="inner")

    if df_tickers.empty:
        print(f"  Aucun CIK de {year} ne matche le mapping S&P 500.")
        return

    print(
        f"  Filings après merge avec mapping CIK->ticker : "
        f"{len(df_tickers)} (sur {len(df_year)})"
    )
    print(f"  Nb de tickers uniques : {df_tickers['ticker'].nunique()}")

    # Ajout des features de prix
    df_features = add_price_features(df_tickers)

    if df_features.empty:
        print(f"  ⚠ Pas de features prix exploitables pour {year}.")
        return

    # On enlève la colonne 'text' pour alléger le CSV
    if "text" in df_features.columns:
        df_to_save = df_features.drop(columns=["text"])
    else:
        df_to_save = df_features

    out_path = os.path.join(out_dir, f"pleias_sec_features_{year}.csv")
    df_to_save.to_csv(out_path, index=False)
    print(f"  ✅ Sauvegardé : {out_path} ({len(df_to_save)} lignes)")


# -------------------------------------------------------------------
# 4) Main : boucle sur 2000 → 2024
# -------------------------------------------------------------------
if __name__ == "__main__":
    # adapte le chemin si besoin
    cik_mapping_path = "cik_ticker.csv"

    mapping = load_cik_mapping(cik_mapping_path)

    for year in range(2000, 2024 + 1):
        process_year(year, mapping)
