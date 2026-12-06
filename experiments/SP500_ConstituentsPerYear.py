from datasets import load_dataset
import pandas as pd

# 1) Charger le dataset Hugging Face
#    -> split "train" directement pour avoir un Dataset (et pas un dict de splits)
ds = load_dataset("kurry/sp500_constituents_10q", split="train")

# 2) Conversion en DataFrame pandas (uniquement ce dont on a besoin)
df = ds.to_pandas()[["year", "symbol"]].copy()

# 3) Nettoyage / normalisation
#    - year en int
#    - renommer symbol -> ticker pour rester cohérent avec tes fichiers PleIAs
df["year"] = df["year"].astype(int)
df = df.rename(columns={"symbol": "ticker"})

# 4) Filtrer sur la plage d’années qui t’intéresse (par ex. 2000–2024)
START_YEAR = 2000
END_YEAR = 2024
df = df[(df["year"] >= START_YEAR) & (df["year"] <= END_YEAR)].copy()

# 5) Univers S&P500 par année = union des tickers observés dans l’année
#    -> on ne garde qu’une ligne par (year, ticker)
df_uni = (
    df.drop_duplicates(subset=["year", "ticker"])
      .sort_values(["year", "ticker"])
      .reset_index(drop=True)
)

# (optionnel) Ajouter une colonne indicatrice pour plus de clarté
df_uni["sp500_member"] = 1

# 6) Vérifier qu’on est bien autour de ~500 constituants / année
counts = df_uni.groupby("year")["ticker"].nunique()
print("Nb de constituants S&P500 par année :")
print(counts)

# 7) Sauvegarde du CSV pour ton pipeline PleIAs
output_path = "sp500_constituents_by_year.csv"
df_uni.to_csv(output_path, index=False)

print(f"\nFichier écrit : {output_path}")
print(df_uni.head(10))
