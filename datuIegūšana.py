from pathlib import Path
import pandas as pd

xlsx_path = Path("PartikasGrozsDati.xlsx")
raw = pd.read_excel(xlsx_path, sheet_name=0, header=None)
df = raw.iloc[6:, [0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]].copy()

df.columns = [
    "product",
    "protein_g_per_100g",
    "fat_g_per_100g",
    "carb_g_per_100g",
    "energy_kj_per_100g",
    "energy_kcal_per_100g",
    "vitA_mg_per_100g",
    "vitB1_mg_per_100g",
    "vitB2_mg_per_100g",
    "vitPP_mg_per_100g",
    "vitC_mg_per_100g",
    "Ca_mg_per_100g",
    "P_mg_per_100g",
    "Fe_mg_per_100g",
    "price_per_kg",
    "price_per_100g",
]

df = df[df["product"].notna()].copy()
df = df[~df["product"].astype(str).str.strip().str.lower().eq("dienas norma")].copy()
num_cols = df.columns.drop("product")
for c in num_cols:
    df[c] = pd.to_numeric(
        df[c].astype(str).str.replace(",", ".", regex=False).str.strip(),
        errors="coerce",
    )

df = df.dropna(subset=["protein_g_per_100g", "fat_g_per_100g", "carb_g_per_100g", "energy_kcal_per_100g"], how="all")

df = df.reset_index(drop=True)
print(df.shape)
print(df.head(10))
foods = df["product"].tolist()

nutrient_cols = [
    "protein_g_per_100g",
    "fat_g_per_100g",
    "carb_g_per_100g",
    "energy_kcal_per_100g",
    "vitA_mg_per_100g",
    "vitB1_mg_per_100g",
    "vitB2_mg_per_100g",
    "vitPP_mg_per_100g",
    "vitC_mg_per_100g",
    "Ca_mg_per_100g",
    "P_mg_per_100g",
    "Fe_mg_per_100g",
]

A = df[nutrient_cols].to_numpy(dtype=float)  # nutrient matrix (foods x nutrients)
cost = df["price_per_kg"].to_numpy(dtype=float)

df.to_csv("partikas_grozs_clean.csv", index=False)