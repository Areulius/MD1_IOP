from scipy.optimize import linprog
import pandas as pd

PRODUCTCOUNT = 116

df = pd.read_csv("partikas_grozs_clean.csv")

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
    "Fe_mg_per_100g"
]

nutrient_names = [
    "Olbaltumv. (g)", "Tauki (g)", "Ogļhidrāti (g)","Enerģija (kcal)",
    "Vit.A (mg)", "Vit.B1 (mg)", "Vit.B2 (mg)", "Vit.PP (mg)",
    "Vit.C (mg)", "Ca (mg)", "P (mg)", "Fe (mg)"
]

foods = df["product"].tolist()

A = df[nutrient_cols].to_numpy(dtype=float) # nutrient matrix (foods x nutrients)

# Koeficienti mērķa funkcijai (izmaksas)
cost_100g = df["price_per_100g"].to_numpy(dtype=float)

# Nevienādību koeficienti (negatīvi, jo minimizācija)
A_ub = -A.T

# Nevienādību robežvērtības (Minimālās uzturvielu normas)
daily_min = [96, 90, 383, 2400, 1.5, 1.5, 2, 15, 50, 800, 1000, 15]
b_ub = [-x for x in daily_min] # pārtaisam uz negatīviem

# Mainīgo robežas (ne negatīvas vērtības)
bounds = [(0, None)] * PRODUCTCOUNT

# Lineārās programmēšanas problēmas risināšana
result = linprog(cost_100g, A_ub=A_ub, b_ub=b_ub, bounds=bounds)

if result.success:
    print(f"\nOptimālais risinājums atrasts!\n")

    # Tabula ar produktiem, kas ir atrisinājumā
    df_result = pd.DataFrame({
        "Produkts": foods,
        "Daudzums (g)": result.x * 100,
        "Izmaksas (EUR)": result.x * cost_100g,
    })
    df_result = (
        df_result[df_result["Daudzums (g)"] > 0.1]
        .sort_values("Izmaksas (EUR)", ascending=False)
        .reset_index(drop=True)
    )
    print(df_result.to_string(index=False))

    print(f"\nKopējās minimālās dienas izmaksas: {result.fun:.2f} EUR")
    print(f"Kopējais svars: {df_result["Daudzums (g)"].sum():.2f}g")

    # Pārbaudām sasniegto uzturvielu daudzumu
    nutrients_achieved = A.T @ result.x
    print("\nUzturvielu pārbaude:")
    df_nutrients = pd.DataFrame({
        "Uzturviela": nutrient_names,
        "Sasniegts": nutrients_achieved,
        "Minimums": daily_min,
        "Izpildīts": nutrients_achieved + 000.1 >= daily_min, # jāuzliek tolerance, savādāk var būt false
    })
    print(df_nutrients.to_string(index=False))
else:
    print(f"Risinājums nav atrasts: {result.message}")