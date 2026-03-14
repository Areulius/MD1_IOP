from scipy.optimize import linprog
import numpy as np
import pandas as pd

PRODUCTCOUNT = 116
VIENIBAS = 100 # pa 100 g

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
daily_min = [96, 90, 383, 2700, 1.5, 1.5, 2, 15, 50, 800, 1000, 15] # vairāk kaloriju
b_ub = [-x for x in daily_min] # pārtaisam uz negatīviem

# Mainīgo robežas (ne negatīvas vērtības) + citi nosacījumi
bounds = [(0, 250 / VIENIBAS)] * PRODUCTCOUNT

product_i = {name: i for i, name in enumerate(foods)} # produkta nosaukums -> index

# Noņemam produktus, kas negaršo
negarsigie = ["Skābēti gurķi", "Skābēti kāposti", "Puravi", "Halva", "Cūkas tauki",
              "Kombinētie tauki", "Liellopu tauki", "Biezpiens (20% tauku)", "Vājpiena biezpiens",
              "Kefīrs", "Rūgušpiens", "Cūkas aknas", "Liellopu aknas", "Smadzenes", "Karpa",
              "Līdaka", "Menca", "Zandarts", "Skābs krējums"]
for p in negarsigie:
    bounds[product_i[p]] = (0, 0)

# funkcija vieglākai nosacījumu grupu pievienošanai
def add_constraint(pList, minAmount):
    global A_ub, b_ub
    row = [0.0] * PRODUCTCOUNT
    for p in pList:
        row[product_i[p]] = -1.0

    A_ub = np.vstack([A_ub, row])
    b_ub = np.append(b_ub, -(minAmount / VIENIBAS))

# piedevu minimālais svars
piedevas_min = 300
piedevas = ["Griķu putraimi", "Grūbas", "Makaroni", "Miežu putraimi", "Rīsi", "Kartupeļi"]
add_constraint(piedevas, piedevas_min)

# svaigu dārzeņu minimālais svars
darzeni_min = 100
darzeni = ["Burkāni", "Svaigi gurķi", "Svaigi kāposti", "Ziedkāposti", "Ķirbji", "Loki",
           "Mārrutki", "Pētersīļi", "Redīsi", "Salāti", "Sīpoli", "Skābenes",
           "Spināti", "Tomāti", "Zaļie zirnīši"]
add_constraint(darzeni, darzeni_min)

# augļu un ogu minimālais svars
augli_min = 100
augli = ["Svaigi āboli", "Žāvēti āboli", "Apelsīni", "Aprikozes", "Žāvētas aprikozes",
         "Avenes", "Brūklenes", "Bumbieri", "Citroni", "Dzērvenes", "Ērkšķogas", "Baltās jāņogas",
         "Sarkanās jāņogas", "Ķirši", "Mandarīni", "Mellenes", "Svaigas plūmes", "Žāvētas plūmes",
         "Upenes", "Svaigas vīnogas", "Dārza zemenes"]
add_constraint(augli, augli_min)

# saldumu / uzkodu minimālais svars
saldumi_min = 50
saldumi = ["Bišu medus", "Cepumi", "Karameles", "Konfektes ar šokolādi", "Marmelāde", "Šokolāde"]
add_constraint(saldumi, saldumi_min)

# Specifiski ierobežojumi
# Nesālīts sviests - 30g
bounds[product_i["Nesālīts sviests"]] = (0, 10 / VIENIBAS)

# Kviešu milti - 100g
bounds[product_i["Kviešu milti"]] = (0, 100 / VIENIBAS)

# Sīpoli - 50g
bounds[product_i["Sīpoli"]] = (0, 50 / VIENIBAS)

# Salds krējums - 150g
bounds[product_i["Salds krējums"]] = (0, 150 / VIENIBAS)

# Svaigi kāposti - 100g
bounds[product_i["Svaigi kāposti"]] = (0, 100 / VIENIBAS)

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