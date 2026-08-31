import pandas as pd

source_file = 'test2.csv'
new_file = 'test_new2.csv'

df = pd.read_csv(source_file)

required_cols = ["SMILES", "Sigma", "Temp_Celsius"]
df_clean = df[required_cols].copy()

df_clean["Temp_Celsius"] = df_clean["Temp_Celsius"] + 273.15
df_clean = df_clean.rename(columns= {"Temp_Celsius": "TempK"})


df_clean.to_csv(new_file, index=False)
