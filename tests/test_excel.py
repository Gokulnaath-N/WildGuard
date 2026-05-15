import pandas as pd
xl = pd.ExcelFile(r"C:\Users\USER\Animal_motion_zoo_project\Animal_Monitering_System\data\raw\Animal_Kingdom\action_recognition\annotation\AR_metadata.xlsx")
print("Sheets:", xl.sheet_names)
for s in xl.sheet_names:
    df = pd.read_excel(xl, sheet_name=s)
    print(f"\nSheet '{s}': {df.shape}")
    print("Cols:", df.columns.tolist())
    print(df.head(3).to_string())