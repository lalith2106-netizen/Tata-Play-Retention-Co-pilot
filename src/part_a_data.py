
import pandas as pd
import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw"
CLEAN_DIR = BASE_DIR / "data" / "clean"
OUTPUT_DIR = BASE_DIR / "outputs"

CLEAN_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

files = ["subscribers", "recharges", "tickets"]

conn = sqlite3.connect(OUTPUT_DIR / "tata_play.db")

for name in files:
    file_path = RAW_DIR / f"{name}.csv"

    df = pd.read_csv(file_path)

    print(f"\nProcessing {name}")
    print("Original rows:", len(df))

    df = df.drop_duplicates()

    for column in df.columns:
        if pd.api.types.is_numeric_dtype(df[column]):
            median_value = df[column].median()
            df[column] = df[column].fillna(
                median_value if pd.notna(median_value) else 0
            )
        else:
            df[column] = df[column].fillna("Unknown")

    df.to_csv(CLEAN_DIR / f"{name}.csv", index=False)

    df.to_sql(name, conn, if_exists="replace", index=False)

    print("Clean rows:", len(df))
    print("Saved successfully!")

print("\nDATABASE VALIDATION")

for name in files:
    result = pd.read_sql(
        f"SELECT COUNT(*) AS total FROM {name}", conn
    )
    print(name, result.iloc[0]["total"])

conn.close()

print("\nPart A completed successfully!")
