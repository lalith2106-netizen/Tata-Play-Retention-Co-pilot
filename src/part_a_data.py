import re
import sqlite3
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
CLEAN_DIR = BASE_DIR / "data" / "clean"
DB_PATH = BASE_DIR / "data" / "tataplay.db"

CLEAN_DIR.mkdir(parents=True, exist_ok=True)

def audit_table(name, df):
    print(f"\n===== {name.upper()} AUDIT =====")
    print("Shape:", df.shape)
    print("Exact duplicate rows:", int(df.duplicated().sum()))
    print("Distinct subscriber IDs:",
          df["subscriber_id"].nunique() if "subscriber_id" in df.columns else "N/A")
    audit = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing_count": df.isna().sum(),
        "missing_percent": (df.isna().mean() * 100).round(2)
    })
    print(audit.to_string())

def clean_subscribers(df):
    df = df.drop_duplicates().copy()

    city_col = "city"
    city_map = {
        "bangalore": "Bengaluru", "bengaluru": "Bengaluru",
        "bombay": "Mumbai", "mumbai": "Mumbai",
        "madras": "Chennai", "chennai": "Chennai",
        "calcutta": "Kolkata", "kolkata": "Kolkata",
        "new delhi": "Delhi", "delhi": "Delhi",
        "hyd": "Hyderabad", "hyderabad": "Hyderabad",
        "pune": "Pune"
    }
    if city_col in df.columns:
        df[city_col] = df[city_col].astype("string").str.strip().str.lower()
        df[city_col] = df[city_col].map(city_map).fillna(df[city_col].str.title())

    if "auto_renew" in df.columns:
        renew_map = {
            "yes": "Yes", "y": "Yes", "true": "Yes", "1": "Yes",
            "no": "No", "n": "No", "false": "No", "0": "No"
        }
        values = df["auto_renew"].astype("string").str.strip().str.lower()
        df["auto_renew"] = values.map(renew_map).fillna(df["auto_renew"])

    if "age" in df.columns:
        df["age"] = pd.to_numeric(df["age"], errors="coerce")
        df.loc[~df["age"].between(10, 100), "age"] = pd.NA

    return df


def clean_recharges(df, subscribers):
    df = df.drop_duplicates().copy()

    # Remove recharge records whose subscriber does not exist.
    valid_ids = set(subscribers["subscriber_id"].dropna().astype(str))
    df["subscriber_id"] = df["subscriber_id"].astype(str)
    df = df[df["subscriber_id"].isin(valid_ids)].copy()

    if "status" in df.columns:
        df["status"] = df["status"].astype("string").str.strip().str.lower()

    if "amount_inr" in df.columns:
        original = df["amount_inr"].astype("string").str.strip()

        valid_format = original.str.fullmatch(
            r"[+-]?\d+(\.\d+)?",
            na=False
        )

        df["amount_inr"] = pd.to_numeric(
            original.where(valid_format),
            errors="coerce"
        )

        if "monthly_recharge_inr" in subscribers.columns:
            monthly = subscribers.set_index("subscriber_id")[
                "monthly_recharge_inr"
            ]
            monthly.index = monthly.index.astype(str)

            missing_amount = df["amount_inr"].isna()
            print("Invalid amounts rebuilt:", missing_amount.sum())

            df.loc[missing_amount, "amount_inr"] = (
                df.loc[missing_amount, "subscriber_id"].map(monthly)
            )

    if "recharge_date" in df.columns:
        df["recharge_date"] = pd.to_datetime(
            df["recharge_date"], errors="coerce"
        )

    return df


def main():
    required = ["subscribers.csv", "recharges.csv", "plans.csv"]
    missing = [name for name in required if not (RAW_DIR / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing files in {RAW_DIR}: {missing}")

    subscribers_raw = pd.read_csv(RAW_DIR / "subscribers.csv")
    recharges_raw = pd.read_csv(RAW_DIR / "recharges.csv")
    plans_raw = pd.read_csv(RAW_DIR / "plans.csv")

    audit_table("subscribers", subscribers_raw)
    audit_table("recharges", recharges_raw)
    audit_table("plans", plans_raw)

    subscribers = clean_subscribers(subscribers_raw)
    recharges = clean_recharges(recharges_raw, subscribers)
    plans = plans_raw.copy()

    tables = {
        "subscribers": subscribers,
        "recharges": recharges,
        "plans": plans
    }

    for name, df in tables.items():
        df.to_csv(CLEAN_DIR / f"{name}.csv", index=False)
        print(f"\n{name}: saved {len(df)} rows to data/clean/{name}.csv")

    with sqlite3.connect(DB_PATH) as conn:
        for name, df in tables.items():
            df.to_sql(name, conn, if_exists="replace", index=False)

        print("\n===== DATABASE VALIDATION =====")
        for name in tables:
            count = pd.read_sql_query(
                f"SELECT COUNT(*) AS total FROM {name}", conn
            ).iloc[0]["total"]
            print(f"{name}: {count} rows")

    print(f"\nDatabase saved to: {DB_PATH}")
    print("Part A data preparation completed.")

if __name__ == "__main__":
    main()
