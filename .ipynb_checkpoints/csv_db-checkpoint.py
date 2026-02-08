import csv
import sqlite3

# scripts/create_crime_db.py
"""
Create a single SQLite database containing
public aggregated tables + restricted raw data.
"""

from pathlib import Path
import pandas as pd
from sqlalchemy import create_engine

# ------------------ Paths ------------------

DATA_DIR = Path("/home/equipo/Documents/Business/Chatbot/data/data")
DB_PATH = DATA_DIR / "crime_data.db"

CITY_DOMAIN_CSV = DATA_DIR / "crime_trends_city_year_domain.csv"
NATIONAL_DOMAIN_CSV = DATA_DIR / "crime_trends_national_year_domain.csv"
CITY_DESC_CSV = DATA_DIR / "crime_trends_city_year_description.csv"
RAW_CSV = DATA_DIR / "crime_dataset_india.csv"   # optional

# ------------------ Create DB ------------------

engine = create_engine(f"sqlite:///{DB_PATH}")

def load_table(csv_path: Path, table_name: str):
    df = pd.read_csv(csv_path)
    df.to_sql(table_name, engine, index=False, if_exists="replace")
    print(f"Loaded {table_name} ({len(df)} rows)")

def main():
    print("Creating SQLite database:", DB_PATH)

    load_table(CITY_DOMAIN_CSV, "crime_city_year_domain")
    load_table(NATIONAL_DOMAIN_CSV, "crime_national_year_domain")
    load_table(CITY_DESC_CSV, "crime_city_year_description")

    if RAW_CSV.exists():
        load_table(RAW_CSV, "indian_crimes_raw")
    else:
        print("Raw dataset not found — skipping restricted table")

    print("✅ Database creation completed")

if __name__ == "__main__":
    main()