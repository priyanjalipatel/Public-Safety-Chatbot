# scripts/aggregate_indian_crimes.py
"""
Purpose:
Create public-safe, aggregate datasets from the Kaggle Indian Crimes Dataset.

Dataset columns handled explicitly:
['Report Number', 'Date Reported', 'Date of Occurrence', 'Time of Occurrence',
 'City', 'Crime Code', 'Crime Description', 'Victim Age', 'Victim Gender',
 'Weapon Used', 'Crime Domain', 'Police Deployed', 'Case Closed',
 'Date Case Closed']
"""

from __future__ import annotations

import pandas as pd
from pathlib import Path


RAW_DATA_PATH = Path("data/raw/indian_crimes.csv")
OUTPUT_DIR = Path("data/public")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_raw_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    return df


def normalize_fields(df: pd.DataFrame) -> pd.DataFrame:
    df["date_of_occurrence"] = pd.to_datetime(
        df["date of occurrence"], errors="coerce"
    )
    df["year"] = df["date_of_occurrence"].dt.year

    df["case closed"] = (
        df["case closed"]
        .astype(str)
        .str.lower()
        .isin(["yes", "true", "1", "closed"])
    )

    df["city"] = df["city"].str.strip().str.title()
    df["crime domain"] = df["crime domain"].str.strip().str.title()
    df["crime description"] = df["crime description"].str.strip().str.title()

    return df


def drop_sensitive_columns(df: pd.DataFrame) -> pd.DataFrame:
    SENSITIVE_COLUMNS = [
        "report number",
        "date reported",
        "date of occurrence",
        "time of occurrence",
        "victim age",
        "victim gender",
        "weapon used",
        "police deployed",
        "date case closed",
        "crime code",
    ]

    return df.drop(columns=[c for c in SENSITIVE_COLUMNS if c in df.columns])


def aggregate_city_year_domain(df: pd.DataFrame) -> pd.DataFrame:
    agg = (
        df.groupby(["year", "city", "crime domain"])
        .agg(
            total_cases=("crime domain", "count"),
            closed_cases=("case closed", "sum"),
        )
        .reset_index()
    )

    agg["closure_rate"] = (
        agg["closed_cases"] / agg["total_cases"]
    ).round(3)

    return agg.sort_values(["year", "total_cases"], ascending=[True, False])


def aggregate_national_year_domain(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["year", "crime domain"])
        .agg(total_cases=("crime domain", "count"))
        .reset_index()
        .sort_values(["year", "total_cases"], ascending=[True, False])
    )


def aggregate_city_year_description(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["year", "city", "crime description"])
        .agg(total_cases=("crime description", "count"))
        .reset_index()
        .sort_values(["year", "total_cases"], ascending=[True, False])
    )


def save_outputs(
    city_domain: pd.DataFrame,
    national_domain: pd.DataFrame,
    city_description: pd.DataFrame,
) -> None:
    city_domain.to_csv(
        OUTPUT_DIR / "crime_trends_city_year_domain.csv",
        index=False,
    )

    national_domain.to_csv(
        OUTPUT_DIR / "crime_trends_national_year_domain.csv",
        index=False,
    )

    city_description.to_csv(
        OUTPUT_DIR / "crime_trends_city_year_description.csv",
        index=False,
    )


def main() -> None:
    df = load_raw_data(RAW_DATA_PATH)
    df = normalize_fields(df)
    df = drop_sensitive_columns(df)

    city_domain = aggregate_city_year_domain(df)
    national_domain = aggregate_national_year_domain(df)
    city_description = aggregate_city_year_description(df)

    save_outputs(city_domain, national_domain, city_description)


if __name__ == "__main__":
    main()