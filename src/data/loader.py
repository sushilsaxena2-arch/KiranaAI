# src/data/loader.py

import pandas as pd
from pathlib import Path


# =====================================================
# CONFIG
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_FILE = BASE_DIR / "kirana_dataset.csv"
STOCK_FILE = BASE_DIR / "stock.csv"
SUPPLIER_FILE = BASE_DIR / "suppliers.csv"


# =====================================================
# HELPERS
# =====================================================

def clean_product_names(df):
    """
    Standardize product names.
    """
    if "product" in df.columns:
        df["product"] = (
            df["product"]
            .astype(str)
            .str.strip()
            .str.lower()
        )
    return df


def parse_dates_safely(series):
    """
    Robust date parser.

    Handles:
    - DD-MM-YYYY
    - DD/MM/YYYY
    - YYYY-MM-DD
    - mixed formats

    Invalid rows become NaT.
    """

    # First try strict day-first parsing
    parsed = pd.to_datetime(
        series,
        dayfirst=True,
        errors="coerce"
    )

    # Retry failed rows using generic parser
    failed_mask = parsed.isna()

    if failed_mask.any():
        retry = pd.to_datetime(
            series[failed_mask],
            errors="coerce"
        )
        parsed.loc[failed_mask] = retry

    return parsed


def validate_columns(df, required_cols, file_name):
    """
    Ensure required columns exist.
    """
    missing = [
        col for col in required_cols
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{file_name} missing columns: {missing}"
        )


# =====================================================
# MAIN LOADER
# =====================================================

def load_all():
    """
    Loads:
    - kirana_dataset.csv
    - stock.csv
    - suppliers.csv

    Cleans data and validates schema.
    """

    # ---------------------------------------------
    # READ FILES
    # ---------------------------------------------
    df = pd.read_csv(DATA_FILE)

    stock_df = pd.read_csv(STOCK_FILE)

    suppliers_df = pd.read_csv(SUPPLIER_FILE)

    # ---------------------------------------------
    # VALIDATE COLUMNS
    # ---------------------------------------------
    validate_columns(
        df,
        ["date", "product", "price", "demand"],
        "kirana_dataset.csv"
    )

    validate_columns(
        stock_df,
        ["product", "current_stock"],
        "stock.csv"
    )

    validate_columns(
        suppliers_df,
        [
            "product",
            "supplier",
            "lead_time_days",
            "cost_price",
            "capacity"
        ],
        "suppliers.csv"
    )

    # ---------------------------------------------
    # CLEAN PRODUCT NAMES
    # ---------------------------------------------
    df = clean_product_names(df)
    stock_df = clean_product_names(stock_df)
    suppliers_df = clean_product_names(
        suppliers_df
    )

    # ---------------------------------------------
    # DATE PARSING
    # ---------------------------------------------
    df["date"] = parse_dates_safely(
        df["date"]
    )

    # Drop invalid dates
    bad_dates = df["date"].isna().sum()

    if bad_dates > 0:
        print(
            f"Warning: Dropped {bad_dates} "
            f"rows with invalid dates."
        )

        df = df.dropna(
            subset=["date"]
        )

    # ---------------------------------------------
    # TYPE CLEANING
    # ---------------------------------------------
    numeric_cols = [
        "price",
        "demand"
    ]

    for col in numeric_cols:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    stock_df["current_stock"] = pd.to_numeric(
        stock_df["current_stock"],
        errors="coerce"
    )

    suppliers_df["lead_time_days"] = pd.to_numeric(
        suppliers_df["lead_time_days"],
        errors="coerce"
    )

    suppliers_df["cost_price"] = pd.to_numeric(
        suppliers_df["cost_price"],
        errors="coerce"
    )

    suppliers_df["capacity"] = pd.to_numeric(
        suppliers_df["capacity"],
        errors="coerce"
    )

    # ---------------------------------------------
    # DROP BAD NUMERIC ROWS
    # ---------------------------------------------
    df = df.dropna(
        subset=["price", "demand"]
    )

    stock_df = stock_df.dropna(
        subset=["current_stock"]
    )

    suppliers_df = suppliers_df.dropna(
        subset=[
            "lead_time_days",
            "cost_price",
            "capacity"
        ]
    )

    # ---------------------------------------------
    # SORT MAIN DATA
    # ---------------------------------------------
    df = df.sort_values(
        ["product", "date"]
    ).reset_index(drop=True)

    # ---------------------------------------------
    # FINAL CHECKS
    # ---------------------------------------------
    if df.empty:
        raise ValueError(
            "kirana_dataset.csv has no valid rows."
        )

    if stock_df.empty:
        raise ValueError(
            "stock.csv has no valid rows."
        )

    if suppliers_df.empty:
        raise ValueError(
            "suppliers.csv has no valid rows."
        )

    return df, stock_df, suppliers_df
