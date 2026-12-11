# src/data_preprocessing.py

import pandas as pd
import os

# The source dataset covers Dec 2010 - Dec 2011. Dates are moved forward by
# whole years so the dashboard shows recent dates. Every row gets the same
# shift, so the order of sales and the seasonal pattern stay intact.
TARGET_LAST_YEAR = 2025

def update_dates(df):
    """Shift all dates by the same number of years so the data ends in TARGET_LAST_YEAR.

    Data that already ends in or after TARGET_LAST_YEAR is left unchanged.
    """
    years = TARGET_LAST_YEAR - df["InvoiceDate"].max().year
    if years > 0:
        print(f"\nShifting all dates forward by {years} years...")
        df["InvoiceDate"] = df["InvoiceDate"] + pd.DateOffset(years=years)
    return df

# Online Retail II (UCI) uses slightly different column names
COLUMN_ALIASES = {"Invoice": "InvoiceNo", "Price": "UnitPrice", "Customer ID": "CustomerID"}

def load_data(filepath):
    """Load the raw sales data (CSV, compressed CSV or Excel)."""
    print("Loading dataset...")
    if filepath.endswith((".xlsx", ".xls")):
        df = pd.read_excel(filepath, engine="openpyxl")
    else:
        df = pd.read_csv(filepath, dtype={"InvoiceNo": str, "StockCode": str})
    df = df.rename(columns=COLUMN_ALIASES)
    print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df

def clean_data(df):
    """Clean and preprocess the retail dataset."""
    print("\nCleaning data...")

    # Drop rows with missing CustomerID
    df = df.dropna(subset=['CustomerID'])
    print(f"After removing missing CustomerID: {df.shape[0]} rows")

    # Remove cancelled orders (InvoiceNo starts with 'C')
    df = df[~df['InvoiceNo'].astype(str).str.startswith('C')]
    print(f"After removing cancellations: {df.shape[0]} rows")

    # Remove rows with negative or zero Quantity and UnitPrice
    df = df[df['Quantity'] > 0]
    df = df[df['UnitPrice'] > 0]
    print(f"After removing invalid quantities/prices: {df.shape[0]} rows")

    # Convert InvoiceDate to datetime
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])

    # Clean CustomerID
    df['CustomerID'] = df['CustomerID'].astype(int)

    return df

def feature_engineering(df):
    """Create new useful features."""
    print("\nCreating new features...")

    # Total price per transaction line
    df['TotalPrice'] = df['Quantity'] * df['UnitPrice']

    # Date features
    df['Year']    = df['InvoiceDate'].dt.year
    df['Month']   = df['InvoiceDate'].dt.month
    df['Day']     = df['InvoiceDate'].dt.day
    df['DayOfWeek'] = df['InvoiceDate'].dt.dayofweek
    df['Hour']    = df['InvoiceDate'].dt.hour

    # Month-Year label for plotting
    df['MonthYear'] = df['InvoiceDate'].dt.to_period('M').astype(str)

    print("Features created: TotalPrice, Year, Month, Day, DayOfWeek, Hour, MonthYear")
    return df

def save_processed_data(df, output_path):
    """Save cleaned data to CSV."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\nProcessed data saved to: {output_path}")

def preprocess():
    """Main preprocessing pipeline."""
    raw_path       = "data/raw/retail_sales.csv.gz"
    processed_path = "data/processed/retail_clean.csv.gz"

    df = load_data(raw_path)
    df = clean_data(df)
    df = update_dates(df)
    df = feature_engineering(df)

    print(f"\nFinal dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"\nSample data:")
    print(df.head(3))

    save_processed_data(df, processed_path)
    return df

if __name__ == "__main__":
    preprocess()