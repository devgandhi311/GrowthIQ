from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT_DIR / "data" / "raw"


def load_products():
    return pd.read_csv(RAW_DIR / "Flipkart" / "products.csv")


def load_reviews():
    return pd.read_csv(RAW_DIR / "Flipkart" / "reviews.csv")

def load_transactions():

    excel_path = (
        RAW_DIR / "Online Retail" / "online_retail_II.xlsx"
    )

    cache_path = (
        RAW_DIR / "Online Retail" / "transactions_cache.parquet"
    )

    # Load cached dataset
    if (
        cache_path.exists()
        and cache_path.stat().st_mtime >= excel_path.stat().st_mtime
    ):
        print("Loading cached transactions...")
        return pd.read_parquet(cache_path)

    print("Reading Excel using Calamine...")

    sheets = pd.read_excel(
        excel_path,
        sheet_name=None,
        engine="calamine",
        dtype={
            "Invoice": "string",
            "StockCode": "string",
            "Description": "string"
        }
    )

    df = pd.concat(sheets.values(), ignore_index=True)

    print(f"Loaded {len(df):,} transactions")

    print("Creating Parquet cache...")

    df.to_parquet(cache_path, index=False)

    print("Cache created successfully.")

    return df

def load_experiments():
    return pd.read_csv(RAW_DIR / "Experiments" / "hillstrom.csv")


def load_all():
    return {
        "products": load_products(),
        "reviews": load_reviews(),
        "transactions": load_transactions(),
        "experiments": load_experiments()
    }


if __name__ == "__main__":
    datasets = load_all()

    for name, df in datasets.items():
        print(f"\n{name.upper()}")
        print(f"Shape: {df.shape}")
        print(f"Columns: {df.columns.tolist()}")
        print(df.head(3))