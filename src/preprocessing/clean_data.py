from pathlib import Path
import pandas as pd

from src.ingestion.load_data import load_all

ROOT_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# 1. PRODUCT DATA CLEANING

def clean_products(df):

    df = df.copy()

    df["brand"] = df["brand"].fillna("Unknown")
    df["description"] = df["description"].fillna("")

    df["crawl_timestamp"] = pd.to_datetime(
        df["crawl_timestamp"], errors="coerce"
    )

    for col in ["product_rating", "overall_rating"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].where(df[col].between(0, 5))

    # Validate prices
    valid_price = (
        (df["retail_price"] > 0) &
        (df["discounted_price"] > 0) &
        (df["discounted_price"] <= df["retail_price"])
    )

    df["valid_price"] = valid_price

    # Discount features
    df["discount_amount"] = (
        df["retail_price"] - df["discounted_price"]
    ).where(valid_price)

    df["discount_percentage"] = (
        df["discount_amount"] / df["retail_price"] * 100
    ).round(2)

    return df


# 2. REVIEW DATA CLEANING

def clean_reviews(df):

    df = df.copy()

    # Flag duplicates without permanently deleting them
    df["is_duplicate"] = df.duplicated()

    df = df.rename(columns={
        "Rate": "rating",
        "Review": "review",
        "Summary": "summary",
        "Sentiment": "sentiment"
    })

    df["rating"] = pd.to_numeric(
        df["rating"], errors="coerce"
    )

    df["rating"] = df["rating"].where(
        df["rating"].isin([1, 2, 3, 4, 5])
    )

    df["product_price"] = pd.to_numeric(
        df["product_price"].astype("string")
        .str.replace(r"[,₹\s]", "", regex=True),
        errors="coerce"
    )

    df["review"] = df["review"].fillna("")
    df["summary"] = df["summary"].fillna("")

    df["review_text"] = (
        df["review"] + " " + df["summary"]
    ).str.strip()

    df["sentiment"] = (
        df["sentiment"].str.lower().str.strip()
    )

    df["has_review_text"] = df["review_text"].ne("")

    return df


# 3. TRANSACTION DATA CLEANING

def clean_transactions(df):

    df = df.copy()

    df["is_duplicate"] = df.duplicated()

    df = df.rename(columns={
        "Invoice": "invoice_id",
        "StockCode": "product_id",
        "Description": "description",
        "Quantity": "quantity",
        "InvoiceDate": "invoice_date",
        "Price": "unit_price",
        "Customer ID": "customer_id",
        "Country": "country"
    })

    df["invoice_id"] = df["invoice_id"].astype("string")
    df["product_id"] = df["product_id"].astype("string")

    df["customer_id"] = (
        df["customer_id"]
        .astype("Int64")
        .astype("string")
    )

    df["invoice_date"] = pd.to_datetime(
        df["invoice_date"], errors="coerce"
    )

    df["description"] = (
    df["description"]
    .astype("string")
    .fillna("Unknown")
    .str.strip()
)

    df["country"] = df["country"].astype("string").str.strip()

        # Transaction classification
    df["is_cancellation"] = (
        df["invoice_id"].str.upper().str.startswith("C")
    )

    df["transaction_type"] = "adjustment_or_other"

    sale = (
        (df["quantity"] > 0) &
        (df["unit_price"] > 0) &
        (~df["is_cancellation"])
    )

    returns = (
        ((df["quantity"] < 0) | df["is_cancellation"]) &
        (df["unit_price"] > 0)
    )

    df.loc[sale, "transaction_type"] = "sale"
    df.loc[returns, "transaction_type"] = "return_or_cancel"

    df["line_amount"] = (
        df["quantity"] * df["unit_price"]
    )

    df["has_customer_id"] = df["customer_id"].notna()

    return df


# 4. EXPERIMENTAL DATA CLEANING

def clean_experiments(df):

    df = df.copy()

    # Preserve every experimental observation

    df["segment"] = df["segment"].str.strip()

    valid_groups = {
        "No E-Mail",
        "Mens E-Mail",
        "Womens E-Mail"
    }

    if set(df["segment"].unique()) != valid_groups:
        raise ValueError("Unexpected experiment groups")

    for col in ["visit", "conversion", "mens", "womens", "newbie"]:

        if not df[col].isin([0, 1]).all():
            raise ValueError(f"Invalid binary values: {col}")

    if not df["spend"].ge(0).all():
        raise ValueError("Invalid experimental spending")

    df["treatment"] = df["segment"].map({
        "No E-Mail": 0,
        "Mens E-Mail": 1,
        "Womens E-Mail": 2
    })

    return df


# 5. MASTER PREPROCESSING PIPELINE

def preprocess_all():

    datasets = load_all()

    cleaned = {
        "products": clean_products(datasets["products"]),
        "reviews": clean_reviews(datasets["reviews"]),
        "transactions": clean_transactions(
            datasets["transactions"]
        ),
        "experiments": clean_experiments(
            datasets["experiments"]
        )
    }

    for name, df in cleaned.items():

        output_path = PROCESSED_DIR / f"{name}.parquet"

        df.to_parquet(output_path, index=False)

        print(f"\n{name.upper()}")
        print(f"Original shape: {datasets[name].shape}")
        print(f"Processed shape: {df.shape}")
        print(f"Saved: {output_path}")

    print("\nPreprocessing completed successfully.")

    return cleaned


if __name__ == "__main__":
    preprocess_all()