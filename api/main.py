from pathlib import Path
from functools import lru_cache

import json
import pandas as pd
import joblib

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from src.recommendations.product_recommender import recommend

ROOT = Path(__file__).resolve().parents[1]

app = FastAPI(

    title="GrowthIQ API",

    description="Customer Growth and Retention Intelligence",

    version="1.0.0"

)


@lru_cache
def load_model(path):

    return joblib.load(ROOT / path)


@lru_cache
def load_data(path):

    file_path = ROOT / path

    if file_path.suffix == ".parquet":

        return pd.read_parquet(file_path)

    return pd.read_csv(file_path)


def records(df):

    return json.loads(
        df.to_json(
            orient="records",
            date_format="iso"
        )
    )


class ReviewRequest(BaseModel):

    text: str = Field(
        min_length=1,
        max_length=10000
    )


# HEALTH CHECK

@app.get("/")

def health():

    return {
        "application": "GrowthIQ",
        "version": "1.0.0",
        "status": "running"
    }


# BUSINESS OVERVIEW

@app.get("/overview")

def overview():

    return records(load_data(
        "reports/eda/sales_overview.csv"
    ))[0]


# CUSTOMER CHURN RISK

@app.get("/customers/{customer_id}")

def customer_risk(customer_id: str):

    risk = load_data(
        "reports/churn/customer_risk_ranking.parquet"
    )

    value = load_data(
        "reports/clv/customer_clv_predictions.parquet"
    )

    customer = risk[
        risk["customer_id"].astype(str) == customer_id
    ]

    if customer.empty:

        raise HTTPException(
            status_code=404,
            detail="Customer not found"
        )

    result = records(customer)[0]

    spending = value[
        value["customer_id"].astype(str) == customer_id
    ]

    if not spending.empty:

        result["predicted_spending_90d"] = float(
            spending.iloc[0]["predicted_spending_90d"]
        )

    return result


# SENTIMENT PREDICTION

@app.post("/sentiment")

def sentiment(request: ReviewRequest):

    model = load_model(
        "models/sentiment/sentiment_model.joblib"
    )

    probabilities = model.predict_proba(
        [request.text]
    )[0]

    return {

        "sentiment": model.predict([request.text])[0],

        "model_score": float(probabilities.max())

    }


# PRODUCT RECOMMENDATIONS

@app.get("/recommendations/{product_id}")

def recommendations(

    product_id: str,

    top_k: int = Query(5, ge=1, le=20)

):

    artifact = load_model(
        "models/recommendations/product_recommender.joblib"
    )

    try:

        results = recommend(
            product_id,
            top_k,
            artifact
        )

    except ValueError:

        raise HTTPException(
            status_code=404,
            detail="Product not found"
        )

    return records(results)


# PRODUCT SEARCH

@app.get("/products/search")

def product_search(query: str):

    artifact = load_model(
        "models/recommendations/product_recommender.joblib"
    )

    products = artifact["products"]

    matches = products[

        products["product_name"].str.contains(

            query,

            case=False,

            regex=False,

            na=False

        )

    ].head(20)

    return records(

        matches.drop(columns=["combined_features"])

    )


# REVENUE FORECAST

@app.get("/forecast")

def forecast():

    return records(load_data(
        "reports/forecasting/revenue_forecast.csv"
    ))


# MARKETING POLICIES

@app.get("/marketing")

def marketing():

    return records(load_data(
        "reports/uplift/uplift_policy_comparison.csv"
    ))