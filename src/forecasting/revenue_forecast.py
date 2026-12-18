from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error

ROOT = Path(__file__).resolve().parents[2]

DB_PATH = ROOT / "data/warehouse/growthiq.duckdb"
REPORT_DIR = ROOT / "reports/forecasting"
FIGURE_DIR = ROOT / "reports/figures"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

HORIZON = 28


def load_revenue():

    with duckdb.connect(str(DB_PATH), read_only=True) as conn:

        df = conn.execute("""
            SELECT
                CAST(invoice_date AS DATE) AS date,
                SUM(line_amount) AS revenue
            FROM retail.transactions
            WHERE transaction_type = 'sale'
              AND is_duplicate = FALSE
              AND invoice_date < DATE '2011-12-01'
            GROUP BY 1
            ORDER BY 1
        """).df()

    df["date"] = pd.to_datetime(df["date"])

    return (
        df.set_index("date")["revenue"]
        .asfreq("D", fill_value=0)
    )


def seasonal_naive(history):

    return np.tile(
        history.iloc[-7:].to_numpy(),
        4
    )


def weekday_average(history):

    recent = history.iloc[-28:].to_numpy()

    averages = recent.reshape(4, 7).mean(axis=0)

    return np.tile(averages, 4)


def evaluate(actual, predicted):

    return {
        "mae": mean_absolute_error(actual, predicted),

        "wape_pct": (
            np.abs(actual - predicted).sum()
            / actual.sum() * 100
        )
    }


def run_forecasting():

    revenue = load_revenue()

    train = revenue.iloc[:-56]
    validation = revenue.iloc[-56:-28]
    test = revenue.iloc[-28:]

    methods = {
        "SeasonalNaive": seasonal_naive,
        "WeekdayAverage": weekday_average
    }

    results = []

    for name, method in methods.items():

        predictions = method(train)

        metrics = evaluate(
            validation.to_numpy(),
            predictions
        )

        metrics["model"] = name

        results.append(metrics)

    results = pd.DataFrame(results).sort_values("mae")

    print("\nMODEL COMPARISON")
    print(results.to_string(index=False))

    results.to_csv(
        REPORT_DIR / "model_comparison.csv",
        index=False
    )

    best_name = results.iloc[0]["model"]

    best_method = methods[best_name]

    test_predictions = best_method(
        pd.concat([train, validation])
    )

    test_metrics = evaluate(
        test.to_numpy(),
        test_predictions
    )

    print(f"\nBest model: {best_name}")
    print(f"Test metrics: {test_metrics}")

    pd.DataFrame([test_metrics]).to_csv(
        REPORT_DIR / "test_metrics.csv",
        index=False
    )

    forecast = best_method(revenue)

    dates = pd.date_range(

        revenue.index[-1] + pd.Timedelta(days=1),

        periods=HORIZON,

        freq="D"

    )

    output = pd.DataFrame({

        "date": dates,

        "predicted_revenue": forecast

    })

    output.to_csv(
        REPORT_DIR / "revenue_forecast.csv",
        index=False
    )

    plt.figure(figsize=(12, 6))

    plt.plot(
        revenue.iloc[-56:],
        label="Historical revenue"
    )

    plt.plot(
        dates,
        forecast,
        label="28-day forecast"
    )

    plt.title("Daily Revenue Forecast")
    plt.ylabel("Gross Revenue (£)")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "revenue_forecast.png",
        dpi=200
    )

    plt.close()

    print(f"\nForecast revenue: £{forecast.sum():,.2f}")

    print("\nRevenue forecasting completed successfully.")


if __name__ == "__main__":
    run_forecasting()