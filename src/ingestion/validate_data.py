import pandas as pd
from pathlib import Path
from src.ingestion.load_data import load_all

ROOT_DIR = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT_DIR / "reports" / "data_quality"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


def validate_dataset(name, df):

    print(f"\n{'=' * 60}")
    print(f"DATA QUALITY REPORT: {name.upper()}")
    print(f"{'=' * 60}")

    report = pd.DataFrame({
        "data_type": df.dtypes.astype(str),
        "missing_count": df.isnull().sum(),
        "missing_percentage": (
            df.isnull().mean() * 100
        ).round(2),
        "unique_values": df.nunique(),
        "non_null_count": df.count()
    })

    print(f"Total rows: {len(df)}")
    print(f"Total columns: {len(df.columns)}")
    print(f"Duplicate rows: {df.duplicated().sum()}")

    print("\nColumn Quality:")
    print(report.to_string())

    print("\nNumerical Statistics:")
    print(df.describe().to_string())

    report.to_csv(
        REPORT_DIR / f"{name}_quality.csv"
    )

    return report


def validate_all():

    datasets = load_all()

    for name, df in datasets.items():
        validate_dataset(name, df)


if __name__ == "__main__":
    validate_all()