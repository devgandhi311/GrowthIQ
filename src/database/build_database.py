from pathlib import Path
import duckdb

ROOT_DIR = Path(__file__).resolve().parents[2]

PROCESSED_DIR = ROOT_DIR / "data" / "processed"
WAREHOUSE_DIR = ROOT_DIR / "data" / "warehouse"

WAREHOUSE_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = WAREHOUSE_DIR / "growthiq.duckdb"


def build_database():

    tables = {
        "flipkart.products": "products.parquet",
        "flipkart.reviews": "reviews.parquet",
        "retail.transactions": "transactions.parquet",
        "marketing.experiments": "experiments.parquet"
    }

    with duckdb.connect(str(DB_PATH)) as conn:

        # Create independent business schemas
        for schema in ["flipkart", "retail", "marketing"]:
            conn.execute(
                f"CREATE SCHEMA IF NOT EXISTS {schema}"
            )

        # Import processed datasets
        for table, filename in tables.items():

            file_path = PROCESSED_DIR / filename

            if not file_path.exists():
                raise FileNotFoundError(file_path)

            sql_path = file_path.as_posix().replace("'", "''")

            conn.execute(f"""
                CREATE OR REPLACE TABLE {table} AS
                SELECT *
                FROM read_parquet('{sql_path}')
            """)

            count = conn.execute(f"""
                SELECT COUNT(*) FROM {table}
            """).fetchone()[0]

            print(f"{table}: {count:,} records")

    print("\nDatabase created successfully.")
    print(f"Location: {DB_PATH}")


if __name__ == "__main__":
    build_database()