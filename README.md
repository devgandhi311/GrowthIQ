# GrowthIQ — Customer Growth & Retention Intelligence Platform

GrowthIQ is an end-to-end data science portfolio platform for analyzing customer behavior, predicting purchase inactivity, estimating future spending, forecasting revenue, recommending products, and evaluating marketing policies.

The project connects data engineering, statistical analysis, machine learning, explainability, experimentation, a FastAPI backend, and an interactive Streamlit dashboard.

![GrowthIQ overview](docs/screenshots/overview-desktop.png)

[Mobile preview](docs/screenshots/overview-mobile.png) · [Model Lab preview](docs/screenshots/model-lab-desktop.png)

## Key Features

- Data ingestion, validation, preprocessing, and a DuckDB analytical warehouse.
- Exploratory analysis, retention cohorts, statistical hypothesis tests, and campaign A/B testing.
- RFM-based customer segmentation, inactivity prediction, and global SHAP explanations.
- Time-to-next-purchase survival analysis and 90-day customer spending prediction.
- Revenue forecasting with baseline comparisons and NLP sentiment classification.
- Content-based product recommendations and multi-treatment marketing policy modeling.
- Seven-page dashboard with interactive charts, filters, CSV exports, and model diagnostics.
- REST API, integration tests, and Docker Compose services for the dashboard and API.

## Datasets

| Dataset | Raw Records |
| --- | ---: |
| Flipkart Products | 20,000 |
| Flipkart Customer Reviews | 205,052 |
| Online Retail II | 1,067,371 |
| Hillstrom Marketing Experiment | 64,000 |
| **Total across datasets** | **1,356,423** |

These independent datasets represent separate business case studies. They are not merged into one company's customer records. Cleaning and deduplication change the populations used by individual models. UK retail amounts use GBP; Flipkart catalog prices use INR.

## Model Results

Results below come from saved local artifacts. Predictive metrics use held-out test data; recommendation coverage and marketing policy estimates have different interpretations.

| Module | Model | Saved Result |
| --- | --- | --- |
| Customer segmentation | K-Means | Test silhouette: **0.383** |
| Inactivity prediction | Random Forest | Test ROC-AUC: **0.760**; average precision: **0.640** |
| Survival analysis | Cox proportional hazards | Test C-index: **0.679** |
| 90-day customer spending | LightGBM | Test R²: **0.524**; aggregate revenue bias: **−44.4%** |
| Revenue forecasting | Weekday average | Test WAPE: **29.11%** |
| Sentiment classification | TF-IDF + logistic regression | Test accuracy: **87.37%**; macro-F1: **0.712** |
| Product recommendations | TF-IDF + nearest neighbors | **19,920** indexed products; no relevance benchmark |
| Marketing policy | Multi-treatment T-learner | Offline estimated conversion: **1.3185%** |

Customer models use chronological snapshots: training through March 2011, validation in June 2011, and test in September 2011. Model preparation checks that outcome windows do not cross split boundaries. Customers may recur across time, so this is not a customer-disjoint evaluation.

Sentiment evaluation groups reviews by product. Marketing policy evaluation uses a held-out randomized sample and inverse propensity weighting; its estimate does not establish superiority over a fixed campaign. The saved revenue forecast covers December 1–28, 2011.

## Dashboard

| Workspace | What It Shows |
| --- | --- |
| Overview | Historical KPIs, revenue trends, country concentration, and cohort retention |
| Customer Intelligence | Customer profiles, inactivity risk, spending estimates, and survival probabilities |
| Revenue Forecasting | Daily and cumulative forecasts, weekday patterns, and baseline comparisons |
| Sentiment Analysis | Review distribution, class-level evaluation, and interactive text prediction |
| Product Recommendations | Product search, ranked alternatives, and cosine similarity |
| Marketing Intelligence | Campaign effects, confidence intervals, and offline policy comparisons |
| Model Lab | ROC and precision-recall curves, calibration, threshold controls, model comparisons, and data quality |

## Technology Stack

**Data engineering:** Python, pandas, NumPy, DuckDB, SQL, PyArrow.  
**Statistics and modeling:** SciPy, statsmodels, scikit-learn, XGBoost, LightGBM, lifelines, SHAP.  
**Visualization and serving:** Altair, Matplotlib, Seaborn, Streamlit, FastAPI, Uvicorn.  
**Development:** Git, pytest, Docker, Docker Compose.

## Architecture

```text
Raw Data → Validation & Preprocessing → DuckDB Warehouse
    → Analytics & Temporal Features → Models & Evaluation
    → Saved Reports & Model Artifacts → Streamlit Dashboard / FastAPI
```

```text
api/                     FastAPI endpoints
dashboard/               Streamlit interface, charts, and shared styling
src/ingestion/           Data loading and validation
src/preprocessing/       Cleaning and quality flags
src/database/            DuckDB warehouse construction
src/feature_engineering/ Temporal customer features
src/analytics/           Exploratory and statistical analysis
src/segmentation/        RFM clustering and model comparisons
src/churn/               Inactivity classification and explanations
src/clv/                 90-day spending models
src/survival/            Time-to-next-purchase analysis
src/forecasting/         Revenue baseline evaluation and forecasts
src/sentiment/           Review classification
src/recommendations/     Content-based product retrieval
src/uplift_modeling/     Campaign policy learning and evaluation
reports/                 Saved tables, predictions, and figures
models/                  Local trained model artifacts
tests/                   Dashboard and API integration checks
```

## Running the Application

Use Python 3.13 and run commands from the project root. These Windows PowerShell examples call the virtual environment directly:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-runtime.txt
```

For development and training, additional dependencies are listed in `requirements.txt`. Supply the raw datasets in the paths defined by `src/ingestion/load_data.py`, and generate or obtain the required reports and trained models locally. Raw and processed datasets, feature artifacts, and trained models are excluded by `.gitignore`.

The application reads existing `reports/` and `models/` artifacts. It does not run training at startup. A fresh checkout needs those artifacts before the corresponding features can work.

**Streamlit dashboard**

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

Open [http://localhost:8501](http://localhost:8501).

**FastAPI backend** — run in a separate terminal:

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Interactive API documentation: [http://localhost:8000/docs](http://localhost:8000/docs).

**Docker Compose** — with Docker installed and the local artifacts available:

```powershell
docker compose up --build -d
```

Compose starts both services at the addresses above and mounts `models/` and `reports/` as read-only volumes.

## Testing

With the local report and model artifacts available:

```powershell
.\.venv\Scripts\python.exe -m pip install pytest httpx2
.\.venv\Scripts\python.exe -m pytest tests/ -v
```

The tests cover API endpoints, dashboard navigation, sentiment inference, recommendation counts, empty filters, and threshold behavior. Dashboard checks use Streamlit's bundled `AppTest` runner and can also run separately:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_dashboard.py" -v
```

## Limitations

- This is a historical portfolio analysis; models have not been validated in live business deployment.
- Churn means 90-day purchase inactivity, not permanent customer departure. Survival probabilities describe having no subsequent purchase.
- Customer value estimates cover 90-day gross spending, not lifetime profit. Aggregate test spending is underpredicted by 44.4%.
- Neutral sentiment classification remains weak, and supplied labels are not independently verified human annotations.
- Recommendations use product content rather than user interaction histories. Similarity is not purchase probability.
- Marketing policy estimates need prospective validation; the dashboard's audience projections are illustrative.
- Forecast intervals are unavailable. Overview gross sales include flagged duplicates, whereas customer modeling and forecasting exclude duplicates; December 2011 is incomplete.

## Author

**Dev Gandhi**  
B.Tech Mathematics and Computing — NIT Surat (SVNIT)
