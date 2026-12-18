from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from scipy import stats
from statsmodels.stats.proportion import proportions_ztest
from statsmodels.stats.multitest import multipletests


ROOT_DIR = Path(__file__).resolve().parents[2]

DB_PATH = ROOT_DIR / "data/warehouse/growthiq.duckdb"

REPORT_DIR = ROOT_DIR / "reports/statistical_analysis"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

ALPHA = 0.05


# 1. TWO-PROPORTION Z-TEST

def proportion_test(treatment, control):

    n1, n0 = len(treatment), len(control)

    x1, x0 = treatment.sum(), control.sum()

    p1 = x1 / n1
    p0 = x0 / n0

    z_stat, p_value = proportions_ztest(
        count=[x1, x0],
        nobs=[n1, n0]
    )

    effect = p1 - p0

    # Unpooled standard error for confidence interval
    se = np.sqrt(
        p1 * (1 - p1) / n1
        + p0 * (1 - p0) / n0
    )

    critical = stats.norm.ppf(1 - ALPHA / 2)

    return {
        "test": "Two-proportion Z-test",
        "treatment_mean": p1,
        "control_mean": p0,
        "effect": effect,
        "relative_lift_pct": (
            effect / p0 * 100 if p0 != 0 else np.nan
        ),
        "ci_lower": effect - critical * se,
        "ci_upper": effect + critical * se,
        "statistic": z_stat,
        "p_value": p_value
    }


# 2. WELCH'S T-TEST

def spending_test(treatment, control):

    result = stats.ttest_ind(
        treatment,
        control,
        equal_var=False
    )

    treatment_mean = treatment.mean()
    control_mean = control.mean()

    effect = treatment_mean - control_mean

    ci = result.confidence_interval(
        confidence_level=0.95
    )

    return {
        "test": "Welch's t-test",
        "treatment_mean": treatment_mean,
        "control_mean": control_mean,
        "effect": effect,
        "relative_lift_pct": (
            effect / control_mean * 100
            if control_mean != 0 else np.nan
        ),
        "ci_lower": ci.low,
        "ci_upper": ci.high,
        "statistic": result.statistic,
        "p_value": result.pvalue
    }


# 3. MARKETING EXPERIMENT ANALYSIS

def analyze_experiments(conn):

    df = conn.execute("""
        SELECT *
        FROM marketing.experiments
    """).df()

    control = df[df["segment"] == "No E-Mail"]

    campaigns = [
        "Mens E-Mail",
        "Womens E-Mail"
    ]

    results = []

    for campaign in campaigns:

        treatment = df[df["segment"] == campaign]

        if treatment.empty or control.empty:
            raise ValueError("Missing experimental group")

        for metric in ["visit", "conversion", "spend"]:

            if (
                treatment[metric].isna().any()
                or control[metric].isna().any()
            ):
                raise ValueError(f"Missing values: {metric}")

            if metric == "spend":

                result = spending_test(
                    treatment[metric],
                    control[metric]
                )

            else:

                result = proportion_test(
                    treatment[metric],
                    control[metric]
                )

            result["campaign"] = campaign
            result["metric"] = metric
            result["treatment_size"] = len(treatment)
            result["control_size"] = len(control)

            results.append(result)

    results = pd.DataFrame(results)

    # Correct for six simultaneous hypothesis tests

    reject, adjusted_p, _, _ = multipletests(
        results["p_value"],
        alpha=ALPHA,
        method="holm"
    )

    results["adjusted_p_value"] = adjusted_p
    results["significant"] = reject

    results["decision"] = np.where(
        reject,
        "Reject H0",
        "Fail to reject H0"
    )

    results.to_csv(
        REPORT_DIR / "campaign_hypothesis_tests.csv",
        index=False
    )

    columns = [
        "campaign",
        "metric",
        "treatment_mean",
        "control_mean",
        "effect",
        "relative_lift_pct",
        "ci_lower",
        "ci_upper",
        "adjusted_p_value",
        "significant"
    ]

    print("\nMARKETING EXPERIMENT RESULTS")
    print(results[columns].round(6).to_string(index=False))

    return results


# 4. MASTER PIPELINE

def run_statistical_analysis():

    with duckdb.connect(
        str(DB_PATH),
        read_only=True
    ) as conn:

        analyze_experiments(conn)

    print("\nStatistical analysis completed successfully.")


if __name__ == "__main__":
    run_statistical_analysis()