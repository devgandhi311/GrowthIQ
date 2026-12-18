"""Dashboard integration checks using Streamlit's bundled test runner.

Run from the project root: python -m unittest discover -s tests -v
Existing report/model artifacts are required for the full interactive checks.
"""

from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]
PAGES = (
    "Overview",
    "Customer Intelligence",
    "Revenue Forecasting",
    "Sentiment Analysis",
    "Product Recommendations",
    "Marketing Intelligence",
    "Model Lab",
)


class DashboardIntegrationTests(unittest.TestCase):
    def app(self, page="Overview"):
        app = AppTest.from_file(str(ROOT / "dashboard" / "app.py"))
        app.run(timeout=60)
        self.assert_healthy(app)
        if page != "Overview":
            app.sidebar.radio[0].set_value(page).run(timeout=60)
        self.assert_healthy(app)
        return app

    def assert_healthy(self, app):
        self.assertEqual(
            len(app.exception), 0,
            "\n".join(str(item.value) for item in app.exception),
        )

    def test_all_navigation_pages_render(self):
        app = self.app()
        self.assertEqual(tuple(app.sidebar.radio[0].options), PAGES)
        for page in PAGES:
            with self.subTest(page=page):
                app.sidebar.radio[0].set_value(page).run(timeout=60)
                self.assert_healthy(app)
                self.assertGreater(len(app.get("vega_lite_chart")), 0)

    def test_product_search_handles_no_results(self):
        app = self.app("Product Recommendations")
        search = next(widget for widget in app.text_input if "search" in widget.label.lower())
        search.set_value("zzzx_no_such_product_8d6e").run(timeout=60)
        self.assert_healthy(app)
        self.assertTrue(len(app.info) + len(app.warning) > 0)

    def test_customer_filter_handles_empty_selection(self):
        app = self.app("Customer Intelligence")
        app.multiselect[0].set_value([]).run(timeout=60)
        self.assert_healthy(app)
        self.assertTrue(any("risk category" in item.value for item in app.info))
        self.assertEqual(len(app.selectbox), 0)

    def test_sentiment_rejects_blank_input(self):
        app = self.app("Sentiment Analysis")
        app.button[0].click().run(timeout=60)
        self.assert_healthy(app)
        self.assertTrue(any("Enter a review" in item.value for item in app.warning))

    def test_sentiment_model_inference(self):
        app = self.app("Sentiment Analysis")
        app.text_area[0].set_value("Excellent quality, perfect fit. I love this product!")
        app.button[0].click().run(timeout=60)
        self.assert_healthy(app)
        self.assertTrue(any("Predicted sentiment:" in item.value for item in app.success))
        self.assertGreaterEqual(len(app.get("vega_lite_chart")), 3)

    def test_recommendation_count_changes_results(self):
        app = self.app("Product Recommendations")
        app.slider[0].set_value(10).run(timeout=60)
        self.assert_healthy(app)
        results = app.dataframe[0].value
        self.assertEqual(len(results), 10)
        self.assertEqual(results["rank"].tolist(), list(range(1, 11)))
        self.assertTrue(results["similarity"].between(0, 1).all())

    def test_forecast_can_switch_to_cumulative_view(self):
        app = self.app("Revenue Forecasting")
        app.radio[0].set_value("Cumulative revenue").run(timeout=60)
        self.assert_healthy(app)
        self.assertTrue(any(item.value == "Cumulative revenue" for item in app.subheader))

    def test_churn_threshold_changes_decision_metrics(self):
        app = self.app("Model Lab")
        app.slider[0].set_value(0.5).run(timeout=60)
        self.assert_healthy(app)
        metrics = {metric.label: metric.value for metric in app.metric}
        # Independent reference counts: TP 822 + FP 608 at probability >= 0.5.
        self.assertEqual(metrics["Flagged customers"], "1,430")
        self.assertEqual(metrics["Precision"], "57.5%")
        self.assertEqual(metrics["Recall"], "75.5%")


if __name__ == "__main__":
    unittest.main()
