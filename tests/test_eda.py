import tempfile
import unittest
from pathlib import Path
from eda_pipeline import detect_outliers_iqr, generate_business_dataset, run_eda


class TestEDAPipeline(unittest.TestCase):
    def test_dataset_shape_and_columns(self):
        df = generate_business_dataset(n_rows=100, seed=7)
        self.assertEqual(len(df), 100)
        self.assertIn("revenue_usd", df.columns)
        self.assertEqual(int(df.isna().sum().sum()), 0)

    def test_outlier_detection_catches_injected_anomalies(self):
        df = generate_business_dataset(n_rows=200, seed=42)
        outliers = detect_outliers_iqr(df)
        self.assertGreaterEqual(outliers["marketing_spend"]["count"], 1)
        self.assertGreaterEqual(outliers["support_tickets"]["count"], 1)

    def test_run_eda_generates_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            report = run_eda(output_dir=out)
            self.assertEqual(report["rows"], 300)
            self.assertTrue((out / "eda_report.json").exists())
            self.assertTrue((out / "correlation_heatmap.png").exists())
            self.assertTrue((out / "distributions.png").exists())


if __name__ == "__main__":
    unittest.main()
