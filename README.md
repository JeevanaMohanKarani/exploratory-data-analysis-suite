# Exploratory Data Analysis Suite

Automated EDA pipeline for multivariate business datasets: summary statistics, correlation matrices, IQR/Z-score outlier detection, and publication-ready visualizations.

## Features
- Synthetic multivariate business dataset generator (`sales`, `marketing_spend`, `customer_churn_risk`, `session_duration`, `support_tickets`)
- Descriptive statistics & missing-value audit
- Pearson correlation matrix & heatmap export (`outputs/correlation_heatmap.png`)
- IQR & Z-score outlier detection with JSON report (`outputs/eda_report.json`)
- Distribution & boxplot grid (`outputs/distributions.png`)

## Quick Start
```bash
pip install -r requirements.txt
python eda_pipeline.py
python -m unittest discover -s tests -v
```
