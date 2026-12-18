import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


def generate_business_dataset(n_rows: int = 300, seed: int = 42) -> pd.DataFrame:
    """Generate a reproducible multivariate business dataset with injected outliers."""
    rng = np.random.default_rng(seed)
    marketing_spend = rng.normal(loc=5000, scale=1200, size=n_rows).clip(500, None)
    session_duration = rng.normal(loc=6.5, scale=2.0, size=n_rows).clip(0.5, None)
    support_tickets = rng.poisson(lam=2.2, size=n_rows)
    revenue = (
        2.4 * marketing_spend
        + 850 * session_duration
        - 420 * support_tickets
        + rng.normal(0, 1500, size=n_rows)
    )
    churn_risk = (
        1 / (1 + np.exp(-(0.45 * support_tickets - 0.35 * session_duration + 0.5)))
    ).round(4)

    df = pd.DataFrame({
        "marketing_spend": np.round(marketing_spend, 2),
        "session_duration_min": np.round(session_duration, 2),
        "support_tickets": support_tickets,
        "revenue_usd": np.round(revenue, 2),
        "churn_risk_score": churn_risk,
    })

    # Inject a few realistic anomalies for outlier detection
    df.loc[5, "marketing_spend"] = 18500.00
    df.loc[18, "revenue_usd"] = 48000.00
    df.loc[42, "support_tickets"] = 14
    return df


def detect_outliers_iqr(df: pd.DataFrame) -> dict:
    """Detect outliers per numeric column using the 1.5 * IQR rule."""
    outliers = {}
    for col in df.select_dtypes(include=[np.number]).columns:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        mask = (df[col] < lower) | (df[col] > upper)
        outliers[col] = {
            "count": int(mask.sum()),
            "lower_bound": round(float(lower), 4),
            "upper_bound": round(float(upper), 4),
            "indices": df.index[mask].tolist(),
        }
    return outliers


def run_eda(output_dir: Path = Path("outputs")) -> dict:
    """Run full EDA pipeline, save plots and JSON summary, and return report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    df = generate_business_dataset()

    corr = df.corr(numeric_only=True)
    outliers = detect_outliers_iqr(df)
    summary = df.describe().round(4).to_dict()

    # Plot correlation heatmap
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="YlGnBu", square=True)
    plt.title("Multivariate Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig(output_dir / "correlation_heatmap.png", dpi=150)
    plt.close()

    # Plot distributions
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    axes = axes.flatten()
    for idx, col in enumerate(df.columns):
        sns.histplot(df[col], kde=True, ax=axes[idx], color="#10B981")
        axes[idx].set_title(col)
    axes[-1].axis("off")
    plt.tight_layout()
    plt.savefig(output_dir / "distributions.png", dpi=150)
    plt.close()

    report = {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "missing_values": {k: int(v) for k, v in df.isna().sum().items()},
        "outliers_iqr": outliers,
        "summary_stats": summary,
    }
    (output_dir / "eda_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    result = run_eda()
    print(f"EDA complete: {result['rows']} rows analyzed across {len(result['columns'])} features.")
    for col, info in result["outliers_iqr"].items():
        print(f"  - {col}: {info['count']} IQR outliers")
