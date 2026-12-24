
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)


BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


MODELS = [
    {
        "name": "90-Day RF Baseline",
        "file": "churn_model_predictions_baseline.csv",
        "window": 90,
        "algorithm": "Random Forest",
        "features": 7
    },
    {
        "name": "90-Day RF Review V2",
        "file": "churn_model_predictions_v2.csv",
        "window": 90,
        "algorithm": "Random Forest",
        "features": 11
    },
    {
        "name": "180-Day RF Baseline",
        "file": "churn_model_predictions_180day_baseline.csv",
        "window": 180,
        "algorithm": "Random Forest",
        "features": 7
    },
    {
        "name": "180-Day RF Review V2",
        "file": "churn_model_predictions_180day.csv",
        "window": 180,
        "algorithm": "Random Forest",
        "features": 11
    },
    {
        "name": "180-Day XGBoost",
        "file": "xgboost_churn_predictions_180day.csv",
        "window": 180,
        "algorithm": "XGBoost",
        "features": 7
    },
    {
        "name": "180-Day RF Tuned",
        "file": "churn_model_predictions_180day_tuned.csv",
        "window": 180,
        "algorithm": "Tuned Random Forest",
        "features": 7
    }
]


results = []

print("\nCUSTOMER CHURN MODEL COMPARISON")
print("=" * 55)


for model in MODELS:

    file_path = OUTPUT_DIR / model["file"]

    if not file_path.exists():
        print(f"Skipping missing file: {model['file']}")
        continue

    df = pd.read_csv(file_path)

    required_columns = [
        "Repeat_Purchase",
        "Predicted_Repeat_Purchase",
        "Repeat_Purchase_Probability"
    ]

    if not all(column in df.columns for column in required_columns):
        print(f"Skipping invalid file: {model['file']}")
        continue

    y_true = df["Repeat_Purchase"]
    y_pred = df["Predicted_Repeat_Purchase"]
    y_prob = df["Repeat_Purchase_Probability"]

    # Top 10% customer targeting
    top_count = max(1, int(len(df) * 0.10))

    top_customers = (
        df.sort_values(
            "Repeat_Purchase_Probability",
            ascending=False
        ).head(top_count)
    )

    total_repeat = y_true.sum()
    captured_repeat = top_customers["Repeat_Purchase"].sum()

    top_capture = (
        captured_repeat / total_repeat
        if total_repeat > 0 else 0
    )

    overall_rate = y_true.mean()
    top_repeat_rate = top_customers["Repeat_Purchase"].mean()

    lift = (
        top_repeat_rate / overall_rate
        if overall_rate > 0 else 0
    )

    result = {
        "Model": model["name"],
        "Prediction_Window_Days": model["window"],
        "Algorithm": model["algorithm"],
        "Features": model["features"],
        "Test_Customers": len(df),
        "Repeat_Customers": int(total_repeat),
        "Repeat_Rate_Percent": round(overall_rate * 100, 3),
        "Accuracy": round(accuracy_score(y_true, y_pred), 4),
        "Precision": round(
            precision_score(y_true, y_pred, zero_division=0), 4
        ),
        "Recall": round(
            recall_score(y_true, y_pred, zero_division=0), 4
        ),
        "F1_Score": round(
            f1_score(y_true, y_pred, zero_division=0), 4
        ),
        "ROC_AUC": round(roc_auc_score(y_true, y_prob), 4),
        "Average_Precision": round(
            average_precision_score(y_true, y_prob), 4
        ),
        "Top_10_Capture_Percent": round(top_capture * 100, 2),
        "Top_10_Lift": round(lift, 2)
    }

    results.append(result)

    print(f"\nModel: {model['name']}")
    print(f"ROC-AUC: {result['ROC_AUC']}")
    print(f"Average Precision: {result['Average_Precision']}")
    print(f"F1 Score: {result['F1_Score']}")
    print(f"Top 10% Capture: {result['Top_10_Capture_Percent']}%")
    print(f"Top 10% Lift: {result['Top_10_Lift']}x")


if not results:
    raise ValueError("No valid model prediction files were found.")


comparison = pd.DataFrame(results)

# Save comparison report
report_path = OUTPUT_DIR / "churn_model_comparison.csv"
comparison.to_csv(report_path, index=False)

# Compare only 180-day models in the primary chart
comparison_180 = comparison[
    comparison["Prediction_Window_Days"] == 180
].copy()

if not comparison_180.empty:

    comparison_180 = comparison_180.sort_values(
        "Top_10_Capture_Percent",
        ascending=False
    )

    plt.figure(figsize=(11, 6))

    plt.bar(
        comparison_180["Model"],
        comparison_180["Top_10_Capture_Percent"]
    )

    plt.title("180-Day Churn Models - Top 10% Customer Capture")
    plt.xlabel("Model")
    plt.ylabel("Top 10% Capture (%)")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()

    chart_path = OUTPUT_DIR / "churn_model_comparison.png"
    plt.savefig(chart_path, dpi=300)
    plt.close()

print("\n" + "=" * 55)
print("MODEL COMPARISON COMPLETED")
print("=" * 55)

print("\nComparison Report:")
print(report_path)

print("\nComparison Chart:")
print(OUTPUT_DIR / "churn_model_comparison.png")

print("\nFinal Comparison:")
print(
    comparison[
        [
            "Model",
            "Prediction_Window_Days",
            "ROC_AUC",
            "Average_Precision",
            "F1_Score",
            "Top_10_Capture_Percent",
            "Top_10_Lift"
        ]
    ].to_string(index=False)
)
