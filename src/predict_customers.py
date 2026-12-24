
import pandas as pd
import joblib
from pathlib import Path


def predict_customers():

    print("Starting Customer Churn Predictions...")

    # Project directory
    BASE_DIR = Path(__file__).resolve().parent.parent

    # File paths
    data_file = BASE_DIR / "data" / "processed" / "churn_dataset.csv"
    model_file = BASE_DIR / "outputs" / "churn_model.pkl"

    # Load customer data
    df = pd.read_csv(data_file)

    # Load trained model
    model = joblib.load(model_file)

    # Features used during training
    X = df[["Frequency", "Monetary"]]

    # Predict churn class
    predictions = model.predict(X)

    # Predict churn probability
    probabilities = model.predict_proba(X)[:, 1]

    # Create results
    results = df.copy()

    results["Predicted_Churn"] = predictions
    results["Churn_Probability"] = probabilities.round(4)

    # Add risk labels
    results["Risk_Level"] = results["Churn_Probability"].apply(
        lambda probability:
        "High Risk" if probability >= 0.70
        else "Medium Risk" if probability >= 0.40
        else "Low Risk"
    )

    # Sort by highest predicted risk
    results = results.sort_values(
        by="Churn_Probability",
        ascending=False
    )

    # Save predictions
    output_dir = BASE_DIR / "outputs"
    output_dir.mkdir(exist_ok=True)

    output_file = output_dir / "customer_churn_predictions.csv"

    results.to_csv(output_file, index=False)

    # Display summary
    print("\nPrediction Summary:")

    print("\nRisk Level Distribution:")
    print(results["Risk_Level"].value_counts())

    print("\nTop 10 High-Risk Customers:")

    print(
        results[
            [
                "customer_unique_id",
                "Frequency",
                "Monetary",
                "Churn_Probability",
                "Risk_Level"
            ]
        ].head(10).to_string(index=False)
    )

    print("\nCustomer predictions completed successfully!")
    print("Saved:", output_file)


if __name__ == "__main__":
    predict_customers()
