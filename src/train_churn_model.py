
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve
)


def train_churn_model():

    print("\nStarting Customer Churn Model V2...")
    print("Using 11 features including customer reviews.")

    # --------------------------------------------------
    # 1. Project paths
    # --------------------------------------------------

    BASE_DIR = Path(__file__).resolve().parent.parent

    data_file = (
        BASE_DIR / "data" / "processed" / "churn_dataset.csv"
    )

    model_dir = BASE_DIR / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    output_dir = BASE_DIR / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    model_file = model_dir / "churn_model.pkl"

    # --------------------------------------------------
    # 2. Load dataset
    # --------------------------------------------------

    if not data_file.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_file}"
        )

    df = pd.read_csv(data_file)

    df["Snapshot_Date"] = pd.to_datetime(
        df["Snapshot_Date"]
    )

    print("\nDataset Shape:", df.shape)

    # --------------------------------------------------
    # 3. Select 11 features
    # --------------------------------------------------

    features = [
        "Frequency",
        "Monetary",
        "Average_Order_Value",
        "Average_Freight",
        "Average_Item_Count",
        "Average_Payment_Installments",
        "Recency",
        "Average_Review_Score",
        "Review_Count",
        "Low_Review_Count",
        "Positive_Review_Count"
    ]

    required_columns = features + [
        "Repeat_Purchase",
        "Snapshot_Date",
        "customer_unique_id"
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"Missing column: {column}"
            )

    df = df.dropna(
        subset=features + [
            "Repeat_Purchase",
            "Snapshot_Date"
        ]
    ).copy()

    X = df[features].astype(float)

    y = df["Repeat_Purchase"].astype(int)

    # --------------------------------------------------
    # 4. Chronological data split
    # --------------------------------------------------

    snapshot_dates = sorted(
        df["Snapshot_Date"].unique()
    )

    if len(snapshot_dates) < 6:
        raise ValueError(
            "Not enough snapshot dates for splitting."
        )

    test_dates = snapshot_dates[-3:]
    validation_dates = snapshot_dates[-5:-3]
    train_dates = snapshot_dates[:-5]

    train_mask = df["Snapshot_Date"].isin(train_dates)
    validation_mask = df["Snapshot_Date"].isin(validation_dates)
    test_mask = df["Snapshot_Date"].isin(test_dates)

    X_train = X.loc[train_mask]
    X_validation = X.loc[validation_mask]
    X_test = X.loc[test_mask]

    y_train = y.loc[train_mask]
    y_validation = y.loc[validation_mask]
    y_test = y.loc[test_mask]

    print("\nTraining Period:")
    print(train_dates[0], "to", train_dates[-1])

    print("\nValidation Period:")
    print(validation_dates[0], "to", validation_dates[-1])

    print("\nTesting Period:")
    print(test_dates[0], "to", test_dates[-1])

    print("\nTraining Records:", len(X_train))
    print("Validation Records:", len(X_validation))
    print("Testing Records:", len(X_test))

    print("\nTraining Target Distribution:")
    print(y_train.value_counts())

    print("\nValidation Target Distribution:")
    print(y_validation.value_counts())

    print("\nTesting Target Distribution:")
    print(y_test.value_counts())

    if (
        y_train.nunique() < 2
        or y_validation.nunique() < 2
        or y_test.nunique() < 2
    ):
        raise ValueError(
            "One split contains only one target class."
        )

    # --------------------------------------------------
    # 5. Train Random Forest
    # --------------------------------------------------

    print("\nTraining Random Forest V2...")

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=10,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    model.fit(
        X_train,
        y_train
    )

    print("Training completed!")

    # --------------------------------------------------
    # 6. Tune threshold using validation data
    # --------------------------------------------------

    validation_probabilities = model.predict_proba(
        X_validation
    )[:, 1]

    precision, recall, thresholds = precision_recall_curve(
        y_validation,
        validation_probabilities
    )

    f1_scores = (
        2 * precision[:-1] * recall[:-1]
        / (
            precision[:-1]
            + recall[:-1]
            + 1e-10
        )
    )

    best_index = int(np.argmax(f1_scores))

    best_threshold = float(
        thresholds[best_index]
    )

    print("\nSelected Threshold:")
    print(round(best_threshold, 4))

    print(
        "Validation F1:",
        round(float(f1_scores[best_index]), 4)
    )

    # --------------------------------------------------
    # 7. Test predictions
    # --------------------------------------------------

    test_probabilities = model.predict_proba(
        X_test
    )[:, 1]

    test_predictions = (
        test_probabilities >= best_threshold
    ).astype(int)

    # --------------------------------------------------
    # 8. Evaluate model
    # --------------------------------------------------

    print("\n====================================")
    print("CUSTOMER CHURN MODEL V2 PERFORMANCE")
    print("====================================")

    print(
        "\nAccuracy:",
        round(
            accuracy_score(y_test, test_predictions),
            4
        )
    )

    print(
        "\nROC-AUC:",
        round(
            roc_auc_score(y_test, test_probabilities),
            4
        )
    )

    print(
        "\nAverage Precision:",
        round(
            average_precision_score(y_test, test_probabilities),
            4
        )
    )

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            test_predictions,
            target_names=[
                "No Repeat Purchase",
                "Repeat Purchase"
            ],
            zero_division=0
        )
    )

    print("\nConfusion Matrix:")

    print(
        confusion_matrix(
            y_test,
            test_predictions
        )
    )

    # --------------------------------------------------
    # 9. Top 10% ranking analysis
    # --------------------------------------------------

    ranking_data = pd.DataFrame({
        "Actual": y_test.to_numpy(),
        "Probability": test_probabilities
    })

    ranking_data = ranking_data.sort_values(
        "Probability",
        ascending=False
    )

    top_count = max(
        1,
        int(len(ranking_data) * 0.10)
    )

    top_customers = ranking_data.head(top_count)

    total_repeat = ranking_data["Actual"].sum()

    captured_repeat = top_customers["Actual"].sum()

    overall_rate = ranking_data["Actual"].mean()

    top_rate = top_customers["Actual"].mean()

    capture_rate = (
        captured_repeat / total_repeat * 100
        if total_repeat > 0 else 0
    )

    lift = (
        top_rate / overall_rate
        if overall_rate > 0 else 0
    )

    print("\n====================================")
    print("TOP 10% CUSTOMER RANKING ANALYSIS")
    print("====================================")

    print("Test Customers:", len(ranking_data))
    print("Actual Repeat Purchasers:", total_repeat)

    print(
        "Overall Repeat Rate:",
        round(overall_rate * 100, 3), "%"
    )

    print("Top 10% Customers:", top_count)
    print("Repeat Purchasers Captured:", captured_repeat)

    print(
        "Top 10% Repeat Rate:",
        round(top_rate * 100, 3), "%"
    )

    print(
        "Repeat Purchasers Captured:",
        round(capture_rate, 2), "%"
    )

    print("Lift:", round(lift, 2), "x")

    # --------------------------------------------------
    # 10. Feature importance
    # --------------------------------------------------

    importance = pd.DataFrame({
        "Feature": features,
        "Importance": model.feature_importances_
    })

    importance = importance.sort_values(
        by="Importance",
        ascending=False
    )

    print("\nFeature Importance:")

    print(
        importance.to_string(index=False)
    )

    # --------------------------------------------------
    # 11. Save model package
    # --------------------------------------------------

    model_package = {
        "model": model,
        "features": features,
        "threshold": best_threshold
    }

    joblib.dump(
        model_package,
        model_file
    )

    print("\nModel saved:", model_file)

    # --------------------------------------------------
    # 12. Save test predictions
    # --------------------------------------------------

    results = df.loc[
        test_mask,
        [
            "customer_unique_id",
            "Snapshot_Date",
            "Repeat_Purchase",
            "Churn"
        ]
    ].copy()

    results["Predicted_Repeat_Purchase"] = (
        test_predictions
    )

    results["Repeat_Purchase_Probability"] = (
        test_probabilities
    )

    results["Churn_Probability"] = (
        1 - test_probabilities
    )

    results_file = (
        output_dir / "churn_model_predictions.csv"
    )

    results.to_csv(
        results_file,
        index=False
    )

    print("\nPredictions saved:", results_file)

    print("\n====================================")
    print("MODEL V2 TRAINING COMPLETED")
    print("====================================")


if __name__ == "__main__":
    train_churn_model()
