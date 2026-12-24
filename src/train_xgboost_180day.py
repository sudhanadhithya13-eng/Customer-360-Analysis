
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)


def train_xgboost_model():

    print("\nStarting XGBoost 180-Day Model...")

    # 1. Project paths

    BASE_DIR = Path(__file__).resolve().parent.parent

    data_file = (
        BASE_DIR / "data" / "processed"
        / "churn_dataset_180day.csv"
    )

    model_dir = BASE_DIR / "models"
    output_dir = BASE_DIR / "outputs"

    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 2. Load dataset

    df = pd.read_csv(data_file)

    df["Snapshot_Date"] = pd.to_datetime(
        df["Snapshot_Date"]
    )

    print("\nDataset Shape:", df.shape)

    # 3. Select 7 features

    features = [
        "Frequency",
        "Monetary",
        "Average_Order_Value",
        "Average_Freight",
        "Average_Item_Count",
        "Average_Payment_Installments",
        "Recency"
    ]

    # 4. Chronological split

    train = df[
        df["Snapshot_Date"] <= "2017-10-01"
    ].copy()

    validation = df[
        df["Snapshot_Date"].isin([
            pd.Timestamp("2017-11-01"),
            pd.Timestamp("2017-12-01")
        ])
    ].copy()

    test = df[
        df["Snapshot_Date"].isin([
            pd.Timestamp("2018-01-01"),
            pd.Timestamp("2018-02-01"),
            pd.Timestamp("2018-03-01")
        ])
    ].copy()

    print("\nTraining:", len(train))
    print("Validation:", len(validation))
    print("Testing:", len(test))

    X_train = train[features]
    y_train = train["Repeat_Purchase"]

    X_val = validation[features]
    y_val = validation["Repeat_Purchase"]

    X_test = test[features]
    y_test = test["Repeat_Purchase"]

    print("\nPositive Examples:")
    print("Training:", int(y_train.sum()))
    print("Validation:", int(y_val.sum()))
    print("Testing:", int(y_test.sum()))

    if any(
        data["Repeat_Purchase"].nunique() < 2
        for data in [train, validation, test]
    ):
        raise ValueError(
            "Each dataset split must contain both target classes."
        )

    # 5. Calculate class imbalance weight

    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())

    scale_pos_weight = negative_count / positive_count

    print(
        "\nScale Pos Weight:",
        round(scale_pos_weight, 2)
    )

    # 6. Train XGBoost

    print("\nTraining XGBoost Model...")

    model = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        reg_lambda=1,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=2,
        tree_method="hist"
    )

    model.fit(
        X_train,
        y_train,
        verbose=False
    )

    # 7. Select threshold using validation data

    print("\nFinding Best Threshold...")

    val_probabilities = model.predict_proba(X_val)[:, 1]

    thresholds = np.arange(0.05, 0.96, 0.01)

    best_threshold = 0.5
    best_f1 = 0

    for threshold in thresholds:

        val_predictions = (
            val_probabilities >= threshold
        ).astype(int)

        score = f1_score(
            y_val,
            val_predictions,
            zero_division=0
        )

        if score > best_f1:
            best_f1 = score
            best_threshold = threshold

    print("\nBest Threshold:", round(best_threshold, 4))
    print("Validation F1:", round(best_f1, 4))

    # 8. Evaluate test data

    print("\nEvaluating XGBoost Model...")

    test_probabilities = model.predict_proba(X_test)[:, 1]

    test_predictions = (
        test_probabilities >= best_threshold
    ).astype(int)

    accuracy = accuracy_score(y_test, test_predictions)

    precision = precision_score(
        y_test,
        test_predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        test_predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        test_predictions,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test,
        test_probabilities
    )

    avg_precision = average_precision_score(
        y_test,
        test_probabilities
    )

    print("\n======================================")
    print("XGBOOST 180-DAY MODEL RESULTS")
    print("======================================")

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC-AUC:", round(roc_auc, 4))
    print("Average Precision:", round(avg_precision, 4))

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            test_predictions,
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

    # 9. Top 10% customer ranking

    ranking = test[
        [
            "customer_unique_id",
            "Snapshot_Date",
            "Repeat_Purchase"
        ]
    ].copy()

    ranking["Repeat_Purchase_Probability"] = test_probabilities

    ranking = ranking.sort_values(
        "Repeat_Purchase_Probability",
        ascending=False
    )

    top_count = max(
        1,
        int(len(ranking) * 0.10)
    )

    top_customers = ranking.head(top_count)

    actual_repeat = int(y_test.sum())

    captured_repeat = int(
        top_customers["Repeat_Purchase"].sum()
    )

    overall_rate = y_test.mean()

    top_rate = top_customers["Repeat_Purchase"].mean()

    capture_rate = (
        captured_repeat / actual_repeat
        if actual_repeat > 0 else 0
    )

    lift = (
        top_rate / overall_rate
        if overall_rate > 0 else 0
    )

    print("\n======================================")
    print("TOP 10% CUSTOMER RANKING")
    print("======================================")

    print("Test Customers:", len(ranking))
    print("Actual Repeat Purchasers:", actual_repeat)
    print("Top 10% Customers:", top_count)
    print("Repeat Purchasers Captured:", captured_repeat)

    print(
        "Overall Repeat Rate:",
        round(overall_rate * 100, 2),
        "%"
    )

    print(
        "Top 10% Repeat Rate:",
        round(top_rate * 100, 2),
        "%"
    )

    print(
        "Capture Rate:",
        round(capture_rate * 100, 2),
        "%"
    )

    print("Lift:", round(lift, 2), "x")

    # 10. Feature importance

    importance = pd.DataFrame({
        "Feature": features,
        "Importance": model.feature_importances_
    })

    importance = importance.sort_values(
        "Importance",
        ascending=False
    )

    print("\nFeature Importance:")

    print(importance.to_string(index=False))

    # 11. Save model

    model_package = {
        "model": model,
        "features": features,
        "threshold": best_threshold,
        "prediction_window_days": 180,
        "algorithm": "XGBoost"
    }

    model_file = (
        model_dir / "xgboost_churn_model_180day.pkl"
    )

    joblib.dump(
        model_package,
        model_file
    )

    # 12. Save predictions

    predictions = test[
        [
            "customer_unique_id",
            "Snapshot_Date",
            "Repeat_Purchase",
            "Churn"
        ]
    ].copy()

    predictions["Predicted_Repeat_Purchase"] = test_predictions

    predictions["Repeat_Purchase_Probability"] = test_probabilities

    predictions["Churn_Probability"] = (
        1 - test_probabilities
    )

    predictions_file = (
        output_dir / "xgboost_churn_predictions_180day.csv"
    )

    predictions.to_csv(
        predictions_file,
        index=False
    )

    # 13. Save feature importance

    importance_file = (
        output_dir / "xgboost_feature_importance_180day.csv"
    )

    importance.to_csv(
        importance_file,
        index=False
    )

    # 14. Final message

    print("\n======================================")
    print("XGBOOST TRAINING COMPLETED")
    print("======================================")

    print("\nSaved Model:", model_file)
    print("Saved Predictions:", predictions_file)
    print("Saved Feature Importance:", importance_file)


if __name__ == "__main__":
    train_xgboost_model()
