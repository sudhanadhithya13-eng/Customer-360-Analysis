
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)


def tune_random_forest():

    print("\nStarting Random Forest Hyperparameter Tuning...")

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
    df["Snapshot_Date"] = pd.to_datetime(df["Snapshot_Date"])

    print("\nDataset Shape:", df.shape)

    # 3. Features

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

    X_train = train[features]
    y_train = train["Repeat_Purchase"]

    X_val = validation[features]
    y_val = validation["Repeat_Purchase"]

    X_test = test[features]
    y_test = test["Repeat_Purchase"]

    print("\nTraining:", len(train))
    print("Validation:", len(validation))
    print("Testing:", len(test))

    # 5. Hyperparameter combinations

    configurations = [
        {
            "n_estimators": 200,
            "max_depth": 8,
            "min_samples_leaf": 5
        },
        {
            "n_estimators": 300,
            "max_depth": 8,
            "min_samples_leaf": 5
        },
        {
            "n_estimators": 200,
            "max_depth": 12,
            "min_samples_leaf": 5
        },
        {
            "n_estimators": 300,
            "max_depth": 12,
            "min_samples_leaf": 5
        },
        {
            "n_estimators": 200,
            "max_depth": 10,
            "min_samples_leaf": 10
        },
        {
            "n_estimators": 300,
            "max_depth": 10,
            "min_samples_leaf": 10
        }
    ]

    results = []

    best_f1 = -1
    best_model = None
    best_config = None
    best_threshold = 0.5

    # 6. Train and evaluate each configuration on validation

    for index, config in enumerate(configurations, start=1):

        print("\n--------------------------------------")
        print("Configuration:", index)
        print(config)
        print("--------------------------------------")

        model = RandomForestClassifier(
            n_estimators=config["n_estimators"],
            max_depth=config["max_depth"],
            min_samples_split=10,
            min_samples_leaf=config["min_samples_leaf"],
            class_weight="balanced",
            random_state=42,
            n_jobs=2
        )

        model.fit(X_train, y_train)

        val_probabilities = model.predict_proba(X_val)[:, 1]

        current_best_f1 = -1
        current_threshold = 0.5

        for threshold in np.arange(0.05, 0.96, 0.01):

            val_predictions = (
                val_probabilities >= threshold
            ).astype(int)

            score = f1_score(
                y_val,
                val_predictions,
                zero_division=0
            )

            if score > current_best_f1:
                current_best_f1 = score
                current_threshold = threshold

        val_predictions = (
            val_probabilities >= current_threshold
        ).astype(int)

        val_precision = precision_score(
            y_val,
            val_predictions,
            zero_division=0
        )

        val_recall = recall_score(
            y_val,
            val_predictions,
            zero_division=0
        )

        val_ap = average_precision_score(
            y_val,
            val_probabilities
        )

        print("Best Threshold:", round(current_threshold, 4))
        print("Validation F1:", round(current_best_f1, 4))
        print("Validation Precision:", round(val_precision, 4))
        print("Validation Recall:", round(val_recall, 4))
        print("Validation Average Precision:", round(val_ap, 4))

        results.append({
            **config,
            "Threshold": current_threshold,
            "Validation_F1": current_best_f1,
            "Validation_Precision": val_precision,
            "Validation_Recall": val_recall,
            "Validation_AP": val_ap
        })

        if current_best_f1 > best_f1:
            best_f1 = current_best_f1
            best_model = model
            best_config = config
            best_threshold = current_threshold

    # 7. Show tuning results

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "Validation_F1",
        ascending=False
    )

    print("\n======================================")
    print("HYPERPARAMETER TUNING RESULTS")
    print("======================================")

    print(results_df.to_string(index=False))

    # 8. Evaluate selected model on test data

    print("\n======================================")
    print("BEST MODEL TEST RESULTS")
    print("======================================")

    print("Best Configuration:", best_config)
    print("Selected Threshold:", round(best_threshold, 4))

    test_probabilities = best_model.predict_proba(X_test)[:, 1]

    test_predictions = (
        test_probabilities >= best_threshold
    ).astype(int)

    accuracy = accuracy_score(y_test, test_predictions)

    precision = precision_score(
        y_test, test_predictions, zero_division=0
    )

    recall = recall_score(
        y_test, test_predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, test_predictions, zero_division=0
    )

    roc_auc = roc_auc_score(y_test, test_probabilities)

    avg_precision = average_precision_score(
        y_test, test_probabilities
    )

    print("\nAccuracy:", round(accuracy, 4))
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
    print(confusion_matrix(y_test, test_predictions))

    # 9. Top 10% ranking analysis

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

    top_count = max(1, int(len(ranking) * 0.10))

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
    print("Overall Repeat Rate:", round(overall_rate * 100, 2), "%")
    print("Top 10% Repeat Rate:", round(top_rate * 100, 2), "%")
    print("Capture Rate:", round(capture_rate * 100, 2), "%")
    print("Lift:", round(lift, 2), "x")

    # 10. Feature importance

    importance = pd.DataFrame({
        "Feature": features,
        "Importance": best_model.feature_importances_
    })

    importance = importance.sort_values(
        "Importance",
        ascending=False
    )

    print("\nFeature Importance:")
    print(importance.to_string(index=False))

    # 11. Save selected model

    model_package = {
        "model": best_model,
        "features": features,
        "threshold": best_threshold,
        "prediction_window_days": 180,
        "algorithm": "Random Forest Tuned",
        "best_config": best_config
    }

    model_file = (
        model_dir / "churn_model_180day_tuned.pkl"
    )

    joblib.dump(model_package, model_file)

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
        output_dir / "churn_model_predictions_180day_tuned.csv"
    )

    predictions.to_csv(
        predictions_file,
        index=False
    )

    # 13. Save tuning results

    tuning_file = (
        output_dir / "randomforest_tuning_results_180day.csv"
    )

    results_df.to_csv(
        tuning_file,
        index=False
    )

    importance_file = (
        output_dir / "churn_feature_importance_180day_tuned.csv"
    )

    importance.to_csv(
        importance_file,
        index=False
    )

    # 14. Completion

    print("\n======================================")
    print("RANDOM FOREST TUNING COMPLETED")
    print("======================================")

    print("\nSaved Model:", model_file)
    print("Saved Predictions:", predictions_file)
    print("Saved Tuning Results:", tuning_file)
    print("Saved Feature Importance:", importance_file)


if __name__ == "__main__":
    tune_random_forest()
