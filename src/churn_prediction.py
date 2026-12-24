
import pandas as pd
from pathlib import Path


def prepare_churn_data():

    print("Starting 180-Day Churn Dataset Preparation with Review Features...")

    # --------------------------------------------------
    # 1. Project paths
    # --------------------------------------------------

    BASE_DIR = Path(__file__).resolve().parent.parent
    data_dir = BASE_DIR / "data" / "processed"

    orders_file = data_dir / "orders_clean.csv"
    customers_file = data_dir / "customers_clean.csv"
    items_file = data_dir / "order_items_clean.csv"
    payments_file = data_dir / "payments_clean.csv"
    reviews_file = data_dir / "reviews_clean.csv"

    # --------------------------------------------------
    # 2. Load datasets
    # --------------------------------------------------

    orders = pd.read_csv(orders_file)
    customers = pd.read_csv(customers_file)
    items = pd.read_csv(items_file)
    payments = pd.read_csv(payments_file)
    reviews = pd.read_csv(reviews_file)

    print("Orders:", len(orders))
    print("Order items:", len(items))
    print("Payments:", len(payments))
    print("Reviews:", len(reviews))

    # --------------------------------------------------
    # 3. Prepare order and customer information
    # --------------------------------------------------

    orders["order_purchase_timestamp"] = pd.to_datetime(
        orders["order_purchase_timestamp"],
        errors="coerce"
    )

    orders = orders.dropna(
        subset=["order_purchase_timestamp", "order_id"]
    )

    if "order_status" in orders.columns:
        orders = orders[
            orders["order_status"] == "delivered"
        ].copy()

    customers = customers[
        ["customer_id", "customer_unique_id"]
    ].drop_duplicates(subset=["customer_id"])

    orders = orders.merge(
        customers,
        on="customer_id",
        how="inner"
    )

    orders = orders.dropna(
        subset=["customer_unique_id"]
    )

    # --------------------------------------------------
    # 4. Prepare order item features
    # --------------------------------------------------

    items["price"] = pd.to_numeric(
        items["price"],
        errors="coerce"
    ).fillna(0)

    items["freight_value"] = pd.to_numeric(
        items["freight_value"],
        errors="coerce"
    ).fillna(0)

    item_features = items.groupby("order_id").agg(
        Item_Count=("order_item_id", "count"),
        Order_Item_Value=("price", "sum"),
        Freight_Value=("freight_value", "sum")
    ).reset_index()

    # --------------------------------------------------
    # 5. Prepare payment features
    # --------------------------------------------------

    payments["payment_value"] = pd.to_numeric(
        payments["payment_value"],
        errors="coerce"
    ).fillna(0)

    payments["payment_installments"] = pd.to_numeric(
        payments["payment_installments"],
        errors="coerce"
    ).fillna(0)

    payment_features = payments.groupby("order_id").agg(
        Payment_Value=("payment_value", "sum"),
        Payment_Installments=("payment_installments", "max")
    ).reset_index()

    # --------------------------------------------------
    # 6. Combine order-level information
    # --------------------------------------------------

    orders = orders.merge(
        item_features,
        on="order_id",
        how="left"
    )

    orders = orders.merge(
        payment_features,
        on="order_id",
        how="left"
    )

    numeric_columns = [
        "Item_Count",
        "Order_Item_Value",
        "Freight_Value",
        "Payment_Value",
        "Payment_Installments"
    ]

    orders[numeric_columns] = orders[numeric_columns].fillna(0)

    orders = orders.sort_values(
        "order_purchase_timestamp"
    ).reset_index(drop=True)

    # --------------------------------------------------
    # 7. Prepare historical review information
    # --------------------------------------------------

    reviews["review_creation_date"] = pd.to_datetime(
        reviews["review_creation_date"],
        errors="coerce"
    )

    reviews["review_score"] = pd.to_numeric(
        reviews["review_score"],
        errors="coerce"
    )

    reviews = reviews.dropna(
        subset=["order_id", "review_creation_date", "review_score"]
    )

    # Connect each review to its customer
    review_data = reviews.merge(
        orders[
            [
                "order_id",
                "customer_unique_id",
                "order_purchase_timestamp"
            ]
        ],
        on="order_id",
        how="inner"
    )

    review_data = review_data.dropna(
        subset=["customer_unique_id"]
    )

    print(
        "\nReviews connected to customers:",
        len(review_data)
    )

    # --------------------------------------------------
    # 8. Create monthly snapshots
    # --------------------------------------------------

    snapshot_dates = pd.date_range(
        start="2017-04-01",
        end="2018-06-01",
        freq="MS"
    )

    datasets = []

    max_order_date = orders["order_purchase_timestamp"].max()

    print("\nLatest purchase date:", max_order_date)

    # --------------------------------------------------
    # 9. Calculate historical customer behaviour
    # --------------------------------------------------

    for snapshot_date in snapshot_dates:

        # Historical observation window: 180 days
        observation_start = (
            snapshot_date - pd.Timedelta(days=180)
        )

        # Future prediction window: 180 days
        prediction_end = (
            snapshot_date + pd.Timedelta(days=180)
        )

        # Require complete future observation period
        if prediction_end > max_order_date:
            print(
                f"Skipped: {snapshot_date.date()} "
                "- insufficient future data"
            )
            continue

        historical_orders = orders[
            (
                orders["order_purchase_timestamp"]
                >= observation_start
            )
            &
            (
                orders["order_purchase_timestamp"]
                < snapshot_date
            )
        ].copy()

        future_orders = orders[
            (
                orders["order_purchase_timestamp"]
                >= snapshot_date
            )
            &
            (
                orders["order_purchase_timestamp"]
                < prediction_end
            )
        ].copy()

        if historical_orders.empty:
            continue

        # --------------------------------------------------
        # 10. Customer-level purchase features
        # --------------------------------------------------

        customer_features = historical_orders.groupby(
            "customer_unique_id"
        ).agg(
            Frequency=("order_id", "nunique"),
            Last_Purchase=("order_purchase_timestamp", "max"),
            Monetary=("Payment_Value", "sum"),
            Average_Order_Value=("Payment_Value", "mean"),
            Average_Freight=("Freight_Value", "mean"),
            Average_Item_Count=("Item_Count", "mean"),
            Average_Payment_Installments=(
                "Payment_Installments",
                "mean"
            )
        ).reset_index()

        customer_features["Recency"] = (
            snapshot_date
            - customer_features["Last_Purchase"]
        ).dt.days

        # --------------------------------------------------
        # 11. Customer review features
        # --------------------------------------------------

        historical_reviews = review_data[
            (
                review_data["review_creation_date"]
                >= observation_start
            )
            &
            (
                review_data["review_creation_date"]
                < snapshot_date
            )
            &
            (
                review_data["order_purchase_timestamp"]
                < snapshot_date
            )
        ].copy()

        historical_reviews["Low_Review"] = (
            historical_reviews["review_score"] <= 2
        ).astype(int)

        historical_reviews["Positive_Review"] = (
            historical_reviews["review_score"] >= 4
        ).astype(int)

        review_features = historical_reviews.groupby(
            "customer_unique_id"
        ).agg(
            Average_Review_Score=("review_score", "mean"),
            Review_Count=("review_score", "count"),
            Low_Review_Count=("Low_Review", "sum"),
            Positive_Review_Count=("Positive_Review", "sum")
        ).reset_index()

        customer_features = customer_features.merge(
            review_features,
            on="customer_unique_id",
            how="left"
        )

        # No historical reviews: score and counts are 0
        review_columns = [
            "Average_Review_Score",
            "Review_Count",
            "Low_Review_Count",
            "Positive_Review_Count"
        ]

        customer_features[review_columns] = (
            customer_features[review_columns].fillna(0)
        )

        customer_features["Average_Review_Score"] = (
            customer_features["Average_Review_Score"].round(2)
        )

        # --------------------------------------------------
        # 12. Create 180-day repeat purchase target
        # --------------------------------------------------

        future_customers = set(
            future_orders["customer_unique_id"].unique()
        )

        customer_features["Repeat_Purchase"] = (
            customer_features["customer_unique_id"]
            .isin(future_customers)
            .astype(int)
        )

        customer_features["Churn"] = (
            1 - customer_features["Repeat_Purchase"]
        )

        customer_features["Snapshot_Date"] = snapshot_date

        customer_features = customer_features.drop(
            columns=["Last_Purchase"]
        )

        datasets.append(customer_features)

        print(
            f"Completed: {snapshot_date.date()} | "
            f"Customers: {len(customer_features)} | "
            f"Repeat: {customer_features['Repeat_Purchase'].sum()} | "
            f"Reviews: {customer_features['Review_Count'].sum()}"
        )

    # --------------------------------------------------
    # 13. Combine monthly datasets
    # --------------------------------------------------

    if not datasets:
        raise ValueError("No snapshot datasets were generated.")

    churn_data = pd.concat(
        datasets,
        ignore_index=True
    )

    # --------------------------------------------------
    # 14. Save separate 180-day dataset
    # --------------------------------------------------

    output_file = data_dir / "churn_dataset_180day.csv"

    churn_data.to_csv(
        output_file,
        index=False
    )

    # --------------------------------------------------
    # 15. Display results
    # --------------------------------------------------

    print("\n======================================")
    print("180-DAY CHURN DATASET CREATED")
    print("======================================")

    print("\nDataset Shape:", churn_data.shape)

    print("\nColumns:")
    print(churn_data.columns.tolist())

    print("\nSnapshot Dates:")
    print(
        sorted(
            churn_data["Snapshot_Date"].astype(str).unique()
        )
    )

    print("\nRepeat Purchase Distribution:")
    print(
        churn_data["Repeat_Purchase"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

    print("\nChurn Distribution:")
    print(
        churn_data["Churn"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

    print("\nReview Feature Summary:")
    print(
        churn_data[
            [
                "Average_Review_Score",
                "Review_Count",
                "Low_Review_Count",
                "Positive_Review_Count"
            ]
        ].describe().round(2)
    )

    print("\nMissing Values:")
    print(churn_data.isnull().sum())

    print("\nSaved:", output_file)


if __name__ == "__main__":
    prepare_churn_data()
