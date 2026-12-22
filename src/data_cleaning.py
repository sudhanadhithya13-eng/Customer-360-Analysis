
import pandas as pd
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parents[1]

# Input and output folders
RAW_DIR = BASE_DIR / "data" / "olist"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Load datasets
customers = pd.read_csv(RAW_DIR / "olist_customers_dataset.csv")
orders = pd.read_csv(RAW_DIR / "olist_orders_dataset.csv")
items = pd.read_csv(RAW_DIR / "olist_order_items_dataset.csv")
payments = pd.read_csv(RAW_DIR / "olist_order_payments_dataset.csv")
reviews = pd.read_csv(RAW_DIR / "olist_order_reviews_dataset.csv")
products = pd.read_csv(RAW_DIR / "olist_products_dataset.csv")

print("Starting data cleaning...")

# 1. Remove duplicate records
customers = customers.drop_duplicates()
orders = orders.drop_duplicates()
items = items.drop_duplicates()
payments = payments.drop_duplicates()
reviews = reviews.drop_duplicates()
products = products.drop_duplicates()

# 2. Convert order dates into datetime format
date_columns = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date"
]

for column in date_columns:
    orders[column] = pd.to_datetime(
        orders[column], errors="coerce"
    )

# 3. Convert review dates
reviews["review_creation_date"] = pd.to_datetime(
    reviews["review_creation_date"], errors="coerce"
)

reviews["review_answer_timestamp"] = pd.to_datetime(
    reviews["review_answer_timestamp"], errors="coerce"
)

# 4. Handle missing product categories
products["product_category_name"] = (
    products["product_category_name"].fillna("unknown")
)

# 5. Handle missing product measurements
measurement_columns = [
    "product_weight_g",
    "product_length_cm",
    "product_height_cm",
    "product_width_cm"
]

for column in measurement_columns:
    products[column] = products[column].fillna(
        products[column].median()
    )

# 6. Save cleaned datasets
datasets = {
    "customers_clean.csv": customers,
    "orders_clean.csv": orders,
    "order_items_clean.csv": items,
    "payments_clean.csv": payments,
    "reviews_clean.csv": reviews,
    "products_clean.csv": products
}

for filename, df in datasets.items():
    df.to_csv(PROCESSED_DIR / filename, index=False)
    print(f"Saved: {filename}")

print("\nData cleaning completed successfully!")

print("\nCleaned dataset information:")

for filename, df in datasets.items():
    print(filename, ":", df.shape)

print("\nProcessed files location:", PROCESSED_DIR)
