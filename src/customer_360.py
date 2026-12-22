
import pandas as pd
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed"

# Load cleaned datasets
customers = pd.read_csv(DATA_DIR / "customers_clean.csv")
orders = pd.read_csv(DATA_DIR / "orders_clean.csv")
items = pd.read_csv(DATA_DIR / "order_items_clean.csv")
payments = pd.read_csv(DATA_DIR / "payments_clean.csv")
reviews = pd.read_csv(DATA_DIR / "reviews_clean.csv")

print("Building Customer 360 Dataset...")

# Convert purchase date
orders["order_purchase_timestamp"] = pd.to_datetime(
    orders["order_purchase_timestamp"], errors="coerce"
)

# Keep delivered orders
orders = orders[orders["order_status"] == "delivered"].copy()

# Aggregate order items
item_summary = items.groupby("order_id").agg(
    total_items=("order_item_id", "count"),
    total_order_price=("price", "sum"),
    total_freight=("freight_value", "sum")
).reset_index()

# Aggregate payments
payment_summary = payments.groupby("order_id").agg(
    total_payment=("payment_value", "sum")
).reset_index()

# Aggregate reviews
review_summary = reviews.groupby("order_id").agg(
    average_review=("review_score", "mean")
).reset_index()

# Merge customer and order information
customer_orders = orders.merge(
    customers, on="customer_id", how="left"
)

customer_orders = customer_orders.merge(
    item_summary, on="order_id", how="left"
)

customer_orders = customer_orders.merge(
    payment_summary, on="order_id", how="left"
)

customer_orders = customer_orders.merge(
    review_summary, on="order_id", how="left"
)

# Create customer-level dataset
customer_360 = customer_orders.groupby("customer_unique_id").agg(
    total_orders=("order_id", "nunique"),
    total_spent=("total_payment", "sum"),
    total_items=("total_items", "sum"),
    average_order_value=("total_payment", "mean"),
    average_review=("average_review", "mean"),
    last_purchase=("order_purchase_timestamp", "max"),
    city=("customer_city", "last"),
    state=("customer_state", "last")
).reset_index()

# Save dataset
output_path = DATA_DIR / "customer_360.csv"
customer_360.to_csv(output_path, index=False)

print("\nCustomer 360 Dataset Created Successfully!")
print("Total customers:", len(customer_360))
print("Total columns:", len(customer_360.columns))
print("\nDataset preview:")
print(customer_360.head())

print("\nSaved at:", output_path)
