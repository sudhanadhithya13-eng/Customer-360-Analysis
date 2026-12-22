
import pandas as pd
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parents[1]

# Dataset directory
DATA_DIR = BASE_DIR / "data" / "olist"

# Load datasets
customers = pd.read_csv(DATA_DIR / "olist_customers_dataset.csv")
orders = pd.read_csv(DATA_DIR / "olist_orders_dataset.csv")
payments = pd.read_csv(DATA_DIR / "olist_order_payments_dataset.csv")
reviews = pd.read_csv(DATA_DIR / "olist_order_reviews_dataset.csv")
products = pd.read_csv(DATA_DIR / "olist_products_dataset.csv")

print("\n========== DATA QUALITY ANALYSIS ==========")

# 1. Check duplicate records
print("\n1. DUPLICATE RECORDS")

print("Customer duplicates:", customers.duplicated().sum())
print("Order duplicates:", orders.duplicated().sum())
print("Payment duplicates:", payments.duplicated().sum())
print("Review duplicates:", reviews.duplicated().sum())
print("Product duplicates:", products.duplicated().sum())

# 2. Count unique customers
print("\n2. CUSTOMER ANALYSIS")

print("Total customer records:", len(customers))

print(
    "Unique customers:",
    customers["customer_unique_id"].nunique()
)

# 3. Analyze order status
print("\n3. ORDER STATUS")

print(orders["order_status"].value_counts())

# 4. Check payment values
print("\n4. PAYMENT ANALYSIS")

print("Total payment value:", payments["payment_value"].sum())
print("Negative payments:", (payments["payment_value"] < 0).sum())

# 5. Check review scores
print("\n5. REVIEW ANALYSIS")

print(reviews["review_score"].value_counts().sort_index())

# 6. Check product information
print("\n6. PRODUCT ANALYSIS")

print("Missing product categories:",
      products["product_category_name"].isnull().sum())

print("Missing product weights:",
      products["product_weight_g"].isnull().sum())

print("\n========== ANALYSIS COMPLETED ==========")
