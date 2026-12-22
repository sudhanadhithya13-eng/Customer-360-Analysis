
import pandas as pd
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed"

# Load Customer 360 dataset
customers = pd.read_csv(DATA_DIR / "customer_360.csv")

print("Starting RFM Analysis...")

# Convert last purchase column to datetime
customers["last_purchase"] = pd.to_datetime(
    customers["last_purchase"]
)

# Set reference date
reference_date = customers["last_purchase"].max() + pd.Timedelta(days=1)

# Calculate RFM values
rfm = customers[[
    "customer_unique_id",
    "total_orders",
    "total_spent",
    "last_purchase"
]].copy()

# Recency: Days since last purchase
rfm["Recency"] = (
    reference_date - rfm["last_purchase"]
).dt.days

# Frequency: Total number of orders
rfm["Frequency"] = rfm["total_orders"]

# Monetary: Total amount spent
rfm["Monetary"] = rfm["total_spent"]

# Keep required columns
rfm = rfm[[
    "customer_unique_id",
    "Recency",
    "Frequency",
    "Monetary"
]]

# Save RFM dataset
output_path = DATA_DIR / "rfm_analysis.csv"
rfm.to_csv(output_path, index=False)

# Display results
print("\nRFM Analysis Completed Successfully!")

print("\nTotal Customers:", len(rfm))

print("\nRFM Dataset Preview:")
print(rfm.head())

print("\nRFM Statistical Summary:")
print(rfm[["Recency", "Frequency", "Monetary"]].describe())

print("\nSaved at:", output_path)
