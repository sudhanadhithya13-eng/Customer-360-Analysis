
import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# Load RFM dataset
df = pd.read_csv("data/processed/rfm_analysis.csv")

print("Starting Customer Segmentation...")

# Select RFM features
rfm = df[["Recency", "Frequency", "Monetary"]].copy()

# Apply log transformation
rfm_log = np.log1p(rfm)

# Scale the features
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm_log)

# Train K-Means model
kmeans = KMeans(
    n_clusters=2,
    random_state=42,
    n_init=10
)

# Assign cluster numbers
df["Cluster"] = kmeans.fit_predict(rfm_scaled)

# Save customer-level segmentation
output_path = "data/processed/customer_segments.csv"
df.to_csv(output_path, index=False)

# Generate cluster summary
summary = df.groupby("Cluster").agg(
    Customer_Count=("customer_unique_id", "count"),
    Average_Recency=("Recency", "mean"),
    Average_Frequency=("Frequency", "mean"),
    Average_Monetary=("Monetary", "mean")
).round(2)

summary["Customer_Percentage"] = (
    summary["Customer_Count"] / len(df) * 100
).round(2)

# Save summary
summary.to_csv("data/processed/segment_summary.csv")

print("\nCustomer Segmentation Completed!")

print("\nCustomer Count in Each Cluster:")
print(summary)

print("\nTotal Customers:", len(df))
print("\nSaved: customer_segments.csv")
print("Saved: segment_summary.csv")
