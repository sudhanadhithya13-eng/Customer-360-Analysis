
import pandas as pd
import numpy as np
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed"

# Load RFM dataset
rfm = pd.read_csv(DATA_DIR / "rfm_analysis.csv")

print("Starting RFM Scoring...")

# Calculate scores from 1 to 5
# Recency: lower days = higher score
rfm["R_Score"] = np.ceil(
    rfm["Recency"].rank(pct=True, ascending=False) * 5
).clip(1, 5).astype(int)

# Frequency: more orders = higher score
rfm["F_Score"] = np.ceil(
    rfm["Frequency"].rank(pct=True, ascending=True) * 5
).clip(1, 5).astype(int)

# Monetary: more spending = higher score
rfm["M_Score"] = np.ceil(
    rfm["Monetary"].rank(pct=True, ascending=True) * 5
).clip(1, 5).astype(int)

# Combine scores
rfm["RFM_Score"] = (
    rfm["R_Score"].astype(str)
    + rfm["F_Score"].astype(str)
    + rfm["M_Score"].astype(str)
)

# Customer segmentation
def segment_customer(row):

    r = row["R_Score"]
    f = row["F_Score"]
    m = row["M_Score"]

    if r >= 4 and f >= 4 and m >= 4:
        return "Champions"

    elif r >= 3 and f >= 4:
        return "Loyal Customers"

    elif r >= 4 and f >= 2:
        return "Potential Loyalists"

    elif r >= 4 and f == 1:
        return "Recent Customers"

    elif r <= 2 and f >= 3:
        return "At Risk"

    elif r <= 2 and f <= 2:
        return "Hibernating"

    else:
        return "Others"

rfm["Customer_Segment"] = rfm.apply(
    segment_customer, axis=1
)

# Save segmented dataset
output_path = DATA_DIR / "customer_segments.csv"
rfm.to_csv(output_path, index=False)

# Display results
print("\nRFM Scoring Completed Successfully!")

print("\nCustomer Segment Counts:")
print(rfm["Customer_Segment"].value_counts())

print("\nSegment Percentages:")
print(
    (rfm["Customer_Segment"].value_counts(normalize=True) * 100)
    .round(2)
)

print("\nDataset Preview:")
print(rfm.head(10))

print("\nSaved at:", output_path)
