
import pandas as pd

# Load customer segmentation results
df = pd.read_csv("data/processed/customer_segments.csv")

# Assign meaningful names
segment_names = {
    0: "Repeat and Higher-Spending Customers",
    1: "Mostly One-Time Customers"
}

df["Segment_Name"] = df["Cluster"].map(segment_names)

# Save updated dataset
df.to_csv(
    "data/processed/customer_segments.csv",
    index=False
)

# Display segment information
print("Customer Segment Names Added Successfully!")

print("\nSegment Distribution:")
print(df["Segment_Name"].value_counts())

print("\nSegment Details:")
print(
    df.groupby("Segment_Name")[
        ["Recency", "Frequency", "Monetary"]
    ].mean().round(2)
)

print("\nUpdated customer_segments.csv successfully!")
