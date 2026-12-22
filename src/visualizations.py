
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load segmented customer data
df = pd.read_csv(DATA_DIR / "customer_segments.csv")

# Set chart style
sns.set_theme(style="whitegrid")

# Segment summary
summary = df.groupby("Segment_Name").agg(
    Customer_Count=("customer_unique_id", "count"),
    Average_Recency=("Recency", "mean"),
    Average_Frequency=("Frequency", "mean"),
    Average_Monetary=("Monetary", "mean")
).reset_index()

# 1. Customer distribution
plt.figure(figsize=(9, 6))
sns.barplot(
    data=summary,
    x="Segment_Name",
    y="Customer_Count"
)
plt.title("Customer Distribution by Segment")
plt.xticks(rotation=15, ha="right")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "customer_distribution.png")
plt.close()

# 2. Average spending
plt.figure(figsize=(9, 6))
sns.barplot(
    data=summary,
    x="Segment_Name",
    y="Average_Monetary"
)
plt.title("Average Spending by Segment")
plt.ylabel("Average Spending (BRL)")
plt.xticks(rotation=15, ha="right")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "average_spending.png")
plt.close()

# 3. Purchase frequency
plt.figure(figsize=(9, 6))
sns.barplot(
    data=summary,
    x="Segment_Name",
    y="Average_Frequency"
)
plt.title("Average Purchase Frequency by Segment")
plt.xticks(rotation=15, ha="right")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "purchase_frequency.png")
plt.close()

# 4. Average recency
plt.figure(figsize=(9, 6))
sns.barplot(
    data=summary,
    x="Segment_Name",
    y="Average_Recency"
)
plt.title("Average Recency by Segment")
plt.ylabel("Days Since Last Purchase")
plt.xticks(rotation=15, ha="right")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "average_recency.png")
plt.close()

# 5. RFM comparison
rfm_summary = summary.melt(
    id_vars="Segment_Name",
    value_vars=[
        "Average_Recency",
        "Average_Frequency",
        "Average_Monetary"
    ],
    var_name="RFM Metric",
    value_name="Average Value"
)

plt.figure(figsize=(11, 6))
sns.barplot(
    data=rfm_summary,
    x="RFM Metric",
    y="Average Value",
    hue="Segment_Name"
)
plt.title("RFM Comparison by Customer Segment")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "rfm_comparison.png")
plt.close()

print("All visualizations created successfully!")

print("\nGenerated charts:")
for file in OUTPUT_DIR.glob("*.png"):
    print(file.name)

print("\nCharts saved in:", OUTPUT_DIR)
