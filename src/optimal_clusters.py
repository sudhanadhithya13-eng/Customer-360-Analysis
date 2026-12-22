
import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Load RFM dataset
df = pd.read_csv("data/processed/rfm_analysis.csv")

print("Finding the optimal number of clusters...")

# Select RFM features
rfm = df[["Recency", "Frequency", "Monetary"]].copy()

# Reduce the effect of highly skewed values
rfm_log = np.log1p(rfm)

# Scale the data
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm_log)

# Use a sample to make evaluation faster
sample_size = min(20000, len(rfm_scaled))
rng = np.random.RandomState(42)
sample_indices = rng.choice(
    len(rfm_scaled), size=sample_size, replace=False
)
sample_data = rfm_scaled[sample_indices]

# Test different cluster counts
results = []

for k in range(2, 9):

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(sample_data)

    inertia = model.inertia_

    silhouette = silhouette_score(
        sample_data,
        labels,
        sample_size=min(5000, sample_size),
        random_state=42
    )

    results.append({
        "Clusters": k,
        "Inertia": inertia,
        "Silhouette Score": silhouette
    })

    print(
        f"K = {k} | "
        f"Inertia = {inertia:.2f} | "
        f"Silhouette = {silhouette:.4f}"
    )

# Save evaluation results
results_df = pd.DataFrame(results)

results_df.to_csv(
    "data/processed/cluster_evaluation.csv",
    index=False
)

print("\nCluster evaluation completed!")
print("\nResults:")
print(results_df)
print("\nSaved: data/processed/cluster_evaluation.csv")
