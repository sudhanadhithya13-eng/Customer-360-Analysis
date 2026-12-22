
import pandas as pd
from pathlib import Path

# Get the project directory
BASE_DIR = Path(__file__).resolve().parents[1]

# Dataset folder
DATA_DIR = BASE_DIR / "data" / "olist"

# Load customer datasets
datasets = {
    "Customers": "olist_customers_dataset.csv",
    "Orders": "olist_orders_dataset.csv",
    "Order Items": "olist_order_items_dataset.csv",
    "Payments": "olist_order_payments_dataset.csv",
    "Reviews": "olist_order_reviews_dataset.csv",
    "Products": "olist_products_dataset.csv",
    "Sellers": "olist_sellers_dataset.csv",
    "Geolocation": "olist_geolocation_dataset.csv",
    "Category Translation": "product_category_name_translation.csv"
}

# Read and inspect each dataset
for name, filename in datasets.items():

    print("\n" + "=" * 60)
    print(f"DATASET: {name}")
    print("=" * 60)

    file_path = DATA_DIR / filename

    df = pd.read_csv(file_path)

    # Display number of rows and columns
    print("\nShape (Rows, Columns):", df.shape)

    # Display column names
    print("\nColumn Names:")
    print(df.columns.tolist())

    # Display first 3 records
    print("\nFirst 3 Records:")
    print(df.head(3))

    # Display missing values
    print("\nMissing Values:")
    print(df.isnull().sum())

print("\nDataset inspection completed successfully!")
