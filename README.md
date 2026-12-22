# Customer 360 Analysis and Customer Segmentation

## Project Overview

Customer 360 Analysis is a data analytics and machine learning project that analyses customer purchasing behaviour and groups customers into meaningful segments.

The project uses the Brazilian E-Commerce Public Dataset by Olist to perform data cleaning, customer analysis, RFM analysis, K-Means clustering and interactive business intelligence reporting.

The goal is to help businesses understand customer behaviour, identify higher-spending customers and develop better customer retention strategies.

## Project Objectives

- Analyse customer purchasing behaviour.
- Clean and preprocess raw e-commerce datasets.
- Build an integrated customer-level dataset.
- Perform Recency, Frequency and Monetary (RFM) analysis.
- Apply K-Means clustering for customer segmentation.
- Visualise customer purchasing patterns.
- Develop an interactive Streamlit dashboard.
- Generate actionable business recommendations.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data cleaning and analysis |
| NumPy | Numerical operations |
| Matplotlib | Data visualisation |
| Seaborn | Statistical visualisation |
| Scikit-learn | Machine learning and K-Means |
| Plotly | Interactive charts |
| Streamlit | Interactive dashboard |
| Jupyter Notebook | Data exploration |

## Dataset

**Dataset:** Brazilian E-Commerce Public Dataset by Olist

**Source:** Kaggle

https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

The dataset contains information about customers, orders, payments, products, sellers, reviews and geographical locations.

Raw datasets are not included in this GitHub repository. Download the dataset from Kaggle and extract its CSV files into `data/olist/`.

## Project Workflow

1. Data Collection
2. Data Exploration
3. Data Cleaning and Preprocessing
4. Customer 360 Dataset Integration
5. RFM Analysis
6. Optimal Cluster Selection
7. K-Means Customer Segmentation
8. Customer Segment Naming
9. Data Visualisation
10. Interactive Dashboard Development
11. Business Insights and Recommendations

## Customer Segmentation Results

The current K-Means model identifies two customer groups.

| Customer Segment | Customers | Percentage |
|---|---:|---:|
| Mostly One-Time Customers | 90,557 | 97% |
| Repeat and Higher-Spending Customers | 2,801 | 3% |
| **Total** | **93,358** | **100%** |

### RFM Metrics

- **Recency:** Number of days since the customer's last purchase.
- **Frequency:** Number of purchases made by the customer.
- **Monetary:** Total customer spending.

## Dashboard Features

The Streamlit dashboard includes four main sections:

### 1. Overview
- Total customer count
- Total customer spending
- Average purchase frequency
- Average customer spending
- Customer distribution charts
- RFM performance charts

### 2. Customer Segmentation
- Customer segment summary
- Purchase frequency vs spending scatter plot
- Spending distribution by segment

### 3. Customer Explorer
- Search customers using their unique ID
- View individual customer RFM information
- Download customer data as CSV

### 4. Business Insights
- Customer behaviour findings
- Segment performance
- Customer retention recommendations
- Business improvement strategies

## Installation and Setup

### Step 1: Clone the repository

```bash
git clone https://github.com/sudhanadhithya13-eng/Customer-360-Analysis.git
cd Customer_360_Analysis
```

### Step 2: Create a virtual environment

```bash
python -m venv venv
```

### Step 3: Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 4: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Download the Olist dataset

Download the Kaggle dataset and extract its CSV files into:

```text
data/olist/
```

### Step 6: Run the analysis scripts

Run the Python scripts in the `src/` folder in their project workflow order to generate the processed customer datasets and segmentation results.

### Step 7: Launch the dashboard

```bash
streamlit run dashboard/app.py
```

## Business Recommendations

1. Encourage repeat purchases through personalised promotions.
2. Reward higher-spending customers with loyalty benefits.
3. Improve customer engagement through targeted campaigns.
4. Monitor customer recency to identify inactive customers.
5. Improve customer retention using purchase behaviour analysis.

## Project Structure

```text
Customer_360_Analysis/
│
├── data/
│   ├── olist/
│   └── processed/
│
├── notebooks/
│
├── src/
│   ├── data_cleaning.py
│   ├── customer_360.py
│   ├── optimal_clusters.py
│   ├── customer_segmentation.py
│   ├── name_segments.py
│   └── visualizations.py
│
├── dashboard/
│   ├── app.py
│   └── app_backup.py
│
├── outputs/
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Future Improvements

- Develop more detailed customer segments.
- Add customer lifetime value prediction.
- Build customer churn prediction models.
- Add geographical customer analysis.
- Integrate real-time customer analytics.
- Improve dashboard design and reporting.

## Author

**Suthan Adhithya**

B.Tech – Artificial Intelligence and Data Science

## Project Status

Completed initial customer analysis, RFM analysis, K-Means segmentation and interactive Streamlit dashboard development.