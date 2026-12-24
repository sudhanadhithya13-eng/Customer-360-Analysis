# Customer 360 Analysis and Customer Segmentation

An end-to-end data analytics and machine learning project that analyzes e-commerce customer behavior, performs customer segmentation, predicts churn risk, and presents business insights through an interactive Streamlit dashboard.

## Project Overview

Customer 360 Analysis provides a unified view of customer purchasing behavior using the Brazilian Olist e-commerce dataset.

The project combines data preprocessing, exploratory data analysis, RFM analysis, K-Means clustering, churn prediction, and an interactive dashboard to support customer retention and business decision-making.

## Key Features

- **Data Cleaning:** Processes customer, order, payment, product, and review datasets.
- **Customer Segmentation:** Uses RFM analysis and K-Means clustering.
- **Customer Analytics:** Identifies high-value, repeat, and mostly one-time customers.
- **Churn Prediction:** Uses Random Forest and XGBoost experiments to estimate repeat-purchase probability.
- **Model Comparison:** Evaluates six model configurations using machine learning metrics.
- **Churn Dashboard:** Displays historical churn probabilities and customer risk categories.
- **Smart Assistant:** Answers customer analytics questions using Python and Pandas.
- **Interactive Dashboard:** Presents insights using Streamlit and Plotly.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming |
| Pandas | Data processing |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| XGBoost | Model experimentation |
| Streamlit | Interactive dashboard |
| Plotly | Data visualization |
| Matplotlib | Charts |
| SQLAlchemy | Database-related operations |

## Project Structure

```text
Customer_360_Analysis/
│
├── dashboard/
│   └── app.py
│
├── data/
│   ├── olist/
│   └── processed/
│
├── models/
│   └── final_churn_model.pkl
│
├── outputs/
│   ├── final_churn_predictions.csv
│   ├── churn_model_comparison.csv
│   └── churn_model_comparison.png
│
├── src/
│   ├── ai_assistant.py
│   ├── churn_prediction.py
│   ├── customer_360.py
│   ├── train_churn_model_180day.py
│   └── compare_churn_models.py
│
├── requirements.txt
├── MODEL_EVALUATION.md
└── README.md
```

## Customer Segmentation Results

The analysis identified 93,358 customers.

| Metric | Result |
|---|---:|
| Total Customers | 93,358 |
| Total Revenue | R$15,422,461.77 |
| Average Spending | R$165.20 |
| Average Purchase Frequency | 1.03 |

### Customer Segments

- **Repeat and Higher-Spending Customers:** 2,801 customers (3%).
- **Mostly One-Time Customers:** 90,557 customers (97%).

K-Means clustering with two clusters achieved a silhouette score of approximately 0.7084.

## Churn Prediction

The final selected model is a 180-day Random Forest baseline.

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 97.11% |
| Precision | 4.05% |
| Recall | 5.11% |
| F1-score | 0.0452 |
| ROC-AUC | 0.5543 |
| Average Precision | 0.0210 |
| Top 10% Capture | 16.13% |
| Lift | 1.61x |

**Important:** The churn model is an experimental baseline. Its predictive performance is modest, and predictions represent historical 180-day repeat-purchase outcomes rather than permanent or current customer churn.

See [MODEL_EVALUATION.md](MODEL_EVALUATION.md) for details.

## Dashboard Pages

1. Overview
2. Customer Segmentation
3. Customer Explorer
4. Business Insights
5. Churn Prediction
6. AI Assistant

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/sudhanadhithya13-eng/Customer-360-Analysis.git
cd Customer-360-Analysis
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the dashboard

```bash
streamlit run dashboard/app.py
```

**Dataset note:** The original Olist dataset is not included in this repository. Obtain it from Kaggle and place the extracted files in the expected `data/olist/` directory before running the data preparation workflow. The dashboard also requires the generated processed data, model, and prediction files.

## Dataset

Brazilian E-Commerce Public Dataset by Olist, available on Kaggle.

## Future Improvements

- Improve churn prediction performance.
- Experiment with additional machine learning algorithms.
- Add more customer behavior features.
- Introduce real-time customer scoring.
- Improve customer retention recommendations.

## Author

Suthan Adhithya

B.Tech — Artificial Intelligence and Data Science

## Disclaimer

This project is developed for educational and portfolio purposes. Model predictions are experimental and should not be used as the sole basis for business decisions.
