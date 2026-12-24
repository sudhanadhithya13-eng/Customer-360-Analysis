# Customer 360 Analysis — Machine Learning Model Evaluation

## 1. Project Overview

This project develops a customer churn prediction system using historical e-commerce transaction data from the Brazilian Olist dataset.

The objective is to identify customers who are unlikely to make another purchase within a defined prediction period.

## 2. Dataset

- Dataset: Brazilian Olist E-Commerce Dataset
- Prediction window: 180 days
- Training period: April 2017 – October 2017
- Validation period: November 2017 – December 2017
- Testing period: January 2018 – March 2018
- Test records: 93,774
- Test repeat-purchase rate: Approximately 1.34%

## 3. Features Used

The selected Random Forest baseline uses seven features:

1. Frequency
2. Monetary
3. Average Order Value
4. Average Freight
5. Average Item Count
6. Average Payment Installments
7. Recency

## 4. Models Compared

Six model configurations were evaluated:

- 90-Day Random Forest Baseline
- 90-Day Random Forest with Review Features
- 180-Day Random Forest Baseline
- 180-Day Random Forest with Review Features
- 180-Day XGBoost
- 180-Day Tuned Random Forest

## 5. Final Model Selection

The 180-Day Random Forest Baseline was selected as the final model.

| Metric | Result |
|---|---:|
| Accuracy | 97.11% |
| Precision | 4.05% |
| Recall | 5.11% |
| F1-score | 0.0452 |
| ROC-AUC | 0.5543 |
| Average Precision | 0.0210 |
| Top 10% Capture | 16.13% |
| Lift | 1.61x |

The model provides a modest improvement over random targeting when prioritising the highest-risk customers.

## 6. Model Comparison

The tuned Random Forest achieved the highest top-10% capture rate of 16.37%, while XGBoost achieved the highest ROC-AUC of 0.5560.

The selected baseline offered a balanced combination of Average Precision, F1-score, and customer targeting performance.

## 7. Important Observations

- The dataset is highly imbalanced.
- Only approximately 1.34% of the test customers made a repeat purchase within the defined prediction window.
- Accuracy alone is not a reliable measure of performance for this dataset.
- Review-based features did not improve the tested Random Forest model.
- Model performance is modest and requires further improvement before real-world deployment.

## 8. Limitations

- The predictions are based on historical data.
- The model identifies a 180-day repeat-purchase outcome, not permanent customer churn.
- Risk categories are business-defined probability bands.
- The model is an experimental baseline and should not be treated as a production-ready prediction system.

## 9. Conclusion

The project demonstrates an end-to-end Customer 360 analytics workflow combining customer segmentation, machine learning, churn-risk analysis, and an interactive Streamlit dashboard.

The final Random Forest model provides an initial customer prioritisation approach that can support further customer retention analysis.
