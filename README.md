# Week 2 — Supervised Machine Learning Models
Train and compare supervised regression and classification algorithms with Scikit-learn.

## Datasets
- Diabetes (442 rows, 10 features): regression target is a quantitative disease-progression measure.
- Breast Cancer Wisconsin Diagnostic (569 rows, 30 features): binary classification exercise (malignant/benign).
Both datasets are bundled with Scikit-learn. The cancer model is educational only, not a medical diagnostic tool.

## Models
Regression: Linear Regression, Decision Tree Regressor, Random Forest Regressor.
Classification: Logistic Regression, Decision Tree Classifier, Random Forest Classifier, K-Nearest Neighbors.

## Run
python -m pip install -r requirements.txt
python train_models.py

The script uses 80/20 train-test splits (random_state=42), stratifies the classification split, scales features inside pipelines for Logistic Regression and KNN, prints metrics, and saves result CSVs and comparison charts.

Regression metrics: MAE, RMSE, R2. Classification metrics: Accuracy, Precision, Recall, F1.
