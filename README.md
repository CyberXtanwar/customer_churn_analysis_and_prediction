# customer_churn_analysis_and_prediction
End-to-end customer churn analysis and prediction project using Python (Logistic Regression, Decision Tree, Gaussian Naive Bayes) with an interactive Power BI dashboard for historical churn analytics.

This project combines exploratory churn analysis, machine learning classification in Python, and business-ready visualization in Microsoft Power BI. The modeling pipeline compares multiple classifiers on a stratified train/test split with balanced class weights and threshold tuning to prioritize catching at-risk customers (Recall), while the Power BI dashboard translates the cleaned dataset into actionable retention insights.

Key Highlights
Data Preparation (Python / pandas): Missing-value handling (TotalCharges), one-hot encoding for categorical features, stratified 80/20 split, and StandardScaler normalization on numeric variables.

Model Comparison (scikit-learn):

Logistic Regression (balanced, threshold 0.50) — Best overall model (0.728 accuracy, 0.830 ROC-AUC, 0.80 churn recall, 0.49 precision, 0.61 F1).

Decision Tree Classifier (max_depth=5, balanced) — 0.718 accuracy, 0.812 ROC-AUC, 0.78 churn recall.

Gaussian Naive Bayes — 0.683 accuracy, 0.808 ROC-AUC, highest raw churn recall (0.83) with more false positives.

Threshold Tuning: Evaluated probability cutoffs from 0.40 to 0.70 on Logistic Regression to balance missed churners (False Negatives) against retention outreach costs (False Positives).

Power BI Analytics Dashboard: Interactive report built on the cleaned churn data showcasing overall churn rate, tenure and contract risk segments, billing breakdowns, and revenue impact.
