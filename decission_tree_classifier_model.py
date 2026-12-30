import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv(
    r"D:\Tarun\data practice\data analysis project 3\cleaned_churn.csv"
)

X = df.drop(columns=["customerID", "Churn", "churn_num"])
y = df["churn_num"]

# Fill missing values before encoding/splitting
X["TotalCharges"] = X["TotalCharges"].fillna(0)

# One-hot encode categorical columns
categorical_cols = X.select_dtypes(include="object").columns
X = pd.get_dummies(X, columns=categorical_cols, dtype=int)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=56,
    stratify=y,
)

scaler = StandardScaler()
numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges"]

X_train = X_train.copy()
X_test = X_test.copy()
X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])

from sklearn.tree import DecisionTreeClassifier

dt_model = DecisionTreeClassifier(
    random_state=56,
    class_weight="balanced",
    max_depth=5,
)
dt_model.fit(X_train, y_train)

dt_pred = dt_model.predict(X_test)
dt_prob = dt_model.predict_proba(X_test)[:, 1]

print("=== Decision Tree ===")
print("Accuracy:", accuracy_score(y_test, dt_pred))
print("ROC-AUC:", roc_auc_score(y_test, dt_prob))
print(confusion_matrix(y_test, dt_pred))
print(classification_report(y_test, dt_pred))