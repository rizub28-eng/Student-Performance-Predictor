# =====================================================
# MCA PROJECT
# Predicting Academic Performance Using Sleep Patterns
# =====================================================

import pandas as pd
import numpy as np
import seaborn as sns

import matplotlib
matplotlib.use('TkAgg')

import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# =====================================================
# 1. LOAD DATASET
# =====================================================

print("\nLoading Dataset...")

df = pd.read_csv("studentperformancefactors.csv")

print("\nDataset Shape:")
print(df.shape)

print("\nAvailable Columns:")
print(df.columns.tolist())

# =====================================================
# 2. SELECT PROJECT FEATURES
# =====================================================

selected_columns = [
    "Hours_Studied",
    "Attendance",
    "Sleep_Hours",
    "Previous_Scores",
    "Physical_Activity",
    "Motivation_Level",
    "Exam_Score"
]

df = df[selected_columns]

print("\nSelected Columns:")
print(df.columns.tolist())

# =====================================================
# 3. CHECK MISSING VALUES
# =====================================================

print("\nMissing Values:")
print(df.isnull().sum())

# =====================================================
# 4. REMOVE DUPLICATES
# =====================================================

df = df.drop_duplicates()

# =====================================================
# 5. HANDLE MISSING VALUES
# =====================================================

for col in df.select_dtypes(include=np.number).columns:
    df[col] = df[col].fillna(df[col].median())

# =====================================================
# 6. ENCODE CATEGORICAL FEATURES
# =====================================================

le = LabelEncoder()

for col in df.select_dtypes(include="object").columns:
    df[col] = le.fit_transform(df[col])

# =====================================================
# 7. DEFINE TARGET
# =====================================================

TARGET = "Exam_Score"

X = df.drop(TARGET, axis=1)
y = df[TARGET]

# =====================================================
# 8. TRAIN TEST SPLIT
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =====================================================
# 9. FEATURE SCALING
# =====================================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# =====================================================
# 10. LINEAR REGRESSION
# =====================================================

lr = LinearRegression()

lr.fit(X_train, y_train)

lr_pred = lr.predict(X_test)

lr_r2 = r2_score(y_test, lr_pred)

print("\n========================")
print("LINEAR REGRESSION")
print("========================")

print("R2 Score:", round(lr_r2, 4))

# =====================================================
# 11. RANDOM FOREST
# =====================================================

rf = RandomForestRegressor(
    n_estimators=300,
    max_depth=10,
    random_state=42
)

rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)

rf_mae = mean_absolute_error(y_test, rf_pred)
rf_mse = mean_squared_error(y_test, rf_pred)
rf_rmse = np.sqrt(rf_mse)
rf_r2 = r2_score(y_test, rf_pred)

print("\n========================")
print("RANDOM FOREST")
print("========================")

print("MAE :", round(rf_mae, 4))
print("MSE :", round(rf_mse, 4))
print("RMSE:", round(rf_rmse, 4))
print("R2 Score:", round(rf_r2, 4))

# =====================================================
# 12. MODEL COMPARISON
# =====================================================

print("\n========================")
print("MODEL COMPARISON")
print("========================")

print("Linear Regression R2 :", round(lr_r2, 4))
print("Random Forest R2     :", round(rf_r2, 4))

if rf_r2 > lr_r2:
    best_model = "Random Forest"
else:
    best_model = "Linear Regression"

print("\nBest Model:", best_model)

# =====================================================
# 13. FEATURE IMPORTANCE
# =====================================================

importance = rf.feature_importances_

feature_imp = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance
})

feature_imp = feature_imp.sort_values(
    by="Importance",
    ascending=False
)

print("\n========================")
print("FEATURE IMPORTANCE")
print("========================")

print(feature_imp)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=feature_imp,
    x="Importance",
    y="Feature"
)

plt.title("Feature Importance for Academic Performance Prediction")

plt.tight_layout()

plt.savefig(
    "feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

# =====================================================
# 14. SAVE MODEL
# =====================================================

joblib.dump(rf, "model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\n========================")
print("PROJECT COMPLETED")
print("========================")

print("\nGenerated Files:")
print("feature_importance.png")
print("model.pkl")
print("scaler.pkl")

print("\nModel Saved Successfully!")