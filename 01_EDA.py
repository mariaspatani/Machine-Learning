# =====================================================
# 01_EDA.py
# Exploratory Data Analysis (EDA)
# Car Price Prediction Dataset
# =====================================================

# Import Library
import pandas as pd

# Read Dataset
df = pd.read_csv("datasets/car data.csv")

# -------------------------------
# 1. Display First 5 Rows
# -------------------------------
print("\n========== FIRST 5 ROWS ==========\n")
print(df.head())

# -------------------------------
# 2. Display Last 5 Rows
# -------------------------------
print("\n========== LAST 5 ROWS ==========\n")
print(df.tail())

# -------------------------------
# 3. Shape of Dataset
# -------------------------------
print("\n========== SHAPE ==========\n")
print(df.shape)

# -------------------------------
# 4. Column Names
# -------------------------------
print("\n========== COLUMN NAMES ==========\n")
print(df.columns)

# -------------------------------
# 5. Dataset Information
# -------------------------------
print("\n========== DATASET INFO ==========\n")
print(df.info())

# -------------------------------
# 6. Statistical Summary
# -------------------------------
print("\n========== STATISTICAL SUMMARY ==========\n")
print(df.describe())

# -------------------------------
# 7. Missing Values
# -------------------------------
print("\n========== MISSING VALUES ==========\n")
print(df.isnull().sum())

# -------------------------------
# 8. Duplicate Rows
# -------------------------------
print("\n========== DUPLICATE ROWS ==========\n")
print(df.duplicated().sum())

# -------------------------------
# 9. Data Types
# -------------------------------
print("\n========== DATA TYPES ==========\n")
print(df.dtypes)

# -------------------------------
# 10. Unique Values
# -------------------------------
print("\n========== UNIQUE VALUES ==========\n")

for column in df.columns:
    print(f"{column} : {df[column].nunique()}")

# -------------------------------
# 11. Categorical Columns
# -------------------------------
print("\n========== CATEGORICAL COLUMNS ==========\n")
print(df.select_dtypes(include="object").columns)

# -------------------------------
# 12. Numerical Columns
# -------------------------------
print("\n========== NUMERICAL COLUMNS ==========\n")
print(df.select_dtypes(exclude="object").columns)