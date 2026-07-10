# =====================================================
# 04_Train_Test_Split.py
# Train-Test Split
# =====================================================

# Import Libraries
import pandas as pd
from sklearn.model_selection import train_test_split

# Read Dataset
df = pd.read_csv("datasets/car data.csv")

# Display First 5 Rows
print("Original Dataset")
print(df.head())

# -----------------------------------------------------
# Data Preprocessing
# -----------------------------------------------------

# Convert categorical columns into numerical values
df = pd.get_dummies(df, drop_first=True)

print("\nProcessed Dataset")
print(df.head())

# -----------------------------------------------------
# Separate Features and Target
# -----------------------------------------------------

# Features (Independent Variables)
X = df.drop("Selling_Price", axis=1)

# Target (Dependent Variable)
y = df["Selling_Price"]

print("\nFeatures Shape :", X.shape)
print("Target Shape :", y.shape)

# -----------------------------------------------------
# Train-Test Split
# -----------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# -----------------------------------------------------
# Display Shapes
# -----------------------------------------------------

print("\nTraining Features :", X_train.shape)
print("Testing Features  :", X_test.shape)

print("\nTraining Target :", y_train.shape)
print("Testing Target  :", y_test.shape)

# -----------------------------------------------------
# Display Sample Data
# -----------------------------------------------------

print("\nX_train")
print(X_train.head())

print("\nX_test")
print(X_test.head())

print("\ny_train")
print(y_train.head())

print("\ny_test")
print(y_test.head())