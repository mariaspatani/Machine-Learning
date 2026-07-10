# ==========================================================
# 06_Prediction.py
# Prediction using Linear Regression
# ==========================================================

# Import Libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# ----------------------------------------------------------
# Step 1 : Read Dataset
# ----------------------------------------------------------

df = pd.read_csv("datasets/car data.csv")

# ----------------------------------------------------------
# Step 2 : Data Preprocessing
# ----------------------------------------------------------

df = pd.get_dummies(df, drop_first=True)

# ----------------------------------------------------------
# Step 3 : Features and Target
# ----------------------------------------------------------

X = df.drop("Selling_Price", axis=1)
y = df["Selling_Price"]

# ----------------------------------------------------------
# Step 4 : Train Test Split
# ----------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# ----------------------------------------------------------
# Step 5 : Train Model
# ----------------------------------------------------------

model = LinearRegression()

model.fit(X_train, y_train)

# ----------------------------------------------------------
# Step 6 : Prediction
# ----------------------------------------------------------

y_pred = model.predict(X_test)

print("\n========== Predicted Prices ==========\n")
print(y_pred)

# ----------------------------------------------------------
# Step 7 : Compare Actual and Predicted
# ----------------------------------------------------------

comparison = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": y_pred
})

print("\n========== Comparison ==========\n")
print(comparison.head(15))