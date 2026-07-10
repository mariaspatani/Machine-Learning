# ==========================================================
# 08_Result_Visualization.py
# Result Visualization
# ==========================================================

# Import Libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# ----------------------------------------------------------
# Read Dataset
# ----------------------------------------------------------

df = pd.read_csv("datasets/car data.csv")

# ----------------------------------------------------------
# Data Preprocessing
# ----------------------------------------------------------

df = pd.get_dummies(df, drop_first=True)

# ----------------------------------------------------------
# Features and Target
# ----------------------------------------------------------

X = df.drop("Selling_Price", axis=1)
y = df["Selling_Price"]

# ----------------------------------------------------------
# Train Test Split
# ----------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# ----------------------------------------------------------
# Train Model
# ----------------------------------------------------------

model = LinearRegression()

model.fit(X_train, y_train)

# ----------------------------------------------------------
# Prediction
# ----------------------------------------------------------

y_pred = model.predict(X_test)

# ----------------------------------------------------------
# Actual vs Predicted Table
# ----------------------------------------------------------

comparison = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": y_pred
})

print(comparison.head(10))

# ----------------------------------------------------------
# Scatter Plot
# ----------------------------------------------------------

plt.figure(figsize=(8,6))

plt.scatter(y_test, y_pred, color="blue")

plt.xlabel("Actual Selling Price")
plt.ylabel("Predicted Selling Price")

plt.title("Actual vs Predicted Selling Price")

plt.grid(True)

plt.show()