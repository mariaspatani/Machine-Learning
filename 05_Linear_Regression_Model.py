
# ==========================================================
# 05_Linear_Regression_Model.py
# Linear Regression Model
# ==========================================================

# Import Libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# ----------------------------------------------------------
# Step 1 : Read Dataset
# ----------------------------------------------------------

df = pd.read_csv("datasets/car data.csv")

print("Original Dataset\n")
print(df.head())

# ----------------------------------------------------------
# Step 2 : Data Preprocessing
# ----------------------------------------------------------

# Convert categorical columns into numerical columns
df = pd.get_dummies(df, drop_first=True)

print("\nProcessed Dataset\n")
print(df.head())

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
# Step 5 : Create Linear Regression Model
# ----------------------------------------------------------

model = LinearRegression()

# ----------------------------------------------------------
# Step 6 : Train the Model
# ----------------------------------------------------------

model.fit(X_train, y_train)

print("\nModel Trained Successfully")

# ----------------------------------------------------------
# Step 7 : Display Model Parameters
# ----------------------------------------------------------

print("\nIntercept")
print(model.intercept_)

print("\nCoefficients")
print(model.coef_)

# ----------------------------------------------------------
# Step 8 : Feature Names with Coefficients
# ----------------------------------------------------------

coefficients = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
})

print("\nFeature Importance")
print(coefficients)

# ----------------------------------------------------------
# Step 9 : Training Score
# ----------------------------------------------------------

train_score = model.score(X_train, y_train)

print("\nTraining Accuracy (R² Score)")
print(train_score)