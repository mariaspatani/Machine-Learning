import pandas as pd

# Read the dataset
df = pd.read_csv("car data.csv")

# Display first 5 rows
print(df.head())

# Convert categorical columns to numerical
df = pd.get_dummies(df, drop_first=True)

# Display processed data
print(df.head())