import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LassoCV, RidgeCV
from sklearn.metrics import mean_squared_error, r2_score

data = load_diabetes()
x = data.data
y = data.target

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

m1 = LinearRegression()
m1.fit(x_train, y_train)
p1 = m1.predict(x_test)

print("Linear Regression")
print("MSE:", mean_squared_error(y_test, p1))
print("R2:", r2_score(y_test, p1))

m2 = LassoCV(alphas=[0.01, 0.1, 1, 10, 100], cv=5)
m2.fit(x_train, y_train)
p2 = m2.predict(x_test)

print("\nLasso Regression")
print("Best Alpha:", m2.alpha_)
print("MSE:", mean_squared_error(y_test, p2))
print("R2:", r2_score(y_test, p2))

m3 = RidgeCV(alphas=[0.01, 0.1, 1, 10, 100], cv=5)
m3.fit(x_train, y_train)
p3 = m3.predict(x_test)

print("\nRidge Regression")
print("Best Alpha:", m3.alpha_)
print("MSE:", mean_squared_error(y_test, p3))
print("R2:", r2_score(y_test, p3))
