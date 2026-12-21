from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# loading dataset
df = pd.read_csv('datasets/StudentsPerformance.csv')


#initializing 
X = np.array(df['reading score']).reshape(-1, 1)
y = np.array(df['math score']).reshape(-1, 1)
print(X.shape, y.shape)
sort_indices = np.argsort(X.flatten())
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)


#creating poly model
poly = PolynomialFeatures(degree= 6)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)
model_poly = LinearRegression()
model_poly.fit(X_train_poly, y_train)
y_pred_poly = model_poly.predict(X_test_poly)


#creating linear model
model_line = LinearRegression()
model_line.fit(X_train, y_train)
y_pred_line = model_line.predict(X_test)


#sorting
sorted_indices = np.argsort(X_test.flatten())
X_test_sorted = X_test[sorted_indices]
y_test_sorted = y_test[sorted_indices]
y_pred_sorted = y_pred_poly[sorted_indices]


#plotting poly
plt.scatter(X, y, c = "r")
plt.plot(X_test_sorted, y_pred_sorted, c = "g", linewidth = 3)
plt.title("Polynomial Regression, at degree 6")
plt.xlabel("Reading Score")
plt.ylabel("Math Score")
plt.show()


#plotting linear
plt.scatter(X, y, c = "r")
plt.plot(X_test, y_pred_line, c = "g", linewidth = 3)
plt.title("Linear Regression")
plt.xlabel("Reading Score")
plt.ylabel("Math Score")
plt.show()

#poly training predictions
y_train_pred_poly = model_poly.predict(X_train_poly)

#linear training predictions
y_train_pred_line = model_line.predict(X_train)


#model poly benchmarks
#print("Poly Model Benchmarks on training")
#mae_poly = mean_absolute_error(y_pred_poly, y_test)
#print(f"Mean Absolute Error: {mae_poly}")
#mse_poly = mean_squared_error(y_pred_poly, y_test)
#print(f"Mean Squared Error: {mse_poly}")
#rmse_poly = np.sqrt(mse_poly)
#print(f"Root Mean Squared Error: {rmse_poly}")
#r2_poly = r2_score(y_pred_poly, y_test)
#print(f"R2 Score: {r2_poly}")
#r2_train_poly = r2_score(y_train, y_train_pred_poly)
#print(f"R2 Training Score: {r2_train_poly}")

#model linear benchmarks
print("\nLinear Model Benchmarks on Training")
mae_line = mean_absolute_error(y_pred_line, y_test)
print(f"Mean Absolute Error: {mae_line}")
mse_line = mean_squared_error(y_pred_line, y_test)
print(f"Mean Squared Error: {mse_line}")
rmse_line = np.sqrt(mse_line)
print(f"Root Mean Squared Error: {rmse_line}")
r2_line = r2_score(y_pred_line, y_test)
print(f"R2 Score: {r2_line}")
r2_train_line = r2_score(y_train, y_train_pred_line)
print(f"R2 Training Score: {r2_train_line}")

# testing

#poly test data benchmarks
#print("Polynomial Training R²:", r2_train_poly)
#print("Polynomial Testing R²:", r2_poly)


#linear test data benchmarks
print("Linear Training R²:", r2_train_line)
print("Linear Testing R²:", r2_line)

#linear model performs better

degrees = [2, 3, 4, 5, 6]
results = []
for degree in degrees:
    poly = PolynomialFeatures(degree=degree)
    print(f"\nPolynomial at degree {degree}")
    X_train_poly = poly.fit_transform(X_train)
    X_test_poly = poly.transform(X_test)
    model_poly = LinearRegression()
    model_poly.fit(X_train_poly, y_train)
    y_pred_poly = model_poly.predict(X_test_poly)
    sorted_indices = np.argsort(X_test.flatten())
    X_test_sorted = X_test[sorted_indices]
    Y_test_sorted = y_test[sorted_indices]
    y_pred_sorted = y_pred_poly[sorted_indices]
    y_train_pred_poly = model_poly.predict(X_train_poly)
    #model poly benchmarks
    print("Poly Model Benchmarks on training")
    mae_poly = mean_absolute_error(y_pred_poly, y_test)
    print(f"Mean Absolute Error: {mae_poly}")
    mse_poly = mean_squared_error(y_pred_poly, y_test)
    print(f"Mean Squared Error: {mse_poly}")
    rmse_poly = np.sqrt(mse_poly)
    print(f"Root Mean Squared Error: {rmse_poly}")
    r2_poly = r2_score(y_pred_poly, y_test)
    print(f"R2 Score: {r2_poly}")
    r2_train_poly = r2_score(y_train, y_train_pred_poly)
    print(f"R2 Training Score: {r2_train_poly}")
    #poly test data benchmarks
    print("Polynomial Training R²:", r2_train_poly)
    print("Polynomial Testing R²:", r2_poly)
    results.append({
        "degree": degree,
        "training_r2": r2_train_poly,
        "testing_r2": r2_poly
    })

results_df = pd.DataFrame(results)
print(results_df)

y_pred_line_sorted = y_pred_line[sorted_indices]
y_pred_poly_sorted = y_pred_poly[sorted_indices]
plt.scatter(X_test_sorted, y_test_sorted)
plt.plot(X_test_sorted, y_pred_line_sorted)
plt.plot(X_test_sorted, y_pred_poly_sorted)
plt.title("Linear vs Polynomial Regression")
plt.xlabel("Reading Score")
plt.ylabel("Math Score")
plt.legend(["Linear Regression", "Polynomial Regression", "Actual Scores"])
plt.grid(True)
plt.show()