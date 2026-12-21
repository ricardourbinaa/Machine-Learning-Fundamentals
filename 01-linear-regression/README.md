# Linear Regression: Predicting Math Scores

## Overview

This project explores linear regression and polynomial regression using Python and scikit-learn. The goal was to see whether students' reading scores could be used to predict their math scores and compare how different regression models perform.

I experimented with regular linear regression and polynomial regression with degrees 2 through 6 to see how changing model complexity affects prediction accuracy.

## Dataset

The dataset contains 1,000 student records with 8 columns, including:

- Gender
- Race/ethnicity
- Parental level of education
- Lunch type
- Test preparation course
- Math score
- Reading score
- Writing score

For this project, I focused on two variables:

- **Feature (X):** Reading score
- **Target (y):** Math score

## Exploratory Data Analysis

Before building the models, I explored the dataset using pandas, NumPy, and Matplotlib.

Some of the things I looked at included:
- Average and median scores.
- Score distributions.
- Relationships between reading, writing, and math scores.
- Missing values and unique values.

### Visualization 1: Score Distribution

![Score Distribution](images/score-distribution.png)

### Visualization 2: Reading vs. Math Scores

![Reading vs Math](images/reading-vs-math.png)

## Model Development

I built two types of regression models using scikit-learn.

### 1. Linear Regression

I started with a basic linear regression model to establish a baseline. The model uses reading scores to predict math scores based on a straight-line relationship.

### 2. Polynomial Regression

Next, I experimented with polynomial regression to see whether a curved relationship could improve predictions.

I tested polynomial degrees 2, 3, 4, 5, and 6 using `PolynomialFeatures`.

Each model was trained and evaluated using the same training and testing split.

## Model Evaluation

I used the following metrics to compare performance:

- **MAE (Mean Absolute Error):** Average absolute difference between predicted and actual scores.
- **MSE (Mean Squared Error):** Average squared prediction error.
- **RMSE (Root Mean Squared Error):** Square root of MSE, expressed in the original score units.
- **R² Score:** Measures how much variation in the target variable is explained by the model.

### Results

| Model | Training R² | Testing R² |
|---|---:|---:|
| Linear Regression | 0.6619 | 0.5433 |
| Polynomial Degree 2 | 0.6620 | 0.5496 |
| Polynomial Degree 3 | 0.6646 | **0.5775** |
| Polynomial Degree 4 | 0.6634 | 0.5522 |
| Polynomial Degree 5 | 0.6612 | 0.5213 |
| Polynomial Degree 6 | 0.6580 | 0.4865 |

Polynomial regression with degree 3 achieved the highest testing R² of approximately 0.5775.

Increasing the polynomial degree beyond 3 did not improve testing performance. In fact, the degree 6 model performed noticeably worse on the test data.

This was a good example of how increasing model complexity doesn't necessarily lead to better predictions.

### Visualization 3: Linear vs. Polynomial Regression

![Linear vs Polynomial Regression](images/regression-comparison.png)

## What I Learned

Through this project, I got hands-on experience with:

- Exploring and preparing datasets using pandas and NumPy.
- Understanding features and target variables.
- Splitting data into training and testing sets.
- Building regression models with scikit-learn.
- Using polynomial feature transformations.
- Making predictions with trained models.
- Evaluating models using MAE, MSE, RMSE, and R².
- Comparing training and testing performance.
- Understanding overfitting and the effect of model complexity.
- Automating experiments using Python loops.

## Technologies Used

- Python
- pandas
- NumPy
- Matplotlib
- scikit-learn

## Project Structure

```text
01-linear-regression/
│
├── model.py
├── README.md
└── images/
    ├── score-distribution.png
    ├── reading-vs-math.png
    └── regression-comparison.png
