## Exploratory Data Analysis

Before building the model, I explored the three exam score variables to understand their distributions and relationships.

### Score Distributions

![Score Distributions](screenshots/lr1.png)

The three score distributions are fairly similar, with most students scoring between 60 and 80.

### Relationships Between Scores

![Math vs Reading](screenshots/lr2.png)

Math and reading scores have a strong positive correlation of **0.818**.

![Math vs Writing](screenshots/lr3.png)

Math and writing scores also have a strong positive correlation of **0.803**.
# Linear Regression & Polynomial Regression
## Dataset

The dataset contains 1,000 student records with information about their demographics, education background, and test scores.

For this project, I focused on two columns:

- **Reading Score:** Input feature (X)
- **Math Score:** Target variable (y)

## Exploratory Data Analysis

Before building the models, I explored the dataset using pandas, NumPy, and Matplotlib.

I looked at score distributions, averages, medians, missing values, and relationships between the different test scores.

## Model Development

I experimented with two regression approaches:

**1. Linear Regression**

Started with a basic linear regression model to establish a baseline and understand how a straight line could be used to predict math scores.

**2. Polynomial Regression**

Used `PolynomialFeatures` from scikit-learn to introduce curves into the regression model. I tested polynomial degrees 2 through 6 to see how changing the degree affected performance.

All models used the same training and testing split so their results could be compared fairly.

## Visualizations

### 1. Polynomial Regression (Degree 6)

![Polynomial Regression](./screenshots/Figure_1.png)

### 2. Linear Regression

![Linear Regression](./screenshots/Figure_2.png)

### 3. Linear vs. Polynomial Regression

![Model Comparison](./screenshots/Figure_3.png)

## Model Evaluation

I evaluated the models using four common regression metrics:

- **MAE:** Average absolute prediction error.
- **MSE:** Average squared prediction error.
- **RMSE:** Square root of MSE, expressed in the original score units.
- **R²:** Measures how much variation in math scores is explained by the model.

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

Interestingly, increasing the degree beyond 3 actually made the testing performance worse. This helped me understand how more complex models can overfit and why a higher training score doesn't necessarily mean better predictions.

## What I Learned

Working through this project helped me get more comfortable with:

- Exploring datasets using pandas and NumPy.
- Understanding features and target variables.
- Splitting data into training and testing sets.
- Building models with scikit-learn.
- Using polynomial feature transformations.
- Making predictions and evaluating model performance.
- Understanding MAE, MSE, RMSE, and R².
- Comparing training and testing performance.
- Recognizing potential overfitting.
- Using Python loops to automate model experiments.

## Tech Stack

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
    ├── polynomial-regression-degree-6.webp
    ├── linear-regression.webp
    └── linear-vs-polynomial.webp
```

## Conclusion

This project gave me a hands-on introduction to machine learning and the process of building, training, and evaluating regression models.

My biggest takeaway was that increasing model complexity doesn't automatically improve performance. Testing different polynomial degrees helped me see the importance of evaluating models on data they haven't seen before.

This is the first project in my Machine Learning Fundamentals repository.
