# Logistic Regression: Predicting Student Math Performance

## Overview

This project explores logistic regression, a supervised machine learning algorithm used for binary classification.

Using the Students Performance dataset, I built two models to predict whether a student would pass a math test based on their reading and writing scores.

The main goal was to understand how logistic regression works, experiment with different input features, and evaluate how well the models performed.

## Dataset

The project uses the Students Performance dataset, containing 1,000 student records.

I created a new binary target variable using math scores:

- `1` = Passed (math score >= 70)
- `0` = Did not pass (math score < 70)

The 70-point cutoff was selected for this project to turn the math scores into a binary classification problem. It is not intended to represent an official passing standard.

## Models

I trained and compared two logistic regression models using an 80/20 train-test split.

### Model 1: Reading Score

Used reading score as the only input feature to predict whether a student passed the math test.

### Model 2: Reading and Writing Scores

Used both reading and writing scores to see whether adding another academic feature improved predictions.

Both models used stratified sampling and the same random state to keep the train-test split consistent.

## Results

| Evaluation Metric | Model 1 | Model 2 |
|---|---:|---:|
| Training Accuracy | 81.0% | 79.88% |
| Testing Accuracy | 77.0% | 75.5% |
| Cross-Validation Accuracy | 80.2% | 79.5% |
| ROC AUC | 0.849 | 0.847 |

Cross-validation was performed using 5 folds on the training data.

## Visualizations

### 1. Pass/Fail Distribution

Shows the number of students who passed and did not pass based on the selected 70-point cutoff.

![Pass Fail Distribution](./screenshots/lgr1.png)

### 2. Reading Score vs. Math Test Outcome

Explores the relationship between reading scores and the binary math test outcome.

![Reading Score vs Math Outcome](./screenshots/lgr2.png)

### 3. Logistic Regression Sigmoid Curve

Visualizes how the model's predicted probability of passing changes as reading scores increase. The dashed line represents the default 0.5 classification threshold.

![Sigmoid Curve](./screenshots/lgr3.png)

### 4. ROC Curve Comparison

Compares both models across different classification thresholds. The AUC values summarize how well each model distinguishes between students who passed and those who did not.

![ROC Curve Comparison](./screenshots/lgr4.png)

## Key Takeaways

- Reading scores alone provided useful information for predicting math test outcomes.
- Adding writing scores did not meaningfully improve model performance.
- Model 1 achieved slightly higher testing accuracy, cross-validation accuracy, and ROC AUC.
- Both models performed better than the majority-class baseline of 59.1% accuracy.
- The training and testing accuracy gaps were relatively small, with no obvious signs of severe overfitting.

One takeaway from this experiment was that adding more features does not automatically make a model better.

## Concepts Practiced

- Logistic Regression
- Binary Classification
- Feature Selection
- Train-Test Splitting
- Sigmoid Function
- Model Coefficients and Intercepts
- Probability Predictions
- Confusion Matrices
- Precision, Recall, and F1-Score
- Cross-Validation
- ROC Curves and AUC

## Tools & Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## Future Improvements

- Experiment with different classification thresholds.
- Compare logistic regression with other classification algorithms.
- Explore additional features.
- Evaluate models on other datasets.

## Author

**Ricardo Urbina**
