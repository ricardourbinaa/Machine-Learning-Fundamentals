# Logistic Regression: Predicting Student Math Performance

## Overview

This project explores logistic regression, a supervised machine learning algorithm used for binary classification.

Using the Students Performance dataset, I built models to predict whether a student would pass a math test based on their reading and writing scores.

The goal was to understand how logistic regression works, evaluate its performance, and compare models using different features.

## Dataset

**Dataset:** Students Performance

- 1,000 student records
- 8 original columns
- Academic scores in math, reading, and writing
- Additional demographic and educational information

The dataset was used to create a binary target variable:

- `1` = Passed (math score >= 70)
- `0` = Did not pass (math score < 70)

The 70-point cutoff was selected for this project.

## Models

I trained and compared two logistic regression models.

### Model 1: Reading Score

- Input: Reading score
- Target: Pass/fail status
- Test accuracy: 77.0%
- Cross-validation accuracy: 80.2%
- ROC AUC: 0.849

### Model 2: Reading + Writing Scores

- Inputs: Reading score and writing score
- Target: Pass/fail status
- Test accuracy: 75.5%
- Cross-validation accuracy: 79.5%
- ROC AUC: 0.847

Both models used an 80/20 train-test split with stratified sampling and `random_state=42`.

## Visualizations

### 1. Pass/Fail Distribution

![Pass Fail Distribution](./screenshots/lg1.png)

### 2. Sigmoid Curve

![Sigmoid Curve](./screenshots/lg2.png)

### 3. ROC Curve - Model 1

![ROC Curve Model 1](./screenshots/lg3.png)

### 4. ROC Curve Comparison

![ROC Curve Comparison](./screenshots/lg4.png)

## Model Evaluation

I evaluated the models using several classification metrics:

- **Accuracy:** Percentage of correct predictions.
- **Precision:** How many predicted passes were actually passes.
- **Recall:** How many actual passes the model correctly identified.
- **F1-score:** Balance between precision and recall.
- **Confusion Matrix:** Breakdown of correct and incorrect predictions.
- **Cross-validation:** Evaluates model performance across multiple data splits.
- **ROC-AUC:** Measures how well the model distinguishes between the two classes across classification thresholds.

## Key Findings

- Reading scores alone provided useful information for predicting math performance.
- Adding writing scores did not improve performance in this experiment.
- Model 1 achieved a slightly higher accuracy and ROC-AUC than Model 2.
- Both models performed better than the majority-class baseline accuracy of 59.1%.
- Cross-validation results were relatively consistent across the five folds.

The difference between the models was small, so these results do not establish that reading scores are universally better predictors than writing scores.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## Concepts Practiced

- Logistic Regression
- Binary Classification
- Train-Test Splitting
- Feature Selection
- Sigmoid Function
- Model Coefficients and Intercepts
- Probability Predictions
- Confusion Matrices
- Precision, Recall, and F1-score
- Cross-Validation
- ROC Curves and AUC
