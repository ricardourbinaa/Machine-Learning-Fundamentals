# Logistic Regression: Predicting Student Math Performance

## Overview

This project explores logistic regression, a supervised machine learning algorithm used for binary classification.

Using the Students Performance dataset, I built two models to predict whether a student would pass a math test based on their reading and writing scores.

The goal was to understand how logistic regression works, experiment with different input features, and evaluate how well the models performed.

## Dataset

The project uses the Students Performance dataset, containing 1,000 student records and 8 original columns.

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

### 1. Reading Score vs. Math Test Outcome

A scatterplot exploring how reading scores relate to whether a student passed or failed the math test.

![Reading Score vs Math Outcome](<./screenshots/lgr1.png>)

### 2. Distribution of Math Test Results

A countplot showing how many students passed and failed using the 70-point cutoff.

![Pass Fail Distribution](<./screenshots/lgr2.png>)

### 3. Logistic Regression Sigmoid Curve

Visualizes the predicted probability of passing as reading scores increase. The dashed horizontal line represents the default 0.5 classification threshold.

![Sigmoid Curve](<./screenshots/lgr3.png>)

### 4. ROC Curve - Model 1

Shows the performance of the first model, which uses reading score alone. The AUC summarizes how well the model distinguishes between students who passed and failed across different classification thresholds.

![Model 1 ROC Curve](<./screenshots/lgr4.png>)

### 5. ROC Curve - Model 2

Shows the performance of the second model, which uses both reading and writing scores. This allows us to compare whether adding another feature improves classification performance.

![Model 2 ROC Curve](<./screenshots/lgr5.png>)

## Model Evaluation

I evaluated the models using several classification metrics:

- **Accuracy:** Percentage of correct predictions.
- **Precision:** How many predicted passes were actually passes.
- **Recall:** How many actual passes the model correctly identified.
- **F1-Score:** Balance between precision and recall.
- **Confusion Matrix:** Breakdown of correct and incorrect predictions.
- **Cross-Validation:** Evaluates model performance across multiple data splits.
- **ROC-AUC:** Measures how well the model distinguishes between the two classes across different classification thresholds.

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
