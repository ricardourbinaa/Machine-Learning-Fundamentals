# Decision Trees: Breast Cancer Classification

## Overview

This project explores Decision Tree Classification using the Breast Cancer Wisconsin (Diagnostic) dataset. The goal was to build a model that can classify tumors as benign or malignant based on measurements of cell nuclei.

I focused on understanding how decision trees make predictions, how feature splits work, and how changing tree depth affects model performance.

## Model

I used Scikit-learn's `DecisionTreeClassifier` to build the classification model.

The dataset was split into training and testing sets using an 80/20 split. The model used Gini impurity to determine the best feature and threshold for each split.

I also experimented with different values of `max_depth` to see how limiting the depth of the tree affected its ability to generalize to unseen data.

## Results

The final model achieved the following results:

| Metric | Result |
|---|---:|
| Training Accuracy | 100% |
| Testing Accuracy | 94.74% |
| Correct Predictions | 108 / 114 |
| Incorrect Predictions | 6 / 114 |

The model performed well on the test set, correctly classifying 108 of the 114 observations.

## Visualizations

### 1. Decision Tree Structure

The tree visualization shows how the model makes classification decisions using feature thresholds. Each split narrows down the possible classification until a final prediction is reached.

![Decision Tree Visualization](screenshots/dt1.png)

### 2. Training vs Testing Accuracy

I tested different maximum tree depths to compare training and testing accuracy.

![Training vs Testing Accuracy](screenshots/dt2.png)

Testing accuracy improved up to a depth of 3, then remained at 94.74% as the tree became deeper. Meanwhile, training accuracy continued increasing until it reached 100%.

This suggests that deeper trees were fitting the training data more closely without improving performance on unseen data.

## Model Evaluation

The confusion matrix provides a closer look at the model's predictions.

| | Predicted Benign | Predicted Malignant |
|---|---:|---:|
| Actual Benign | 68 | 3 |
| Actual Malignant | 3 | 40 |

The model correctly classified all but six observations. Three malignant samples were incorrectly classified as benign, while three benign samples were incorrectly classified as malignant.

One important takeaway is that accuracy alone does not tell the whole story. Looking at the confusion matrix helps identify the types of mistakes the model makes.

## Key Takeaways

- Decision trees make predictions by splitting data using feature values and thresholds.
- Gini impurity helps determine which splits produce more clearly separated groups.
- Increasing tree depth can improve training accuracy without improving testing accuracy.
- A deeper tree is not necessarily a better model.
- Confusion matrices provide more detail about classification performance than accuracy alone.

## Concepts Practiced

- Decision Tree Classification
- Gini Impurity
- Feature Splitting
- Maximum Tree Depth (`max_depth`)
- Model Training and Testing
- Overfitting
- Feature Importance
- Confusion Matrix
- Model Evaluation

## Tools & Libraries

- Python
- Jupyter Notebook
- Pandas
- Matplotlib
- Scikit-learn
