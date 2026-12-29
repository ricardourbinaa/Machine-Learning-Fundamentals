
# Breast Cancer Wisconsin — KNN Classification

## Overview

Explored the Breast Cancer Wisconsin (Diagnostic) dataset using Python and implemented a K-Nearest Neighbors (KNN) classification algorithm from scratch using NumPy.

The goal was to understand the relationships between tumor measurements and diagnosis, implement a distance-based classification algorithm, and evaluate its ability to distinguish between benign and malignant samples.

## Dataset

- **Observations:** 569
- **Numerical features:** 30
- **Target:** `diagnosis`
- **Classes:** Benign (B) and Malignant (M)

| Diagnosis | Samples | Percentage |
|---|---:|---:|
| Benign | 357 | 62.7% |
| Malignant | 212 | 37.3% |

The dataset contains measurements of cell nuclei, including radius, texture, perimeter, area, smoothness, and compactness.

## Data Cleaning

- Removed `id` because it is an identifier.
- Removed `Unnamed: 32` because it contained only missing values.
- Checked for duplicate rows and missing values.
- Compared numerical feature averages across diagnosis groups.

---

# Exploratory Data Analysis

## Visualizations & Findings

### Diagnosis Distribution

![Diagnosis Distribution](screenshots/bc1.png)

The dataset contains more benign than malignant samples, with benign cases representing 62.7% of observations.

### Radius vs. Texture

![Radius vs Texture](screenshots/bc2.png)

Malignant samples generally have larger mean radius values, although there is overlap between the two groups.

### Feature Comparisons

![Feature Boxplots](screenshots/bc3.png)

Radius, perimeter, and area measurements show noticeably higher median values for malignant samples.

### Feature Correlations

![Correlation Heatmap](screenshots/bc4.png)

Radius, perimeter, and area measurements show strong positive correlations, suggesting some features contain overlapping information.

### Feature Distributions

![Radius Distribution](screenshots/bc5.png)

![Texture Distribution](screenshots/bc6.png)

![Smoothness Distribution](screenshots/bc7.png)

The distributions show that individual measurements differ in how clearly they distinguish between benign and malignant samples.

## Key EDA Findings

- Malignant samples generally have larger radius, perimeter, and area measurements.
- Mean radius shows noticeable separation between diagnosis groups.
- Texture and smoothness show more overlap.
- Several numerical features are strongly correlated.
- The dataset contains more benign than malignant observations.

---

# KNN Classification

## Data Preprocessing

The dataset was separated into features (`X`) and target labels (`y`).

The data was split into:

- **80% training data**
- **20% testing data**

Stratified splitting was used to maintain approximately the same class proportions in both sets.

### Feature Standardization

Since KNN relies on calculating distances, features with larger numerical ranges can disproportionately influence the results.

I standardized the features using the mean and standard deviation of the training data.

\[
z = \frac{x-\mu}{\sigma}
\]

The same training mean and standard deviation were applied to the testing data to prevent data leakage.

## KNN Implementation

I implemented the KNN algorithm using NumPy rather than relying on Scikit-learn's KNN implementation.

The algorithm follows these steps:

1. Calculate the Euclidean distance between a new data point and every training sample.
2. Sort the distances to identify the nearest neighbors.
3. Select the K closest neighbors.
4. Count the class labels of those neighbors.
5. Assign the most common class as the prediction.

### Euclidean Distance

The distance between two points is calculated using:

\[
d(a,b)=\sqrt{\sum_{i=1}^{n}(a_i-b_i)^2}
\]

## Selecting K

I tested multiple values of K using 5-fold stratified cross-validation.

Each fold calculated its own standardization parameters using only its training data, preventing information from the validation fold from leaking into preprocessing.

The highest average cross-validation accuracy was achieved with **K=5**.

### Cross-Validation Results

| K | Mean Accuracy |
|---:|---:|
| 1 | 95.60% |
| 3 | 97.58% |
| 5 | 98.02% |
| 7 | 97.80% |
| 9 | 97.80% |
| 11 | 97.80% |
| 13 | 96.92% |
| 15 | 96.92% |
| 17 | 96.70% |
| 19 | 96.26% |
| 21 | 95.82% |

### Cross-Validation Visualization

![KNN Cross Validation](screenshots/knn2.png)

## Model Evaluation

After selecting K=5, I trained the final model using the full training set and evaluated it on the held-out test set.

### Final Results

| Metric | Result |
|---|---:|
| Best K | 5 |
| Cross-validation accuracy | 98.02% |
| Test accuracy | 95.61% |
| Correct predictions | 109 / 114 |

### Training Data

![Training Data](screenshots/knn1.png)

The training data visualization shows the relationship between mean radius and mean texture for both diagnosis groups.

### Test Predictions

![Test Predictions](screenshots/knn3.png)

The model's predictions on the held-out test data show how KNN classified previously unseen samples.

### Confusion Matrix

| Actual / Predicted | Benign | Malignant |
|---|---:|---:|
| Benign | 72 | 0 |
| Malignant | 5 | 37 |

![Confusion Matrix](screenshots/knn4.png)

The model correctly classified all 72 benign samples and 37 of the 42 malignant samples.

### Classification Report

| Metric | Benign | Malignant |
|---|---:|---:|
| Precision | 0.94 | 1.00 |
| Recall | 1.00 | 0.88 |
| F1-score | 0.97 | 0.94 |

The model achieved 95.61% overall test accuracy.

However, five malignant samples were incorrectly classified as benign. This highlights why accuracy alone is not sufficient when evaluating classification models.

Recall is particularly important for the malignant class because it measures how many actual malignant samples were correctly identified.

---

## Key Takeaways

Through this project, I gained a better understanding of:

- How distance-based classification algorithms work.
- Implementing KNN from scratch using NumPy.
- Calculating Euclidean distance.
- Why feature standardization matters.
- Using stratified train/test splitting and cross-validation.
- Selecting hyperparameters using validation performance.
- Evaluating classification models with precision, recall, F1-score, and confusion matrices.

One of the biggest takeaways was understanding that a model can achieve high overall accuracy while still making important mistakes within a particular class.

## Tools & Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn (data splitting and evaluation metrics)
