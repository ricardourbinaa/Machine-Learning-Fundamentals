# Breast Cancer Wisconsin — Exploratory Data Analysis

## Overview

Explored the Breast Cancer Wisconsin (Diagnostic) dataset using Python to understand the data and identify relationships between tumor measurements and diagnosis.

## Dataset

- **Observations:** 569
- **Numerical features:** 30
- **Target:** `diagnosis`
- **Classes:** Benign (B) and Malignant (M)

| Diagnosis | Samples | Percentage |
|---|---:|---:|
| Benign | 357 | 62.7% |
| Malignant | 212 | 37.3% |

## Data Cleaning

- Removed `id` because it is an identifier.
- Removed `Unnamed: 32` because it contained only missing values.
- Checked for duplicate rows and missing values.
- Compared numerical feature averages across diagnosis groups.

## Visualizations & Findings

### Diagnosis Distribution

![Diagnosis Distribution](<./screenshots/bc1.png>)

The dataset contains more benign than malignant samples, with benign cases representing 62.7% of observations.

### Radius vs. Texture

![Radius vs Texture](<./screenshots/bc2.png>)

Malignant samples generally have larger mean radius values, although there is overlap between the two groups.

### Feature Comparisons

![Feature Boxplots](<./screenshots/bc3.png>)

Radius, perimeter, and area measurements show noticeably higher median values for malignant samples.

### Feature Correlations

![Correlation Heatmap](<./screenshots/bc4.png>)

Radius, perimeter, and area measurements show strong positive correlations, suggesting some features contain overlapping information.

### Feature Distributions

![Radius Distribution](<./screenshots/bc5.png>)

![Texture Distribution](<./screenshots/bc6.png>)

![Smoothness Distribution](<./screenshots/bc7.png>)

The distributions show that individual measurements differ in how clearly they distinguish between benign and malignant samples.

## Key Findings

- Malignant samples generally have larger radius, perimeter, and area measurements.
- Mean radius shows noticeable separation between diagnosis groups.
- Texture and smoothness show more overlap.
- Several numerical features are strongly correlated.
- The dataset contains more benign than malignant observations.

## Tools & Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
