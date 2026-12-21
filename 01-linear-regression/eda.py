import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


df = pd.read_csv('datasets/StudentsPerformance.csv')
print(df.head())


print(df.info())
print(df.describe())

print("Duplicate rows:", df.duplicated().sum())

for column in df.columns:
    print(f"Column: {column}")
    print(df[column].unique())
    print("\n")

print(df.isnull().sum())

print(df.select_dtypes(include='number').corr())

# looking at our values and value types our dataset looks ready for visualzation and analysis

#histogram of all our reading scores, math scores and reading scores
histogram = df.hist(figsize=(10, 10))
plt.show()

#scatterplot that shows the relationship between math scores and reading scores
scatterplot = df.plot.scatter(x='math score', y='reading score', alpha=0.5, linestyle='--') 
plt.show()
#scatterplot that shows the relationship between math scores and writing scores
scatterplot = df.plot.scatter(x='math score', y='writing score', alpha=0.5, linestyle='--')
plt.show()

for column in df.select_dtypes(include='number').columns:
    print(f"Column: {column}")
    print(f"Mean: {df[column].mean()}")
    print(f"Median: {df[column].median()}")
    print("\n")

# on mean, reading scores > writing scores > math scores