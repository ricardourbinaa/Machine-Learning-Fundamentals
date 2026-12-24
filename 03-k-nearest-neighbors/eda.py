import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

#loading new dataset
df = pd.read_csv('datasets/breastcancer.csv')
print(df.head())


print("Duplicate rows:", df.duplicated().sum())
print(df["diagnosis"].unique())
print(df["diagnosis"].value_counts())
print(df["diagnosis"].value_counts(normalize=True) * 100) #percentage 
print(df.isnull().sum()) 

#we have a large amount of null values in an unnamed column, best action would be to drop

df = df.drop(columns=["id", "Unnamed: 32"])

#for loop that finds which mean on average is higher for each diagnosis
m_higher = 0
b_higher = 0
for col in df.select_dtypes(include="number").columns:

    m_mean = df[df["diagnosis"] == "M"][col].mean()
    b_mean = df[df["diagnosis"] == "B"][col].mean()

    if m_mean > b_mean:
        m_higher += 1
    elif b_mean > m_mean:
        b_higher += 1

print("M has a higher mean:", m_higher)
print("B has a higher mean:", b_higher)
#on average M has a higher mean

#countplot of each diagnosis
sns.countplot(x=df["diagnosis"], palette={"B":"green", "M":"red"})
plt.title("Distribution of Diagnoses")
plt.xlabel("Diagnosis")
plt.ylabel("Number of Samples")
plt.show()

#scatterplot of relation between radius mean and texturemean with diagnosis present
sns.scatterplot(data=df, x="radius_mean", y="texture_mean", hue="diagnosis", palette={"B":"green", "M":"red"})
plt.title("Radius vs. Texture by Diagnosis")
plt.xlabel("Mean Radius")
plt.ylabel("Mean Texture")
plt.show()

#boxplot of radius mean, perimeter mean, area mean and their means split by diagnosis 
features = ["radius_mean", "perimeter_mean", "area_mean"]
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, col in zip(axes, features):
    sns.boxplot(data=df, x="diagnosis", y=col, hue="diagnosis",
                palette={"B": "green", "M": "red"}, legend=False, ax=ax)
    ax.set_title(f"{col} by Diagnosis")
plt.tight_layout()
plt.show()

#heatmap that compares features strongly related
plt.figure(figsize=(16,12))
corr = df.drop(columns="diagnosis").corr()
sns.heatmap(corr, cmap="coolwarm", center=0)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.show()

#histogram comparing diagnosis
features = ["radius_mean", "texture_mean", "smoothness_mean"]
for col in features:
    sns.histplot(data=df, x=col, hue="diagnosis", palette={"B":'green', "M":"red"}, kde=True, element="step")
    plt.title(f"Distribution of {col} by Diagnosis")
    plt.show()