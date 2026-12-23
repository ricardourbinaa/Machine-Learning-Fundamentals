from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from sklearn.model_selection import cross_val_score
from sklearn.metrics import roc_curve, roc_auc_score
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# using the same dataset, were going to find the probability of a student passing the math test 
df = pd.read_csv('datasets/StudentsPerformance.csv')

#making a new column that tells us the result of the test the students took, 1 = passed, 0 = failed
df["passed"] = (df["math score"] >= 70).astype(int)

#first visual, reading score and math passed outcome
plt.scatter(df["reading score"], df["passed"], alpha=.5)
plt.xlabel("Reading Score")
plt.ylabel("Passed (0 = No, 1 = Yes)")
plt.title("Reading Score vs Math Test Outcome")
plt.show()

#how many pass? how many fails
print(df["passed"].value_counts())
print(df["passed"].value_counts(normalize=True) * 100)

#countplot of passed vs failed math test 
sns.countplot(x = "passed", data=df)
plt.xlabel("Count of results of math test")
plt.show()

# initializing
X = df[["reading score"]]
y = df["passed"]

#creating test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
#print(X_train.shape)
#print(X_test.shape)

#creating logistic regression model
model1 = LogisticRegression()

#fiting the model with our training data
model1.fit(X_train, y_train)

#accuracy of our model
y_pred = model1.predict(X_test)
print("Accuracy:", model1.score(X_test, y_test))
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

#taking a peek at the probalilaties 
y_prob = model1.predict_proba(X_test)
print(y_prob[:10])

#generate reading scores across the dataset's range
reading_scores = np.linspace(
    df["reading score"].min(),
    df["reading score"].max(),
    300
).reshape(-1, 1)

#predict prob of passing math
probabilities = model1.predict_proba(reading_scores)[:, 1]

#plotting sigmoid curve
plt.scatter(
    X_test["reading score"],
    y_test,
    alpha=0.3,
    label="Actual outcomes"
)
plt.plot(
    reading_scores,
    probabilities,
    color="red",
    label="Predicted probability"
)
plt.axhline(0.5, linestyle="--", color="gray",label="50% threshold")
plt.xlabel("Reading Score")
plt.ylabel("Probability of Passing Math")
plt.title("Logistic Regression Sigmoid Curve")
plt.legend()
plt.show()

#examining models coeffients
print("Coefficents:", model1.coef_)
print("Intercept:", model1.intercept_)

#manually calculating probability for a reading score of 75
reading_score = 75
z = model1.intercept_[0] + model1.coef_[0][0] * reading_score
probability = 1/ (1 + np.exp(-z))
print("Logit:", z)
print("Probability of passing:", probability)
print(model1.predict_proba(pd.DataFrame({"reading score": [75]})))

#manually calculating probility for reading scores 
for score in [40, 50, 60, 70, 75, 80, 90, 100]:
    z = model1.intercept_[0] + model1.coef_[0][0] * score
    probability = 1 / (1 + np.exp(-z))
    print(f"Reading Score: {score} | Probability of Passing: {probability:.2%}")

#do to the simplicity of the first model, we dont get as accurate results as what we'd want
X2 = df[["reading score", "writing score"]]
y = df["passed"]
X2_train, X2_test, y2_train, y2_test = train_test_split(X2, y, test_size=.2, random_state=42, stratify=y)

model2 = LogisticRegression()
model2.fit(X2_train, y2_train)
y2_pred = model2.predict(X2_test)

#find our accruacy for model2
print("Model 2 Accuracy:", model2.score(X2_test, y2_test))

print("\nConfusion Matrix:")
print(confusion_matrix(y2_test, y2_pred))

print("\nClassification Report:")
print(classification_report(y2_test, y2_pred))

print("\nCoefficients:", model2.coef_)
print("Intercept:", model2.intercept_)

#model 2 peforms slightly worse than model1, we could check to see if overfitting was the issue
print("MODEL 1")
print("Training Accuracy:", model1.score(X_train, y_train))
print("Testing Accuracy:", model1.score(X_test, y_test))

print("\nMODEL 2")
print("Training Accuracy:", model2.score(X2_train, y2_train))
print("Testing Accuracy:", model2.score(X2_test, y2_test))
#no obvious signs of severe overfitting 
#now we can cross validate
#model 1
cv_scores = cross_val_score(
    model1,
    X,
    y,
    cv=5,
    scoring="accuracy"
)
print("Model 1 \nCross validation scores:", cv_scores)
print("Average accuracy:", cv_scores.mean())
print("Standard deviation:", cv_scores.std())

#model 2
cv_scores = cross_val_score(
    model2,
    X2,
    y,
    cv=5,
    scoring="accuracy"
)
print("Model 2 \nCross validation scores:", cv_scores)
print("Average accuracy:", cv_scores.mean())
print("Standard deviation:", cv_scores.std())
#overrall model 1 performs better despite being given less information
# lets test our models against different ROC curves, maybe we can further optimize our model

#model 1 
y1_prob = model1.predict_proba(X_test)[:, 1]
fpr1, tpr1, thresholds1 = roc_curve(y_test, y1_prob)

auc1 = roc_auc_score(y_test, y1_prob)

print("Model 1 AUC:", auc1)

#visualize the ROC curve for model 1
plt.figure(figsize=(8, 6))
plt.plot(fpr1, tpr1, label=f"Model 1 (AUC = {auc1:.3f})")
plt.plot([0,1], [0,1], linestyle ="--", color="gray", label= "Random Classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Logistic Regression")
plt.legend()
plt.grid()
plt.show()

# model 2 
y2_prob = model2.predict_proba(X2_test)[:, 1]
fpr2, tpr2, thresholds2 = roc_curve(y2_test, y2_prob)
auc2 = roc_auc_score(y2_test, y2_prob)

print("Model 2 AUC:", auc2)

#visualize the ROC curve for model 1
plt.figure(figsize=(8, 6))
plt.plot(fpr2, tpr2, label=f"Model 2 (AUC = {auc2:.3f})")
plt.plot([0,1], [0,1], linestyle ="--", color="gray", label= "Random Classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Logistic Regression")
plt.legend()
plt.grid()
plt.show()

#we can conclude that the second models extra training data doesnt provide
#much insight into predicting the math test pass rate