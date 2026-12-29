
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay


# loading dataset
df = pd.read_csv("datasets/breastcancer.csv")

X = df.drop(columns=["id", "diagnosis", "Unnamed: 32"]).to_numpy(dtype=float)
y = df["diagnosis"].to_numpy()


#splitting into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=2, stratify=y
)


#implementing knn from scratch
def euclidean_distance(a, b):
    return np.sqrt(np.sum((b - a) ** 2))


class KNN:
    def __init__(self, k):
        self.k = k

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y

    def predict(self, new_points):
        predictions = [self.predict_class(point) for point in new_points]
        return np.array(predictions)

    def predict_class(self, new_point):
        distances = [
            euclidean_distance(point, new_point)
            for point in self.X_train
        ]

        k_nearest_indices = np.argsort(distances)[:self.k]
        k_nearest_labels = self.y_train[k_nearest_indices]

        return Counter(k_nearest_labels).most_common(1)[0][0]


#visualizing training data
plt.figure(figsize=(8, 5))

plt.scatter(
    X_train[y_train == "B", 0],
    X_train[y_train == "B", 1],
    color="tab:green",
    label="Benign"
)

plt.scatter(
    X_train[y_train == "M", 0],
    X_train[y_train == "M", 1],
    color="tab:red",
    label="Malignant"
)

plt.xlabel("Radius Mean")
plt.ylabel("Texture Mean")
plt.title("Training Data: Benign vs. Malignant")
plt.legend()
plt.show()


#testing different k values using cross-validation
k_values = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21]

kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=2)

cv_results = []

for k in k_values:
    fold_accuracies = []

    for train_index, val_index in kf.split(X_train, y_train):

        X_fold_train = X_train[train_index]
        X_fold_val = X_train[val_index]

        y_fold_train = y_train[train_index]
        y_fold_val = y_train[val_index]

        # scaling using only the fold training data
        mean = np.mean(X_fold_train, axis=0)
        std = np.std(X_fold_train, axis=0)
        std[std == 0] = 1

        X_fold_train = (X_fold_train - mean) / std
        X_fold_val = (X_fold_val - mean) / std

        knn = KNN(k)
        knn.fit(X_fold_train, y_fold_train)

        predictions = knn.predict(X_fold_val)

        accuracy = np.mean(predictions == y_fold_val)
        fold_accuracies.append(accuracy)

    mean_accuracy = np.mean(fold_accuracies)
    cv_results.append(mean_accuracy)

    print(f"K={k}: CV Accuracy = {mean_accuracy * 100:.2f}%")


#selecting the best k
best_k_index = np.argmax(cv_results)
best_k = k_values[best_k_index]

print(f"\nBest K: {best_k}")
print(f"Cross-validation accuracy: {cv_results[best_k_index] * 100:.2f}%")


#visualizing cross-validation results
plt.figure(figsize=(8, 5))

plt.plot(k_values, np.array(cv_results) * 100, marker="o")

plt.xlabel("Number of Neighbors (K)")
plt.ylabel("Mean Accuracy (%)")
plt.title("KNN 5-Fold Cross-Validation")
plt.xticks(k_values)
plt.grid(True)
plt.show()


#scaling full training and testing data
mean = np.mean(X_train, axis=0)
std = np.std(X_train, axis=0)
std[std == 0] = 1

X_train_scaled = (X_train - mean) / std
X_test_scaled = (X_test - mean) / std


#training final model
knn = KNN(best_k)
knn.fit(X_train_scaled, y_train)

predictions = knn.predict(X_test_scaled)

accuracy = np.mean(predictions == y_test) * 100

print(f"\nFinal Test Accuracy: {accuracy:.2f}%")


#visualizing test predictions
plt.figure(figsize=(8, 5))

plt.scatter(
    X_test[predictions == "B", 0],
    X_test[predictions == "B", 1],
    color="tab:green",
    label="Predicted Benign",
    marker="x"
)

plt.scatter(
    X_test[predictions == "M", 0],
    X_test[predictions == "M", 1],
    color="tab:red",
    label="Predicted Malignant",
    marker="x"
)

plt.xlabel("Radius Mean")
plt.ylabel("Texture Mean")
plt.title(f"Test Predictions (K={best_k})")
plt.legend()
plt.show()


#evaluating final model
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions, labels=["B", "M"]))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    labels=["B", "M"],
    target_names=["Benign", "Malignant"]
))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    predictions,
    labels=["B", "M"],
    display_labels=["Benign", "Malignant"]
)

plt.title(f"Confusion Matrix (K={best_k})")
plt.show()
