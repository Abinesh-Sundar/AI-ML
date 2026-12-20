# Lesson 9 - k-Nearest Neighbour classification on the Iris dataset
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load the dataset
dataset = pd.read_csv('iris.csv')
print(dataset.head())

X = dataset.iloc[:, :-1].values     # 4 features
y = dataset.iloc[:, -1].values      # species

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train KNN with k = 5 (Euclidean distance by default)
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
y_pred = knn.predict(X_test)

# Show correct and wrong predictions
print("\nActual            Predicted         Result")
for actual, pred in zip(y_test, y_pred):
    print(f"{actual:<17} {pred:<17} {'Correct' if actual == pred else 'Wrong'}")

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

# Accuracy for different values of k
ks = range(1, 16)
acc = [accuracy_score(y_test, KNeighborsClassifier(n_neighbors=k).fit(X_train, y_train).predict(X_test)) for k in ks]

plt.plot(ks, acc, marker='o')
plt.title('KNN: Accuracy vs k')
plt.xlabel('k (number of neighbours)')
plt.ylabel('Accuracy')
plt.show()
