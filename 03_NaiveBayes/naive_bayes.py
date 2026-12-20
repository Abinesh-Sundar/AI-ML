# Lesson 6 - Naive Bayesian Classifier (Gaussian) on diabetes dataset
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report

# Load the dataset
dataset = pd.read_csv('diabetes.csv')
print(dataset.head())
print("Shape:", dataset.shape)

x = dataset.iloc[:, 0:8].values     # 8 features
y = dataset.iloc[:, 8].values       # Outcome (0 = not diabetic, 1 = diabetic)

# Accuracy on a few different test sets (different split sizes)
print("\nAccuracy for different test sets:")
for size in [0.2, 0.3, 0.4]:
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=size, random_state=42)
    sc = StandardScaler()
    x_train = sc.fit_transform(x_train)
    x_test = sc.transform(x_test)

    classifier = GaussianNB()
    classifier.fit(x_train, y_train)
    y_pred = classifier.predict(x_test)
    print(f"  Test size {size}: {len(y_test)} samples, Accuracy = {accuracy_score(y_test, y_pred):.3f}")

# Detailed result for the last split (test size 0.4)
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Predict for a new patient
new = [[6, 148, 72, 35, 0, 33.6, 0.627, 50]]
print("New patient prediction (1 = diabetic):", classifier.predict(sc.transform(new))[0])

# Visualise predictions: Glucose vs Age (scaled)
plt.scatter(x_test[:, 1], x_test[:, 7], c=y_pred, cmap='coolwarm')
plt.title('Naive Bayes (Test set predictions)')
plt.xlabel('Glucose (scaled)')
plt.ylabel('Age (scaled)')
plt.show()
