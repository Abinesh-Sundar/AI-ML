# Lesson 12 - Support Vector Classification with a linear kernel (breast cancer)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load the dataset
df = pd.read_csv('breast-cancer-data.csv')
print(df.head())
print("Classes:", df['diagnosis'].value_counts().to_dict())   # M = malignant, B = benign

# Use 2 features (as in the manual) so the hyperplane can be plotted
X = df[['radius_mean', 'concavity_mean']].values
y = df['diagnosis'].map({'M': 1, 'B': 0}).values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# Train SVC with linear kernel
model = SVC(kernel='linear', C=1.0)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("\nNumber of support vectors:", len(model.support_vectors_))
print("Weights (w):", model.coef_[0], " Bias (b):", model.intercept_[0])
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred, target_names=['Benign', 'Malignant']))

# Plot points and the separating line  w1*x1 + w2*x2 + b = 0
w, b = model.coef_[0], model.intercept_[0]
xs = np.linspace(X_train[:, 0].min(), X_train[:, 0].max(), 50)
plt.scatter(X_train[y_train == 0, 0], X_train[y_train == 0, 1], marker='_', color='green', label='Benign')
plt.scatter(X_train[y_train == 1, 0], X_train[y_train == 1, 1], marker='+', color='red', label='Malignant')
plt.plot(xs, -(w[0] * xs + b) / w[1], 'k-', label='Hyperplane')
plt.xlabel('radius_mean (scaled)')
plt.ylabel('concavity_mean (scaled)')
plt.title('Linear SVC')
plt.legend()
plt.show()
