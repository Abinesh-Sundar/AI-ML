# Lesson 10 - Decision Tree on noisy MONK-2 data: pruned vs unpruned
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import accuracy_score

# Load training and test data
train = pd.read_csv('monks2_train.csv')
test = pd.read_csv('monks2_test.csv')
print("Training Dataset:\n", train.head(), "\nShape:", train.shape)
print("Test Dataset shape:", test.shape)

features = ['a1', 'a2', 'a3', 'a4', 'a5', 'a6']
X_train, y_train = train[features].values, train['label']
X_test, y_test = test[features].values, test['label']

# 1. Unpruned tree (grows until all leaves are pure -> fits the noise)
unpruned = DecisionTreeClassifier(criterion='entropy', random_state=42)
unpruned.fit(X_train, y_train)

# 2. Pruned tree (cost-complexity post-pruning: removes branches that add little)
pruned = DecisionTreeClassifier(criterion='entropy', ccp_alpha=0.012, random_state=42)
pruned.fit(X_train, y_train)

# Compare the structure and accuracy of the two trees
for name, model in [("Unpruned", unpruned), ("Pruned", pruned)]:
    print(f"\n{name} Tree: depth = {model.get_depth()}, leaves = {model.get_n_leaves()}")
    print("  Train accuracy:", round(accuracy_score(y_train, model.predict(X_train)), 3))
    print("  Test accuracy :", round(accuracy_score(y_test, model.predict(X_test)), 3))

print("\nPruned tree structure:")
print(export_text(pruned, feature_names=features))
print("Unpruned tree has", len(export_text(unpruned).splitlines()), "lines vs pruned",
      len(export_text(pruned).splitlines()), "lines")

# Pruning by limiting max_depth (manual's method): gini vs entropy
depths = range(1, 11)
acc_gini, acc_entropy = [], []
for d in depths:
    acc_gini.append(accuracy_score(y_test, DecisionTreeClassifier(criterion='gini', max_depth=d, random_state=42).fit(X_train, y_train).predict(X_test)))
    acc_entropy.append(accuracy_score(y_test, DecisionTreeClassifier(criterion='entropy', max_depth=d, random_state=42).fit(X_train, y_train).predict(X_test)))

plt.plot(depths, acc_gini, label='gini')
plt.plot(depths, acc_entropy, label='entropy')
plt.xlabel('max_depth')
plt.ylabel('test accuracy')
plt.title('Decision Tree: accuracy vs depth')
plt.legend()
plt.show()
