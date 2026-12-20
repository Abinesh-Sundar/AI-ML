# AI & ML Laboratory – Exam Practice Programs

Python programs for the **Artificial Intelligence and Machine Learning Laboratory** (Anna University, CDOE – DMC 8212).
The questions come from the official lab manual. The code is written to be **short enough to reproduce in a practical exam**, but still complete and working.

## Programs

| # | Folder | Program | Manual Lesson | Dataset |
|---|--------|---------|---------------|---------|
| 1 | `01_BFS_DFS` | `bfs_dfs.py` | Lesson 1 – Uninformed Search | none (graph in code) |
| 2 | `02_AStar` | `astar_maze.py`, `astar_graph.py` | Lesson 2 – Informed Search | none (maze / graph in code) |
| 3 | `03_NaiveBayes` | `naive_bayes.py` | Lesson 6 – Naive Bayesian Classifier | `diabetes.csv` |
| 4 | `04_KNN` | `knn.py` | Lesson 9 – k-Nearest Neighbour | `iris.csv` |
| 5 | `05_DecisionTree` | `decision_tree.py` | Lesson 10 – Decision Tree with Pruning (MONK-2) | `monks2_train.csv`, `monks2_test.csv` |
| 6 | `06_SVC` | `svc_linear.py` | Lesson 12 – Support Vector Classification (linear kernel) | `breast-cancer-data.csv` |

## Folder Structure

```
AI-ML/
├── 01_BFS_DFS/        bfs_dfs.py
├── 02_AStar/          astar_maze.py, astar_graph.py
├── 03_NaiveBayes/     naive_bayes.py, diabetes.csv
├── 04_KNN/            knn.py, iris.csv
├── 05_DecisionTree/   decision_tree.py, monks2_train.csv, monks2_test.csv
├── 06_SVC/            svc_linear.py, breast-cancer-data.csv
└── Artificial Intelligence and Machine Learning Laboratory.pdf   (lab manual)
```

The lab manual PDF holds the original questions and reference code for every lesson.

Each folder is self-contained: the program and its CSV sit side by side.

## Setup

Needs Python 3 and these packages (all are used in the lab manual):

```bash
pip install numpy pandas scikit-learn matplotlib
```

No Graphviz / pydot needed. Graphs and trees are printed as text.

## How to Run

Open a terminal **inside the program's folder** (the scripts read the CSV by filename), then run:

```bash
cd 03_NaiveBayes
python naive_bayes.py
```

Every program finishes in a few seconds. The ML programs open one matplotlib plot window at the end; close it to exit.

## What Each Program Does

### 1. BFS and DFS – `01_BFS_DFS/bfs_dfs.py`
- Directed graph stored as an adjacency list (`defaultdict(list)`).
- **BFS** uses a FIFO queue; **DFS** uses recursion (stack / LIFO).
- Output: `BFS from 0 → 0 1 3 2 4`, `DFS from 2 → 2 1 3 4`.

### 2. A* Search – `02_AStar/`
- **`astar_maze.py`** – manual's 10×10 maze, 8-direction moves, Euclidean heuristic, priority queue (`heapq`). Prints the path and draws it on the grid.
- **`astar_graph.py`** – manual's exercise graph (S, A–F, G) with given heuristics. Prints the **queue at each step** with g, h, f values.
  Result: `S → B → E → F → G`, cost **18**.

### 3. Naive Bayes – `03_NaiveBayes/naive_bayes.py`
- `GaussianNB` on the diabetes data (8 features → Outcome), features scaled with `StandardScaler`.
- Accuracy computed on **a few test sets** (test sizes 0.2, 0.3, 0.4), plus confusion matrix, classification report, and a prediction for a new patient.

### 4. KNN – `04_KNN/knn.py`
- `KNeighborsClassifier(n_neighbors=5)` on Iris.
- Prints actual vs predicted (Correct/Wrong), accuracy, confusion matrix, and plots **accuracy vs k**.

### 5. Decision Tree with Pruning – `05_DecisionTree/decision_tree.py`
- Trains an **unpruned** tree and a **pruned** tree (cost-complexity pruning, `ccp_alpha`) on noisy MONK-2 data.
- Compares depth, number of leaves, train/test accuracy, and prints the tree structure (`export_text`).
- Plots test accuracy vs `max_depth` for gini and entropy (the manual's pruning method).

| Tree | Depth | Leaves | Train Acc | Test Acc |
|------|-------|--------|-----------|----------|
| Unpruned | 10 | 58 | 1.00 | 0.85 |
| Pruned | 7 | 35 | 0.94 | 0.85 |

→ The pruned tree is much smaller with the same test accuracy: it stops memorising the noisy labels.

### 6. Linear SVC – `06_SVC/svc_linear.py`
- `SVC(kernel='linear')` on two features (`radius_mean`, `concavity_mean`) as in the manual. Diagnosis M/B → 1/0.
- Prints support vectors, weights `w` and bias `b`, accuracy, confusion matrix, and plots the **separating hyperplane** `w1·x1 + w2·x2 + b = 0`.

## How the Datasets Were Created

Datasets are kept small so every program runs quickly.

| File | Rows | Source |
|------|------|--------|
| `diabetes.csv` | 200 | **Generated.** Same 9 columns as the Pima Indians Diabetes dataset; diabetic rows have higher Glucose, BMI, Age, etc. |
| `iris.csv` | 150 | **Real** Iris dataset (exported from scikit-learn). |
| `monks2_test.csv` | 432 | **Generated** from the real MONK-2 rule: `label = 1` when **exactly two** of a1–a6 equal 1. All 432 combinations. |
| `monks2_train.csv` | 169 | Random 169 rows of the above, with **~5% labels flipped** (noise, as the question asks). |
| `breast-cancer-data.csv` | 200 | **Real** Wisconsin Breast Cancer data (from scikit-learn), sampled to 200 rows, renamed to Kaggle-style columns (`radius_mean`, `diagnosis` = M/B, …). |

Fixed random seeds (`random_state=42`) are used, so results are the same on every run.

## Differences from the Manual

- **pydot / pydotplus removed.** They need Graphviz installed. Traversals and trees are shown as text instead.
- **BFS/DFS** use one graph (the manual's DFS graph, which includes node 4), so BFS prints `0 1 3 2 4`.
- **A\* graph exercise:** the given heuristic is *inconsistent* (h(S)=17 > 6 + h(A)=10). A basic A* with a closed list returns the wrong path (cost 19). This version re-opens a node when a cheaper path is found, giving the correct optimal cost **18**.
- **Decision tree** uses cost-complexity pruning for the pruned tree, because a depth-4 tree is too shallow for MONK-2 (it did worse than the unpruned tree).
- **SVC** uses scikit-learn's `SVC(kernel='linear')` instead of the manual's hand-written gradient-descent version.

## Quick Viva Notes

- **BFS** – FIFO queue, complete, optimal when all step costs are equal. **DFS** – LIFO/stack, not optimal.
- **A\*** – `f(n) = g(n) + h(n)`; optimal if `h` is admissible (never overestimates).
- **Naive Bayes** – Bayes theorem + assumes features are independent; Gaussian NB for continuous features.
- **KNN** – lazy learner; classify by majority vote of the k nearest points (Euclidean distance).
- **Decision Tree** – splits on entropy / information gain or Gini; **pruning** removes branches to reduce overfitting.
- **SVM** – finds the hyperplane with maximum margin; support vectors are the points closest to it.
