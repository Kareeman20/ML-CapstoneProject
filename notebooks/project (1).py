# ML Capstone Project - Heart Disease Analysis
# Student Project (Fixed & Working Version)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import (
    mean_squared_error, r2_score,
    accuracy_score, confusion_matrix,
    precision_score, recall_score,
    silhouette_score
)

import os
os.system('cls' if os.name == 'nt' else 'clear')

# ===============================
# 1. Load Data
# ===============================
data = pd.read_csv('heart.csv')

print(data.info())
print(data.shape)
print(data.head())

# ===============================
# 2. Check Missing Values
# ===============================
print("\nMissing Values:\n", data.isna().sum())

# ===============================
# 3. One-Hot Encoding
# ===============================
categorical_cols = ['cp', 'restecg', 'slope', 'thal']
data_encoded = pd.get_dummies(
    data,
    columns=categorical_cols,
    drop_first=True,
    dtype=int
)

# ===============================
# 4. Boxplots (Outliers)
# ===============================
numeric_cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak', 'ca']

plt.figure(figsize=(18, 10))
for i, col in enumerate(numeric_cols, 1):
    plt.subplot(2, 3, i)
    sns.boxplot(x=data[col])
    plt.title(f'Boxplot of {col}')
plt.tight_layout()
plt.show()

# ===============================
# 5. Scaling (simple & safe)
# ===============================
scaler = StandardScaler()
data_encoded[numeric_cols] = scaler.fit_transform(
    data_encoded[numeric_cols]
)

# ===============================
# 6. Regression Task (Predict AGE)
# ===============================
X_reg = data_encoded.drop(['age', 'target'], axis=1)
y_reg = data_encoded['age']

X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)

lr_model = LinearRegression()
lr_model.fit(X_train_reg, y_train_reg)

y_pred_reg = lr_model.predict(X_test_reg)

mse = mean_squared_error(y_test_reg, y_pred_reg)
rmse = np.sqrt(mse)
r2 = r2_score(y_test_reg, y_pred_reg)

print("\nLinear Regression Evaluation:")
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# ===============================
# 7. Classification Task (Decision Tree)
# ===============================
X_clf = data_encoded.drop('target', axis=1)
y_clf = data_encoded['target']

X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(
    X_clf, y_clf, test_size=0.2, random_state=42
)

dt_model = DecisionTreeClassifier(
    random_state=42,
    max_depth=5
)
dt_model.fit(X_train_clf, y_train_clf)

y_pred_clf = dt_model.predict(X_test_clf)

accuracy = accuracy_score(y_test_clf, y_pred_clf)
cm = confusion_matrix(y_test_clf, y_pred_clf)
precision = precision_score(y_test_clf, y_pred_clf)
recall = recall_score(y_test_clf, y_pred_clf)

print("\nDecision Tree Classification Evaluation:")
print("Accuracy:", accuracy)
print("Confusion Matrix:\n", cm)
print("Precision:", precision)
print("Recall:", recall)
plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Disease", "Disease"],
    yticklabels=["No Disease", "Disease"]
)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix - Decision Tree")
plt.show()

# ===============================
# 8. K-Means Clustering
# ===============================
X_cluster = data_encoded.drop('target', axis=1)

inertia_list = []
K_range = range(1, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_cluster)
    inertia_list.append(kmeans.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(K_range, inertia_list, marker='o')
plt.title("Elbow Method")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.show()

# Final Model
k_optimal = 3
kmeans_final = KMeans(n_clusters=k_optimal, random_state=42)
clusters = kmeans_final.fit_predict(X_cluster)

data_encoded['Cluster'] = clusters

sil_score = silhouette_score(X_cluster, clusters)
print("\nSilhouette Score:", sil_score)

plt.figure(figsize=(8, 5))
plt.scatter(
    data_encoded['age'],
    data_encoded['thalach'],
    c=data_encoded['Cluster'],
    cmap='viridis'
)
plt.xlabel("Age")
plt.ylabel("Max Heart Rate")
plt.title("K-Means Clusters")
plt.show()
