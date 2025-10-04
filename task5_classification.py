# ===============================================
# Task 5 - Decision Trees & Random Forests (Classification)
# ===============================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier, export_graphviz
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import graphviz

# ----------------------------------
# Step 1: Load dataset
# ----------------------------------
df = pd.read_csv("heart.csv")  # Make sure this file is in same folder
print("Dataset Shape:", df.shape)
print(df.head())

# ----------------------------------
# Step 2: Split data
# ----------------------------------
X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----------------------------------
# Step 3: Train Decision Tree
# ----------------------------------
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)
y_pred_dt = dt.predict(X_test)

print("\nDecision Tree Accuracy:", accuracy_score(y_test, y_pred_dt))
print(classification_report(y_test, y_pred_dt))

# ----------------------------------
# Step 4: Visualize Decision Tree
# ----------------------------------
dot_data = export_graphviz(
    dt,
    out_file=None,
    feature_names=X.columns,
    class_names=["No Disease", "Disease"],
    filled=True,
    rounded=True
)
graph = graphviz.Source(dot_data)
graph.render("decision_tree_classification")
print("\nDecision tree visualization saved as 'decision_tree_classification.pdf'")

# ----------------------------------
# Step 5: Analyze Overfitting (max_depth)
# ----------------------------------
train_acc, test_acc = [], []
for depth in range(1, 15):
    model = DecisionTreeClassifier(max_depth=depth, random_state=42)
    model.fit(X_train, y_train)
    train_acc.append(model.score(X_train, y_train))
    test_acc.append(model.score(X_test, y_test))

plt.plot(range(1, 15), train_acc, label="Train Accuracy")
plt.plot(range(1, 15), test_acc, label="Test Accuracy")
plt.xlabel("Tree Depth")
plt.ylabel("Accuracy")
plt.title("Overfitting Analysis - Decision Tree")
plt.legend()
plt.show()

# ----------------------------------
# Step 6: Random Forest
# ----------------------------------
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

print("\nRandom Forest Accuracy:", accuracy_score(y_test, y_pred_rf))
print(classification_report(y_test, y_pred_rf))

# ----------------------------------
# Step 7: Feature Importance
# ----------------------------------
importances = rf.feature_importances_
fi_df = pd.DataFrame({'Feature': X.columns, 'Importance': importances})
fi_df = fi_df.sort_values(by='Importance', ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=fi_df, palette='viridis')
plt.title('Feature Importance - Random Forest')
plt.show()

# ----------------------------------
# Step 8: Cross-validation
# ----------------------------------
cv_scores = cross_val_score(rf, X, y, cv=5)
print("\nCross Validation Scores:", cv_scores)
print("Average CV Accuracy:", np.mean(cv_scores))
