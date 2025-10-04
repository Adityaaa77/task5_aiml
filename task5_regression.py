# ===============================================
# Task 5 - Decision Trees & Random Forests (Regression)
# ===============================================

import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------------------------
# Step 1: Load dataset
# ----------------------------------
data = fetch_california_housing(as_frame=True)
df = data.frame
print("Dataset Shape:", df.shape)
print(df.head())

X = df.drop("MedHouseVal", axis=1)
y = df["MedHouseVal"]

# ----------------------------------
# Step 2: Split data
# ----------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----------------------------------
# Step 3: Decision Tree Regressor
# ----------------------------------
dt = DecisionTreeRegressor(random_state=42)
dt.fit(X_train, y_train)
y_pred_dt = dt.predict(X_test)

print("\nDecision Tree R² Score:", r2_score(y_test, y_pred_dt))
print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred_dt))

# ----------------------------------
# Step 4: Control Tree Depth
# ----------------------------------
train_r2, test_r2 = [], []
for depth in range(1, 15):
    model = DecisionTreeRegressor(max_depth=depth, random_state=42)
    model.fit(X_train, y_train)
    train_r2.append(model.score(X_train, y_train))
    test_r2.append(model.score(X_test, y_test))

plt.plot(range(1, 15), train_r2, label="Train R²")
plt.plot(range(1, 15), test_r2, label="Test R²")
plt.xlabel("Tree Depth")
plt.ylabel("R² Score")
plt.title("Overfitting Analysis - Decision Tree Regressor")
plt.legend()
plt.show()

# ----------------------------------
# Step 5: Random Forest Regressor
# ----------------------------------
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

print("\nRandom Forest R² Score:", r2_score(y_test, y_pred_rf))
print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred_rf))

# ----------------------------------
# Step 6: Feature Importance
# ----------------------------------
importances = rf.feature_importances_
fi_df = pd.DataFrame({'Feature': X.columns, 'Importance': importances})
fi_df = fi_df.sort_values(by='Importance', ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=fi_df, palette='coolwarm')
plt.title('Feature Importance - Random Forest Regressor')
plt.show()

# ----------------------------------
# Step 7: Cross-validation
# ----------------------------------
cv_scores = cross_val_score(rf, X, y, cv=5)
print("\nCross Validation R² Scores:", cv_scores)
print("Average CV R² Score:", np.mean(cv_scores))
