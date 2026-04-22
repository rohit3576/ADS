# Aim: Identify and deal with Outliers using DBSCAN

# Install (if needed)
# pip install pandas numpy scikit-learn matplotlib

# Import libraries
import pandas as pd
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# ----------------------------------
# 1. Load Dataset
# ----------------------------------
df = pd.read_csv("bmi.csv")

print("Original Dataset:\n")
print(df.head())

# ----------------------------------
# 2. Select Only Numeric Columns
# ----------------------------------
X = df.select_dtypes(include=np.number)

# ----------------------------------
# 3. Normalize Data (Important)
# ----------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ----------------------------------
# 4. Apply DBSCAN
# ----------------------------------
db = DBSCAN(eps=0.8, min_samples=3)
labels = db.fit_predict(X_scaled)

# Add cluster labels
df["Cluster"] = labels

# ----------------------------------
# 5. Identify Outliers
# ----------------------------------
outliers = df[df["Cluster"] == -1]

print("\nOutliers Detected:\n")
print(outliers)

# ----------------------------------
# 6. Remove Outliers
# ----------------------------------
df_clean = df[df["Cluster"] != -1]

print("\nCleaned Dataset:\n")
print(df_clean)

# ----------------------------------
# 7. Visualization (2D Only)
# ----------------------------------
# Use first two numeric columns for plotting
cols = X.columns[:2]

plt.figure()

# Normal points
plt.scatter(df_clean[cols[0]], df_clean[cols[1]], label="Normal")

# Outliers
plt.scatter(outliers[cols[0]], outliers[cols[1]], color='red', label="Outliers")

plt.xlabel(cols[0])
plt.ylabel(cols[1])
plt.title("DBSCAN Outlier Detection")
plt.legend()
plt.show()

# ----------------------------------
# 8. Performance Evaluation
# ----------------------------------
print("\n--- Evaluation ---")
print("Total Points:", len(df))
print("Outliers:", len(outliers))
print("Clean Points:", len(df_clean))