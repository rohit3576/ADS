# Identify and deal with Outliers on the given dataset and evaluate the performance
# pip install scikit-learn pandas matplotlib



# Import libraries
import pandas as pd
import numpy as np
from sklearn.cluster import DBSCAN
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("dataset.csv")

print("Original Dataset:\n")
print(df.head())

# ----------------------------------
# 1. Apply DBSCAN
# ----------------------------------

# Convert to array
X = df.values

# Apply DBSCAN
db = DBSCAN(eps=0.8, min_samples=3)
labels = db.fit_predict(X)

# Add labels to dataset
df["Cluster"] = labels

# ----------------------------------
# 2. Identify Outliers
# ----------------------------------
# In DBSCAN, outliers are labeled as -1
outliers = df[df["Cluster"] == -1]

print("\nOutliers Detected:\n")
print(outliers)

# ----------------------------------
# 3. Remove Outliers
# ----------------------------------
df_clean = df[df["Cluster"] != -1]

print("\nCleaned Dataset:\n")
print(df_clean)

# ----------------------------------
# 4. Visualization
# ----------------------------------

plt.figure()

# Plot normal points
plt.scatter(df_clean["X"], df_clean["Y"], label="Normal Points")

# Plot outliers
plt.scatter(outliers["X"], outliers["Y"], color='red', label="Outliers")

plt.title("DBSCAN Outlier Detection")
plt.xlabel("X")
plt.ylabel("Y")
plt.legend()
plt.show()

# ----------------------------------
# 5. Performance Evaluation (Simple)
# ----------------------------------

print("\nTotal Points:", len(df))
print("Outliers:", len(outliers))
print("Clean Points:", len(df_clean))