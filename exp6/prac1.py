# pip install pandas matplotlib

import pandas as pd
import matplotlib.pyplot as plt

# ----------------------------------
# 1. Load Dataset
# ----------------------------------
df = pd.read_csv("titanic.csv")

print("Original Dataset:\n")
print(df.head())

# ----------------------------------
# 2. Select Numeric Columns
# ----------------------------------
num_cols = df.select_dtypes(include='number')

# ----------------------------------
# 3. Apply IQR Method
# ----------------------------------
Q1 = num_cols.quantile(0.25)
Q3 = num_cols.quantile(0.75)
IQR = Q3 - Q1

# Detect outliers
outlier_condition = (num_cols < (Q1 - 1.5 * IQR)) | (num_cols > (Q3 + 1.5 * IQR))

# Extract outliers
outliers = df[outlier_condition.any(axis=1)]

print("\nOutliers Detected:\n")
print(outliers)

# ----------------------------------
# 4. Remove Outliers
# ----------------------------------
df_clean = df[~outlier_condition.any(axis=1)]

print("\nCleaned Dataset:\n")
print(df_clean)

# ----------------------------------
# 5. Visualization (Boxplot)
# ----------------------------------
num_cols.plot(kind='box', title="Before Removing Outliers")
plt.show()

df_clean.select_dtypes(include='number').plot(kind='box', title="After Removing Outliers")
plt.show()

# ----------------------------------
# 6. Performance Evaluation
# ----------------------------------
print("\n--- Evaluation ---")
print("Total Points:", len(df))
print("Outliers:", len(outliers))
print("Clean Points:", len(df_clean))