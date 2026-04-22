# Exp 6_Out

# Identify and deal with Outliers on the given dataset and
# evaluate the performance


import pandas as pd
import numpy as np

df = pd.read_csv("your_dataset.csv")

print("Dataset Preview:\n", df.head())

num_cols = df.select_dtypes(include=np.number).columns
print("\nNumeric Columns:", num_cols)

print("\n--- Outlier Detection (IQR Method) ---")

outlier_counts = {}

for col in num_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers = df[(df[col] < lower) | (df[col] > upper)]
    outlier_counts[col] = len(outliers)

    print(f"{col}: {len(outliers)} outliers")

print("\n--- Handling Outliers (Capping) ---")

df_clean = df.copy()

for col in num_cols:
    Q1 = df_clean[col].quantile(0.25)
    Q3 = df_clean[col].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    df_clean[col] = np.where(df_clean[col] < lower, lower, df_clean[col])
    df_clean[col] = np.where(df_clean[col] > upper, upper, df_clean[col])

print("\n--- After Handling Outliers ---")

for col in num_cols:
    Q1 = df_clean[col].quantile(0.25)
    Q3 = df_clean[col].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers = df_clean[(df_clean[col] < lower) | (df_clean[col] > upper)]
    print(f"{col}: {len(outliers)} outliers")

print("\n--- Evaluation ---")

for col in num_cols:
    print(f"\n{col} Before:")
    print(df[col].describe())

    print(f"\n{col} After:")
    print(df_clean[col].describe())
