# Apply data cleaning techniques on the given dataset
# pip install pandas numpy 


# Import libraries
import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("dataset.csv")

print("Original Dataset:\n")
print(df)

# ----------------------------------
# 1. Handling Missing Values
# ----------------------------------

# Replace blank values with NaN
df.replace("", np.nan, inplace=True)

# Fill numerical missing values with mean
df["Age"] = df["Age"].fillna(df["Age"].mean())
df["Salary"] = df["Salary"].fillna(df["Salary"].mean())

# Fill categorical missing values with mode
df["Name"] = df["Name"].fillna(df["Name"].mode()[0])
df["Gender"] = df["Gender"].fillna(df["Gender"].mode()[0])
df["Department"] = df["Department"].fillna(df["Department"].mode()[0])

# ----------------------------------
# 2. Remove Duplicates
# ----------------------------------
df.drop_duplicates(inplace=True)

# ----------------------------------
# 3. Fix Inconsistencies
# ----------------------------------

# Standardize Gender values
df["Gender"] = df["Gender"].replace({
    "M": "Male",
    "F": "Female",
    "Unknown": np.nan
})

# Convert Joining_Date to proper format
df["Joining_Date"] = pd.to_datetime(df["Joining_Date"], errors='coerce')

# ----------------------------------
# 4. Handle Missing Values Again (after cleaning)
# ----------------------------------
df["Gender"] = df["Gender"].fillna(df["Gender"].mode()[0])
df["Joining_Date"] = df["Joining_Date"].fillna(df["Joining_Date"].mode()[0])

# ----------------------------------
# 5. Handle Outliers
# ----------------------------------

# Remove invalid age (negative)
df = df[df["Age"] >= 0]

# Optional: cap salary outliers
upper_limit = df["Salary"].quantile(0.95)
df["Salary"] = np.where(df["Salary"] > upper_limit, upper_limit, df["Salary"])

# ----------------------------------
# 6. Encoding Categorical Data
# ----------------------------------

# Label Encoding for Gender
df["Gender"] = df["Gender"].map({"Male": 0, "Female": 1})

# One-Hot Encoding for Department
df = pd.get_dummies(df, columns=["Department"])

# ----------------------------------
# Final Clean Dataset
# ----------------------------------
print("\nCleaned Dataset:\n")
print(df)

# Summary
print("\nDataset Info:\n")
print(df.info())