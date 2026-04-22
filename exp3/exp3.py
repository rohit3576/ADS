# Explore Inferential Statistic on the given dataset
# pip install pandas numpy scipy matplotlib

# Import libraries
import pandas as pd
import numpy as np
from scipy import stats

# Load dataset
df = pd.read_csv("dataset.csv")

print("Dataset:\n")
print(df.head())

# ----------------------------------
# CLEANING (VERY IMPORTANT FIX)
# ----------------------------------

# Convert Age & Fare to numeric
df["Age"] = pd.to_numeric(df["Age"], errors='coerce')
df["Fare"] = pd.to_numeric(df["Fare"], errors='coerce')

# Fill missing values (FIXED way)
df["Age"] = df["Age"].fillna(df["Age"].mean())
df["Fare"] = df["Fare"].fillna(df["Fare"].mean())

# Drop any remaining NaN rows (safety)
df = df.dropna(subset=["Age", "Fare", "Sex"])

# ----------------------------------
# 1. One Sample T-Test
# ----------------------------------
print("\n--- One Sample T-Test ---")

t_stat, p_value = stats.ttest_1samp(df["Age"], 30)

print("T-Statistic:", t_stat)
print("P-Value:", p_value)

print("Reject H0" if p_value < 0.05 else "Fail to Reject H0")

# ----------------------------------
# 2. Independent T-Test
# ----------------------------------
print("\n--- Independent T-Test (Male vs Female Age) ---")

male_age = df[df["Sex"] == "male"]["Age"]
female_age = df[df["Sex"] == "female"]["Age"]

t_stat, p_value = stats.ttest_ind(male_age, female_age, nan_policy='omit')

print("T-Statistic:", t_stat)
print("P-Value:", p_value)

print("Reject H0" if p_value < 0.05 else "Fail to Reject H0")

# ----------------------------------
# 3. Paired T-Test
# ----------------------------------
print("\n--- Paired T-Test (Age vs Fare) ---")

# Ensure equal length
min_len = min(len(df["Age"]), len(df["Fare"]))

t_stat, p_value = stats.ttest_rel(
    df["Age"].iloc[:min_len],
    df["Fare"].iloc[:min_len]
)

print("T-Statistic:", t_stat)
print("P-Value:", p_value)

print("Reject H0" if p_value < 0.05 else "Fail to Reject H0")