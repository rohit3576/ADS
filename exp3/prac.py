# Explore Inferential Statistic on the given dataset
import pandas as pd
import numpy as np
from scipy import stats

df=pd.read_csv("dataset.csv")


print(df.head())

print("Cleaning")

print("# Convert Age & Fare to numeric")

df["Age"]=pd.to_numeric(df["Age"],errors='coerce')
df["Fare"]=pd.to_numeric(df["Fare"],errors='coerce')


print(df["Age"])

print("# Fill missing values (FIXED way)")

df["Age"]=df["Age"].fillna(df["Age"].mean())
df["Fare"]=df["Age"].fillna(df["Fare"].mean())
df["Cabin"]=df["Cabin"].fillna(df["Cabin"].mode())

print(df["Age"])

df=df.dropna(subset=["Age", "Fare", "Sex", "Cabin"])

print(df.head())

print("# 1. One Sample T-Test")

t_stat, p_value =stats.ttest_1samp(df["Age"],30)

print("T-Statistic:", t_stat)
print("P-Value:", p_value)

print("Rejected H0" if p_value < 0.05 else "Not rejected")


print("# 2. Independent T-Test")
print("\n--- Independent T-Test (Male vs Female Age) ---")

male_age = df[df["Sex"]=="male"]["Age"]
female_age= df[df["Sex"]=="female"]["Age"]
print(male_age,female_age)
