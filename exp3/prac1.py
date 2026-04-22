import pandas as pd
import numpy as np
from scipy import stats

df=pd.read_excel("exp3_RelianceDataMart.xlsx")

print(df)

print("==============================\n")

df["Rice_Bag_Weight"]=pd.to_numeric(df["Rice_Bag_Weight"], errors='coerce')


df.dropna()
print(df["Rice_Bag_Weight"])

print("# DESCRIPTIVE STATISTICS")

print(df["Rice_Bag_Weight"].mean())
print(df["Rice_Bag_Weight"].std)
print(df["Rice_Bag_Weight"].median)

print(df.count())


print("# ONE SAMPLE T-TEST")
print("\n Mean: \n",df["Rice_Bag_Weight"].mean())
t_test, p_value = stats.ttest_1samp(df["Rice_Bag_Weight"], 25)

print("t_test: ",t_test)
print("pvalue: ", p_value)

alpha = 0.05

if p_value < alpha:
    print("Decision: Reject Null Hypothesis")
else:
    print("Decision: Fail to Reject Null Hypothesis")