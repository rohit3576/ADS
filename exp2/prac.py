# Apply data cleaning techniques on the given dataset
import pandas as pd
import numpy as np

df=pd.read_csv("dataset.csv")
print(df)


# 1. Handling Missing Values
#replacing blank value with nan

print("Replace blank value with NaN\n")

df.replace("",np.nan, inplace=True)
print(df)

print("==========================================\n")
print(df["Age"].fillna(df["Age"].mean))
print(df["Salary"].fillna(df["Salary"].mean))

print("# Fill categorical missing values with mode")

print(df["Name"].fillna(df["Name"].mode)[0])
print(df["Gender"].fillna(df["Gender"].mode)[0])
print(df["Department"].fillna(df["Department"].mode)[0])


print("# 2. Remove Duplicates")

print(df.drop_duplicates(inplace=True))


print("# 3. Fix Inconsistencies")

df["Gender"]=df["Gender"].replace({
    "M":"Male",
    "F":"Female",
    "Unknown":np.nan
})


print("# Convert Joining_Date to proper format")

df["Joining_Date"]= pd.to_datetime(df["Joining_Date"],errors='coerce')

print("# 4. Handle Missing Values Again (after cleaning)")

df["Gender"]=df["Gender"].fillna(df["Gender"].mode)[0]

print(df["Gender"])

df["Joining_Date"] = df["Joining_Date"].fillna(df["Joining_Date"].mode()[0])

print(df["Joining_Date"])
df=df[df["Age"]>=0]

print(df)

# Optional: cap salary outliers
upper_limit = df["Salary"].quantile(0.95)
df["Salary"] = np.where(df["Salary"] > upper_limit, upper_limit, df["Salary"])

df["Salary"]=df["Salary"].
print("# 6. Encoding Categorical Data\n# ----------------------------------\n# Label Encoding for Gender")

df["Gender"]=df["Gender"].map({"Male":0,"Female":1})

df=pd.get_dummies(df, columns=["Department"])

# ----------------------------------
# Final Clean Dataset
# ----------------------------------
print("\nCleaned Dataset:\n")
print(df)

# Summary
print("\nDataset Info:\n")
print(df.info())