import pandas as pd
import matplotlib.pyplot as plt

df=pd.read_csv("titanic.csv")

print(df.head())

#slect number columns

num_col= df.select_dtypes(include="number")

print(num_col)

Q1= num_col.quantile(0.25)
Q3= num_col.quantile(0.75)

print(Q1)

IQR= Q3-Q1

outlier_cond= (num_col<(Q1- 1.5 *IQR)) | (num_col>(Q3+1.5*IQR))
outlier= df[outlier_cond.any(axis=1)]

print("Outlier: \n", outlier)


df_clean= df[~outlier_cond.any(axis=1)]

print("cleanded: ", df_clean)



print("outlier: ", len(outlier))
print("Cleande: ",len(df_clean))