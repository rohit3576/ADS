import pandas as pd
import matplotlib.pyplot as plt

df=pd.read_csv("bmi.csv")

print("Dataset: \n")
print(df)

#measure centrality

print("Measure of centrality \n")

print(df.mean(numeric_only=True))

print(df.median(numeric_only=True))

print(df.mode(numeric_only=True))


# 2. Measure of Spread / Dispersion
print("\nMEASURE OF DISPERSION\n")

print(df.var(numeric_only=True))

print(df.std(numeric_only=True))


# Range

range= df.max(numeric_only=True)- df.min(numeric_only=True)

print("range: \n",range)

# Interquartile Range (IQR)

q1=df.quantile(0.25, numeric_only=True)
q3=df.quantile(0.75, numeric_only=True)

iqr=q3-q1

print("IQR: \n",iqr)

#box plot
df.select_dtypes(include="number").plot(kind="box")
plt.show()


# 3. Measure of Symmetry / Shape
print("Skewness: \n")

print(df.skew(numeric_only=True))

print("kurt")
print(df.kurt(numeric_only=True))