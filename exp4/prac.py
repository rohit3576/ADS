import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df=pd.read_csv("tips-expt4 - tips-expt4.csv")

print(df.head())

sns.set_style("whitegrid")

plt.figure()
sns.histplot(df["total_bill"], kde=True)
plt.title("Histogram of total_bill")
plt.show()

plt.figure()
sns.boxplot(x=df["total_bill"])
plt.title("box plot of total bill")
plt.show()

plt.figure()
sns.boxplot(x=df["day"], y=df['total_bill'])
plt.title("Boxplot: Total Bill by Day")
plt.show()


plt.figure()
sns.barplot(x='day', y='total_bill', data=df)
plt.title("Average Total Bill by Day")
plt.show()

plt.figure()
sns.countplot(df["sex"])
plt.show()


plt.figure()
corr= df.corr(numeric_only=True)
sns.heatmap(corr, annot=True, cmap='coolwarm' )
plt.show()