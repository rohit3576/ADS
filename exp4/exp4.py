# Explore the data visualization techniques on seaborn dataset
# pip install seaborn matplotlib pandas


# Import libraries
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("titanic.csv")

print("Dataset:\n")
print(df.head())

# ----------------------------------
# Data Cleaning
# ----------------------------------

# Convert Age to numeric and fill missing values
df["Age"] = pd.to_numeric(df["Age"], errors='coerce')
df["Age"] = df["Age"].fillna(df["Age"].mean())

# ----------------------------------
# 1. Histogram (Age Distribution)
# ----------------------------------
plt.figure()
sns.histplot(df["Age"], kde=True)
plt.title("Age Distribution")
plt.show()

# ----------------------------------
# 2. Count Plot (Survival Count)
# ----------------------------------
plt.figure()
sns.countplot(x="Survived", data=df)
plt.title("Survival Count")
plt.show()

# ----------------------------------
# 3. Box Plot (Age vs Survival)
# ----------------------------------
plt.figure()
sns.boxplot(x="Survived", y="Age", data=df)
plt.title("Age vs Survival")
plt.show()

# ----------------------------------
# 4. Bar Plot (Class vs Survival)
# ----------------------------------
plt.figure()
sns.barplot(x="Pclass", y="Survived", data=df)
plt.title("Pclass vs Survival Rate")
plt.show()

# ----------------------------------
# 5. Heatmap (Correlation Matrix)
# ----------------------------------
plt.figure()
corr = df.corr(numeric_only=True)
sns.heatmap(corr, annot=True)
plt.title("Correlation Heatmap")
plt.show()

# ----------------------------------
# 6. Scatter Plot (Age vs Fare)
# ----------------------------------
plt.figure()
sns.scatterplot(x="Age", y="Fare", hue="Survived", data=df)
plt.title("Age vs Fare")
plt.show()