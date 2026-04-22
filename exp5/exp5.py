# Use SMOTE technique to generate synthetic data on the given dataset and evaluate the performance
# pip install imbalanced-learn scikit-learn pandas

# Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from imblearn.over_sampling import SMOTE

# Load dataset
df = pd.read_csv("dataset.csv")

print("Original Dataset:\n")
print(df["Diabetes"].value_counts())

# ----------------------------------
# Split Features & Target
# ----------------------------------
X = df.drop("Diabetes", axis=1)
y = df["Diabetes"]

# ----------------------------------
# Train-Test Split
# ----------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----------------------------------
# Model BEFORE SMOTE
# ----------------------------------
model = LogisticRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nBefore SMOTE:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# ----------------------------------
# Apply SMOTE
# ----------------------------------
smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

print("\nAfter SMOTE (Balanced Data):")
print(pd.Series(y_train_sm).value_counts())

# ----------------------------------
# Model AFTER SMOTE
# ----------------------------------
model_sm = LogisticRegression()
model_sm.fit(X_train_sm, y_train_sm)

y_pred_sm = model_sm.predict(X_test)

print("\nAfter SMOTE:")
print("Accuracy:", accuracy_score(y_test, y_pred_sm))
print(classification_report(y_test, y_pred_sm))