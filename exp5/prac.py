import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from imblearn.over_sampling import SMOTE


df=pd.read_excel("exp5_Admission_St.xlsx")

print(df.head())

target='Admit'

X=df.drop(target, axis=1)


y=df[target]


X=pd.get_dummies(X, drop_first=True)

scaler = StandardScaler()

X_scaled= scaler.fit_transform(X)

x_train, x_test, y_train, y_test= train_test_split(X_scaled, y, test_size=0.3, random_state=42 )

model=LogisticRegression(max_iter=1000)

model.fit(x_train, y_train)

y_pred=model.predict(x_test)

print(model)
print(y_pred)

print("Acurracy: ", accuracy_score(y_test, y_pred))
print("Confusion Matix: \n", confusion_matrix(y_test, y_pred))
print("CLassification: \n", classification_report(y_test, y_pred))

print("===========================\n")
sm=SMOTE(random_state=42)

x_train_sm, y_train_sm= sm.fit_resample(x_train, y_train)

model_sm= LogisticRegression(max_iter=1000)
model_sm.fit(x_train_sm, y_train_sm)

y_pred_sm= model_sm.predict(x_test)

print("Acurracy: ",accuracy_score(y_test, y_pred_sm))
print("Classification: \n", classification_report(y_test, y_pred_sm))
print("confusion matix: ", confusion_matrix(y_test, y_pred_sm))