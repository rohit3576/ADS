# Implement Time Series Forecasting
# pip install pandas numpy matplotlib scikit-learn statsmodels

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error

# -------------------------------
# STEP 1: LOAD DATA
# -------------------------------
df = pd.read_csv("dataset.csv")

print("Original Dataset:")
print(df.head())

# -------------------------------
# STEP 2: DATA CLEANING
# -------------------------------

# Keep only one region (important for time series)
df = df.iloc[[0]]

# Drop unnecessary columns
df = df.drop(columns=["UID","iso2","iso3","code3","FIPS","Admin2",
                      "Province_State","Country_Region","Lat","Long_","Combined_Key"])

# Handle missing values
df = df.fillna(0)

# -------------------------------
# STEP 3: TRANSFORM (WIDE → LONG)
# -------------------------------

df_long = df.melt(var_name="Date", value_name="Cases")

# Convert Date column (IMPORTANT FIX)
df_long["Date"] = pd.to_datetime(df_long["Date"], format="%m/%d/%y")

# Sort and set index
df_long = df_long.sort_values("Date")
df_long.set_index("Date", inplace=True)

# Ensure proper daily frequency
df_long = df_long.asfreq('D')

# Fill missing values after frequency conversion

df_long["Cases"] = df_long["Cases"].ffill()

print("\nTransformed Time Series Data:")
print(df_long.head())

# -------------------------------
# STEP 4: VISUALIZATION
# -------------------------------

plt.figure()
plt.plot(df_long.index, df_long["Cases"])
plt.title("COVID Cases Over Time")
plt.xlabel("Date")
plt.ylabel("Cases")
plt.show()

# -------------------------------
# STEP 5: TRAIN-TEST SPLIT
# -------------------------------

data = df_long["Cases"]

train_size = int(len(data) * 0.8)
train, test = data[:train_size], data[train_size:]

# -------------------------------
# STEP 6: ARIMA MODEL
# -------------------------------

model = ARIMA(train, order=(2,1,2))
model_fit = model.fit()

# Forecast
forecast = model_fit.forecast(steps=len(test))

# -------------------------------
# STEP 7: EVALUATION
# -------------------------------

mse = mean_squared_error(test, forecast)
print("\nMean Squared Error:", mse)

# -------------------------------
# STEP 8: PLOT RESULTS
# -------------------------------

plt.figure()
plt.plot(test.index, test.values, label="Actual")
plt.plot(test.index, forecast.values, label="Predicted")
plt.legend()
plt.title("Forecast vs Actual")
plt.xlabel("Date")
plt.ylabel("Cases")
plt.show()