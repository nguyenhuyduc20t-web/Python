import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import numpy as np

# =====================================
# LOAD DATA
# =====================================

df = pd.read_csv("data/retail_sales.csv")

# =====================================
# DATA CLEANING
# =====================================

df["Date"] = pd.to_datetime(df["Date"])

df = df.drop_duplicates()

df["Category"] = df["Category"].fillna("Unknown")

df["Revenue"] = df["Revenue"].fillna(df["Revenue"].median())

# =====================================
# FEATURE ENGINEERING
# =====================================

df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Day"] = df["Date"].dt.day
df["DayOfWeek"] = df["Date"].dt.dayofweek

product_encoder = LabelEncoder()
df["Product"] = product_encoder.fit_transform(df["Product"])

category_encoder = LabelEncoder()
df["Category"] = category_encoder.fit_transform(df["Category"])

# =====================================
# INPUT OUTPUT
# =====================================

X = df[[
    "Product",
    "Category",
    "Revenue",
    "Year",
    "Month",
    "Day",
    "DayOfWeek"
]]

y = df["Quantity"]

# =====================================
# SPLIT DATA
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =====================================
# MODELS
# =====================================

models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(
        random_state=42,
        n_estimators=100
    )
}

# =====================================
# EVALUATION
# =====================================

for name, model in models.items():

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    print("=" * 60)
    print(name)
    print("=" * 60)

    print("MAE :", round(mae, 3))
    print("MSE :", round(mse, 3))
    print("RMSE:", round(rmse, 3))
    print("R2  :", round(r2, 3))
    print()