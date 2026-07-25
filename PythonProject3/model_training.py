import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# =====================================
# LOAD DATASET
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
# INPUT & OUTPUT
# =====================================

X = df[["Product",
        "Category",
        "Revenue",
        "Year",
        "Month",
        "Day",
        "DayOfWeek"]]

y = df["Quantity"]

# =====================================
# TRAIN TEST SPLIT
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Data:", X_train.shape)
print("Testing Data :", X_test.shape)

# =====================================
# LINEAR REGRESSION
# =====================================

linear = LinearRegression()
linear.fit(X_train, y_train)

# =====================================
# DECISION TREE
# =====================================

tree = DecisionTreeRegressor(random_state=42)
tree.fit(X_train, y_train)

# =====================================
# RANDOM FOREST
# =====================================

forest = RandomForestRegressor(
    random_state=42,
    n_estimators=100
)

forest.fit(X_train, y_train)

print("\nAll models trained successfully!")

# =====================================
# MODEL EVALUATION
# =====================================

# Predict using Random Forest
y_pred = forest.predict(X_test)

# Evaluation Metrics
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n" + "=" * 40)
print("RANDOM FOREST EVALUATION")
print("=" * 40)

print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"R² Score: {r2:.4f}")