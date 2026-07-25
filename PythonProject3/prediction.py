import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor

# ==========================
# LOAD DATA
# ==========================

df = pd.read_csv("data/retail_sales.csv")

# Data Cleaning
df["Date"] = pd.to_datetime(df["Date"])
df = df.drop_duplicates()
df["Category"] = df["Category"].fillna("Unknown")
df["Revenue"] = df["Revenue"].fillna(df["Revenue"].median())

# Feature Engineering
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Day"] = df["Date"].dt.day
df["DayOfWeek"] = df["Date"].dt.dayofweek

# Encode Product
product_encoder = LabelEncoder()
df["Product"] = product_encoder.fit_transform(df["Product"])

# Encode Category
category_encoder = LabelEncoder()
df["Category"] = category_encoder.fit_transform(df["Category"])

# Features & Target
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

# Train Model
model = RandomForestRegressor(
    random_state=42,
    n_estimators=100
)

model.fit(X, y)

# ==========================
# USER INPUT
# ==========================

print("=" * 50)
print("DEMAND FORECASTING SYSTEM")
print("=" * 50)

print("\nAvailable Products:")
print(product_encoder.classes_)

product = input("\nEnter Product: ")

print("\nAvailable Categories:")
print(category_encoder.classes_)

category = input("\nEnter Category: ")

revenue = float(input("Enter Revenue: "))
year = int(input("Year: "))
month = int(input("Month: "))
day = int(input("Day: "))
dayofweek = int(input("Day of Week (0=Mon ... 6=Sun): "))

# Encode input
product = product_encoder.transform([product])[0]
category = category_encoder.transform([category])[0]

# Predict
prediction = model.predict([[
    product,
    category,
    revenue,
    year,
    month,
    day,
    dayofweek
]])

print("\nPredicted Demand (Quantity):", round(prediction[0]))