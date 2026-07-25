import pandas as pd
from sklearn.preprocessing import LabelEncoder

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

# Extract Date Features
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

# =====================================
# DISPLAY RESULT
# =====================================

print("=" * 60)
print("FEATURE ENGINEERING")
print("=" * 60)

print(df.head())

print("\n")

print(df.info())

print("\nColumns:")
print(df.columns)