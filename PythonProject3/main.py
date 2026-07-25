import pandas as pd

# ======================================
# LOAD DATASET
# ======================================

df = pd.read_csv("data/retail_sales.csv")

print("=" * 60)
print("BEFORE DATA CLEANING")
print("=" * 60)

print("\nMissing Values")
print(df.isnull().sum())

print("\nDuplicate Rows")
print(df.duplicated().sum())

# ======================================
# CONVERT DATE
# ======================================

df["Date"] = pd.to_datetime(df["Date"])

# ======================================
# REMOVE DUPLICATES
# ======================================

df = df.drop_duplicates()

# ======================================
# FILL MISSING CATEGORY
# ======================================

df["Category"] = df["Category"].fillna("Unknown")

# ======================================
# FILL MISSING REVENUE
# ======================================

median_revenue = df["Revenue"].median()

df["Revenue"] = df["Revenue"].fillna(median_revenue)

# ======================================
# AFTER CLEANING
# ======================================

print("\n")
print("=" * 60)
print("AFTER DATA CLEANING")
print("=" * 60)

print("\nMissing Values")
print(df.isnull().sum())

print("\nDuplicate Rows")
print(df.duplicated().sum())

print("\nData Types")
print(df.dtypes)

print("\nFirst 5 Rows")
print(df.head())

print("\nDataset Shape")
print(df.shape)