import pandas as pd

df = pd.read_csv("data/retail_sales.csv")

print("=" * 50)
print("FIRST 5 ROWS")
print("=" * 50)
print(df.head())

print("\n")

print("=" * 50)
print("DATASET SHAPE")
print("=" * 50)
print(df.shape)

print("\n")

print("=" * 50)
print("DATA TYPES")
print("=" * 50)
print(df.dtypes)

print("\n")

print("=" * 50)
print("STATISTICAL SUMMARY")
print("=" * 50)
print(df.describe())

print("\n")

print("=" * 50)
print("MISSING VALUES")
print("=" * 50)
print(df.isnull().sum())

print("\n")

print("=" * 50)
print("DUPLICATE ROWS")
print("=" * 50)
print(df.duplicated().sum())

print("\n")

print("=" * 50)
print("PRODUCT COUNT")
print("=" * 50)
print(df["Product"].value_counts())

print("\n")

print("=" * 50)
print("CATEGORY COUNT")
print("=" * 50)
print(df["Category"].value_counts())