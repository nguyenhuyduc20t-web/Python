import pandas as pd
import matplotlib.pyplot as plt

# ============================
# Load Dataset
# ============================

df = pd.read_csv("data/retail_sales.csv")

# Cleaning đơn giản để vẽ biểu đồ
df["Date"] = pd.to_datetime(df["Date"])
df = df.drop_duplicates()
df["Category"] = df["Category"].fillna("Unknown")
df["Revenue"] = df["Revenue"].fillna(df["Revenue"].median())

# ============================
# Descriptive Statistics
# ============================

print("=" * 60)
print("DESCRIPTIVE STATISTICS")
print("=" * 60)

print(df.describe())

# ============================
# Revenue by Category
# ============================

category_sales = df.groupby("Category")["Revenue"].sum()

plt.figure(figsize=(8,5))
category_sales.plot(kind="bar")

plt.title("Revenue by Category")
plt.xlabel("Category")
plt.ylabel("Revenue")

plt.tight_layout()


plt.savefig("images/revenue_by_category.png")

plt.show()

# ============================
# Quantity Sold by Product
# ============================

product_quantity = df.groupby("Product")["Quantity"].sum()

plt.figure(figsize=(10,6))
product_quantity.plot(kind="bar", color="skyblue")

plt.title("Total Quantity Sold by Product")
plt.xlabel("Product")
plt.ylabel("Quantity")

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig("images/quantity_by_product.png")

plt.show()

# ============================
# Revenue Distribution
# ============================

plt.figure(figsize=(8,5))

plt.hist(df["Revenue"], bins=20, color="orange", edgecolor="black")

plt.title("Revenue Distribution")
plt.xlabel("Revenue")
plt.ylabel("Frequency")

plt.tight_layout()

plt.savefig("images/revenue_distribution.png")

plt.show()

# ============================
# Quantity Distribution
# ============================

plt.figure(figsize=(8,5))

plt.hist(df["Quantity"], bins=5, color="green", edgecolor="black")

plt.title("Quantity Distribution")
plt.xlabel("Quantity")
plt.ylabel("Frequency")

plt.tight_layout()

plt.savefig("images/quantity_distribution.png")

plt.show()

# ============================
# Sales Trend by Date
# ============================

daily_sales = df.groupby("Date")["Revenue"].sum()

plt.figure(figsize=(12,5))

daily_sales.plot()

plt.title("Daily Revenue Trend")
plt.xlabel("Date")
plt.ylabel("Revenue")

plt.grid(True)

plt.tight_layout()

plt.savefig("images/daily_revenue_trend.png")

plt.show()

# ============================
# Category Frequency
# ============================

category_count = df["Category"].value_counts()

plt.figure(figsize=(7,7))

plt.pie(category_count,
        labels=category_count.index,
        autopct="%1.1f%%",
        startangle=90)

plt.title("Category Distribution")

plt.savefig("images/category_distribution.png")

plt.show()

# ============================
# Product Frequency
# ============================

product_count = df["Product"].value_counts()

plt.figure(figsize=(10,6))

product_count.plot(kind="bar", color="purple")

plt.title("Product Frequency")
plt.xlabel("Product")
plt.ylabel("Count")

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig("images/product_frequency.png")

plt.show()