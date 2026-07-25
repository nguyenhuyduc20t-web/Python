import pandas as pd
import matplotlib.pyplot as plt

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
# PREPARE DATA
# =====================================

category_sales = df.groupby("Category")["Revenue"].sum()

daily_sales = df.groupby("Date")["Revenue"].sum()

product_quantity = df.groupby("Product")["Quantity"].sum()

quantity_distribution = df["Quantity"]

# =====================================
# DASHBOARD
# =====================================

fig, axs = plt.subplots(2, 2, figsize=(15, 10))

fig.suptitle(
    "Samsung Electronics Demand Forecasting Dashboard",
    fontsize=18,
    fontweight="bold"
)

# =====================================
# Chart 1 - Revenue by Category
# =====================================

axs[0, 0].bar(
    category_sales.index,
    category_sales.values,
    color="steelblue"
)

axs[0, 0].set_title("Revenue by Category")
axs[0, 0].set_xlabel("Category")
axs[0, 0].set_ylabel("Revenue")
axs[0, 0].tick_params(axis="x", rotation=30)

# =====================================
# Chart 2 - Daily Revenue Trend
# =====================================

axs[0, 1].plot(
    daily_sales.index,
    daily_sales.values,
    color="green"
)

axs[0, 1].set_title("Daily Revenue Trend")
axs[0, 1].set_xlabel("Date")
axs[0, 1].set_ylabel("Revenue")
axs[0, 1].grid(True)

# =====================================
# Chart 3 - Quantity Distribution
# =====================================

axs[1, 0].hist(
    quantity_distribution,
    bins=5,
    color="orange",
    edgecolor="black"
)

axs[1, 0].set_title("Quantity Distribution")
axs[1, 0].set_xlabel("Quantity")
axs[1, 0].set_ylabel("Frequency")

# =====================================
# Chart 4 - Product Frequency
# =====================================

product_quantity.plot(
    kind="bar",
    ax=axs[1, 1],
    color="purple"
)

axs[1, 1].set_title("Product Frequency")
axs[1, 1].set_xlabel("Product")
axs[1, 1].set_ylabel("Quantity")
axs[1, 1].tick_params(axis="x", rotation=45)

plt.tight_layout(rect=[0, 0, 1, 0.96])

# Save dashboard
plt.savefig("images/dashboard.png", dpi=300)

plt.show()