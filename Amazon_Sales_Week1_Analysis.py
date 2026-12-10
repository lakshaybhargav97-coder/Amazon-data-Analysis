# %% [markdown]
# # Amazon Sale Report — Week 1 Data Science Assignment
#
# **Organization:** WeIntern Pvt Ltd  
# **Objective:** Clean the Amazon sales dataset, calculate business KPIs, identify sales and customer-segment patterns, create visualizations, and prepare reporting outputs.
#
# This notebook follows the assignment handbook in order: dataset inspection, data cleaning, validation, KPI analysis, trend analysis, customer/geographic insights, visualizations, dashboard mockup, and final deliverables.
#
# > **Dataset-specific note:** This CSV does not contain a `Customer ID` or a payment-mode field. Therefore, repeat-customer analysis and payment-mode analysis cannot be performed honestly. Customer insights in this notebook use the available location fields (`ship_city`, `ship_state`) and the `b2b` flag as a business/customer-segment proxy.

# %% [markdown]
# ## Cell 1 — Import libraries and set up folders
#
# **Explanation:** Import the libraries used for data cleaning, numerical calculations, and charts. Create an `outputs` folder so that cleaned data, tables, figures, and the report are saved separately from the original CSV.

# %%
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=FutureWarning)

# Folder where all generated files will be saved
OUTPUT_DIR = Path("outputs")
CHART_DIR = OUTPUT_DIR / "charts"
OUTPUT_DIR.mkdir(exist_ok=True)
CHART_DIR.mkdir(exist_ok=True)

# General display settings
pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 120)
pd.set_option("display.float_format", lambda value: f"{value:,.2f}")

print("Libraries imported and output folders created.")

# %% [markdown]
# ## Cell 2 — Load the CSV file
#
# **Explanation:** Read the original CSV without changing it. Keep `low_memory=False` to avoid mixed-type warnings while Pandas reads the file. The notebook first looks for `Amazon Sale Report.csv` in the current folder. In Google Colab, it asks you to upload the CSV if it is not found.

# %%
DATA_PATH = Path("Amazon Sale Report.csv")

if not DATA_PATH.exists():
    try:
        from google.colab import files
        uploaded_files = files.upload()
        if not uploaded_files:
            raise FileNotFoundError("No file was uploaded.")
        DATA_PATH = Path(next(iter(uploaded_files)))
    except ImportError as exc:
        raise FileNotFoundError(
            "Place 'Amazon Sale Report.csv' in the same folder as this notebook, "
            "or update DATA_PATH to the correct file location."
        ) from exc

raw_df = pd.read_csv(DATA_PATH, low_memory=False)
df = raw_df.copy()

print(f"File loaded: {DATA_PATH}")
print(f"Original dataset shape: {raw_df.shape[0]:,} rows × {raw_df.shape[1]} columns")

# %% [markdown]
# ## Cell 3 — First look at the dataset
#
# **Explanation:** View a few records, check the column names and data types, and review the dataset dimensions. This helps us understand what each row and column represents before making cleaning decisions.

# %%
display(df.head())
print("\nColumn names:")
print(df.columns.tolist())

print("\nData types:")
display(df.dtypes.to_frame("Data Type"))

print("\nDataset information:")
df.info()

# %% [markdown]
# ## Cell 4 — Standardize column names and remove irrelevant source columns
#
# **Explanation:** The source has a trailing space in `Sales Channel ` and an extra `Unnamed: 22` column. Convert column names to lowercase `snake_case` for easier coding. The `index` column is only a source row number, so it is not needed for analysis. `unnamed_22` is an export artefact and is also removed. The original `raw_df` remains unchanged.

# %%
# Convert column names to lowercase snake_case

df.columns = (
    df.columns
      .str.strip()
      .str.lower()
      .str.replace(r"[^a-z0-9]+", "_", regex=True)
      .str.strip("_")
)

# Remove source row-number and export artefact columns when present
columns_to_drop = [column for column in ["index", "unnamed_22"] if column in df.columns]
df.drop(columns=columns_to_drop, inplace=True)

print("Removed columns:", columns_to_drop)
print("Standardized columns:")
print(df.columns.tolist())

# %% [markdown]
# ## Cell 5 — Detect and remove duplicate records
#
# **Explanation:** An order can legitimately contain multiple product rows, so repeated `order_id` values are **not** automatically duplicates. Instead, check whether all meaningful columns match. In this dataset, six additional rows are duplicate copies after excluding the source index/export artefact. Remove only those exact repeated records.

# %%
duplicate_count = int(df.duplicated().sum())
print(f"Duplicate rows found across meaningful columns: {duplicate_count:,}")

# Remove only fully duplicated records; do not deduplicate by order_id
if duplicate_count > 0:
    df = df.drop_duplicates().copy()

print(f"Shape after duplicate removal: {df.shape[0]:,} rows × {df.shape[1]} columns")

# %% [markdown]
# ## Cell 6 — Convert data types and standardize text fields
#
# **Explanation:** Convert `date` into a real datetime column, and convert numeric columns safely. Standardize spaces and capitalization in text fields so that values such as city/state/category names are grouped consistently. Postal codes are stored as text after numeric cleaning because they are identifiers, not quantities.

# %%
# Convert date using the date format present in this CSV (month-day-year)
df["date"] = pd.to_datetime(df["date"], format="%m-%d-%y", errors="coerce")

# Convert numeric columns safely
for column in ["qty", "amount", "ship_postal_code"]:
    df[column] = pd.to_numeric(df[column], errors="coerce")

# Standardize text columns by trimming extra spaces
text_columns = df.select_dtypes(include=["object", "string"]).columns.tolist()
for column in text_columns:
    df[column] = df[column].astype("string").str.strip()

# Normalize selected labels for consistent grouping
for column in ["category", "ship_city", "ship_state", "ship_country", "size"]:
    if column in df.columns:
        df[column] = df[column].str.title()

# Keep postal codes as string identifiers (nullable integer first to remove .0)
df["ship_postal_code"] = (
    df["ship_postal_code"].round().astype("Int64").astype("string")
)

# Standardize repeated whitespace in status and fulfilment fields
for column in ["status", "fulfilment", "sales_channel", "ship_service_level", "courier_status"]:
    if column in df.columns:
        df[column] = df[column].astype("string").str.replace(r"\s+", " ", regex=True).str.strip()

print("Data types converted and text fields standardized.")
display(df.dtypes.to_frame("Updated Data Type"))

# %% [markdown]
# ## Cell 7 — Inspect missing values
#
# **Explanation:** Count missing values in every column and calculate their percentage. Export this as a missing-value report. This report helps us choose a suitable treatment instead of filling every missing cell blindly.

# %%
missing_report = pd.DataFrame({
    "missing_count": df.isna().sum(),
    "missing_percent": (df.isna().mean() * 100).round(2)
}).sort_values("missing_count", ascending=False)

missing_report = missing_report[missing_report["missing_count"] > 0]
display(missing_report)

missing_report.to_csv(OUTPUT_DIR / "missing_value_report.csv")
print("Saved: outputs/missing_value_report.csv")

# %% [markdown]
# ## Cell 8 — Apply and document missing-value decisions
#
# **Explanation:** Financial values such as `amount` must not be replaced with a mean or median because doing so would invent sales revenue. Missing shipment geography is also left missing rather than guessed. Missing `courier_status`, `promotion_ids`, and `fulfilled_by` may have business meaning, so their original missing values are retained. These records remain in the cleaned dataset; KPI calculations later use only rows with valid values required for that KPI.

# %%
# Keep missing values in the main cleaned dataset.
# Do not impute amount, order status, city, or state.

missing_decisions = pd.DataFrame([
    {"column": "amount", "decision": "Keep missing; exclude from revenue calculations because revenue cannot be inferred."},
    {"column": "ship_city / ship_state", "decision": "Keep missing; exclude from location-based summaries."},
    {"column": "courier_status", "decision": "Keep missing in the cleaned file; label as 'Not recorded' only for a chart."},
    {"column": "promotion_ids", "decision": "Keep missing; no promotion is inferred."},
    {"column": "fulfilled_by", "decision": "Keep missing; likely not applicable to all fulfilment types."},
    {"column": "currency", "decision": "Keep missing; do not fill based on assumptions."}
])

display(missing_decisions)
missing_decisions.to_csv(OUTPUT_DIR / "missing_value_decisions.csv", index=False)

# %% [markdown]
# ## Cell 9 — Validate data quality
#
# **Explanation:** Check whether quantity or amount is negative, whether dates failed to parse, and how many zero-quantity or zero-amount rows exist. Zero quantity is not automatically an error: the dataset contains many cancelled orders with zero quantity. We retain these rows for status analysis but exclude them from positive-sales KPIs.

# %%
validation_summary = pd.Series({
    "Rows after duplicate removal": len(df),
    "Invalid / missing dates": int(df["date"].isna().sum()),
    "Negative quantities": int(df["qty"].lt(0).sum()),
    "Zero-quantity rows": int(df["qty"].eq(0).sum()),
    "Negative amounts": int(df["amount"].lt(0).sum()),
    "Zero-amount rows": int(df["amount"].eq(0).sum()),
    "Missing amounts": int(df["amount"].isna().sum()),
    "Missing city or state": int(df[["ship_city", "ship_state"]].isna().any(axis=1).sum()),
    "Missing courier status": int(df["courier_status"].isna().sum())
}, name="Count")

display(validation_summary.to_frame())
validation_summary.to_csv(OUTPUT_DIR / "data_validation_summary.csv")

# %% [markdown]
# ## Cell 10 — Review order and delivery status values
#
# **Explanation:** Review the order-status and courier-status categories. This is important because the dataset contains cancelled, pending, delivered, returned, and other shipment states. We should not treat every row as a completed sale.

# %%
print("Order status counts:")
display(df["status"].value_counts(dropna=False).to_frame("Rows"))

print("Courier status counts:")
display(df["courier_status"].value_counts(dropna=False).to_frame("Rows"))

# %% [markdown]
# ## Cell 11 — Define the sales-analysis dataset
#
# **Explanation:** To keep revenue calculations consistent, define the core sales base as rows whose status is `Shipped` or `Shipped - Delivered to Buyer`, with positive quantity and positive amount. This excludes cancelled, pending, returned, zero-quantity, zero-amount, and missing-amount rows from the core revenue KPIs. The rule is explicit so a reviewer can understand exactly what was counted.
#
# **Important limitation:** The generic `Shipped` status does not provide a more precise delivery confirmation. Treat the result as the dataset's recorded revenue for these two core shipment statuses, not as audited accounting revenue.

# %%
REVENUE_STATUSES = ["Shipped", "Shipped - Delivered to Buyer"]

sales_mask = (
    df["status"].isin(REVENUE_STATUSES)
    & df["qty"].gt(0)
    & df["amount"].gt(0)
    & df["date"].notna()
)

sales_df = df.loc[sales_mask].copy()

print(f"Rows in the core sales dataset: {len(sales_df):,}")
print(f"Unique orders in the core sales dataset: {sales_df['order_id'].nunique():,}")
print("Included statuses:", REVENUE_STATUSES)

# %% [markdown]
# ## Cell 12 — Calculate the main business KPIs
#
# **Explanation:** Calculate total recorded revenue, unique orders, average order value, units sold, best revenue-generating category, and best revenue-generating product style. Count orders using distinct `order_id` because one order may contain multiple product rows. `style` is used as the product-level identifier because the file has no separate descriptive product-name field.

# %%
total_revenue = sales_df["amount"].sum()
total_orders = sales_df["order_id"].nunique()
average_order_value = total_revenue / total_orders if total_orders else 0
total_units_sold = sales_df["qty"].sum()

category_revenue = sales_df.groupby("category")["amount"].sum().sort_values(ascending=False)
product_revenue = sales_df.groupby("style")["amount"].sum().sort_values(ascending=False)

top_category = category_revenue.index[0] if not category_revenue.empty else "N/A"
best_product_style = product_revenue.index[0] if not product_revenue.empty else "N/A"

kpi_summary = pd.DataFrame({
    "KPI": [
        "Total Revenue (INR)",
        "Total Orders",
        "Average Order Value (INR)",
        "Total Units Sold",
        "Top Category by Revenue",
        "Best Product Style by Revenue"
    ],
    "Value": [
        round(total_revenue, 2),
        int(total_orders),
        round(average_order_value, 2),
        int(total_units_sold),
        top_category,
        best_product_style
    ]
})

display(kpi_summary)
kpi_summary.to_csv(OUTPUT_DIR / "kpi_summary.csv", index=False)

# %% [markdown]
# ## Cell 13 — Category and product performance
#
# **Explanation:** Compare categories by revenue, units sold, and unique orders. Then rank product styles by revenue. These tables help identify which product groups contribute most to sales and which product styles generate the highest recorded revenue.

# %%
category_summary = (
    sales_df.groupby("category")
    .agg(
        revenue=("amount", "sum"),
        units_sold=("qty", "sum"),
        orders=("order_id", "nunique")
    )
    .sort_values("revenue", ascending=False)
)
category_summary["revenue_share_percent"] = (
    category_summary["revenue"] / total_revenue * 100
).round(2)

product_summary = (
    sales_df.groupby(["style"])
    .agg(
        revenue=("amount", "sum"),
        units_sold=("qty", "sum"),
        orders=("order_id", "nunique")
    )
    .sort_values("revenue", ascending=False)
)

display(category_summary)
print("Top 10 product styles by revenue:")
display(product_summary.head(10))

category_summary.to_csv(OUTPUT_DIR / "category_performance.csv")
product_summary.to_csv(OUTPUT_DIR / "product_performance.csv")

# %% [markdown]
# ## Cell 14 — Analyze monthly sales trends
#
# **Explanation:** Group valid sales by month and calculate monthly revenue, unique orders, and units sold. The dataset runs from March 31 to June 29, 2022, so March and June are partial months. Be careful when comparing those months with full months such as April and May.

# %%
monthly_summary = (
    sales_df.set_index("date")
    .resample("MS")
    .agg(
        revenue=("amount", "sum"),
        orders=("order_id", "nunique"),
        units_sold=("qty", "sum")
    )
    .reset_index()
)
monthly_summary["month"] = monthly_summary["date"].dt.strftime("%b %Y")

display(monthly_summary[["month", "revenue", "orders", "units_sold"]])
monthly_summary.to_csv(OUTPUT_DIR / "monthly_sales_trend.csv", index=False)

# %% [markdown]
# ## Cell 15 — Analyze order and courier status patterns
#
# **Explanation:** Summarize order statuses and courier statuses separately. `status` describes the order/shipment state, while `courier_status` contains the courier tracking category. For the courier chart only, missing values are displayed as `Not recorded`; the main cleaned dataset is not changed.

# %%
order_status_summary = (
    df.groupby("status", dropna=False)
    .agg(
        order_lines=("order_id", "size"),
        unique_orders=("order_id", "nunique")
    )
    .sort_values("order_lines", ascending=False)
)

courier_status_counts = (
    df["courier_status"]
    .fillna("Not recorded")
    .value_counts()
)

display(order_status_summary)
print("Courier status counts:")
display(courier_status_counts.to_frame("Order Lines"))

order_status_summary.to_csv(OUTPUT_DIR / "order_status_summary.csv")
courier_status_counts.to_csv(OUTPUT_DIR / "courier_status_counts.csv", header=["order_lines"])

# %% [markdown]
# ## Cell 16 — Geographic insights: state and city
#
# **Explanation:** The dataset does not contain a customer identifier, but it does contain shipping city and state. Use these fields to identify locations with the most unique orders and highest recorded revenue. Missing locations are excluded from these location summaries rather than guessed.

# %%
state_summary = (
    sales_df.dropna(subset=["ship_state"])
    .groupby("ship_state")
    .agg(
        revenue=("amount", "sum"),
        orders=("order_id", "nunique"),
        units_sold=("qty", "sum")
    )
    .sort_values("revenue", ascending=False)
)

city_summary = (
    sales_df.dropna(subset=["ship_city"])
    .groupby("ship_city")
    .agg(
        revenue=("amount", "sum"),
        orders=("order_id", "nunique"),
        units_sold=("qty", "sum")
    )
    .sort_values("orders", ascending=False)
)

print("Top 10 states by revenue:")
display(state_summary.head(10))
print("Top 10 cities by order count:")
display(city_summary.head(10))

state_summary.to_csv(OUTPUT_DIR / "state_performance.csv")
city_summary.to_csv(OUTPUT_DIR / "city_performance.csv")

# %% [markdown]
# ## Cell 17 — Customer-segment proxy: B2B versus B2C
#
# **Explanation:** The `b2b` field identifies whether a sale is marked as business-to-business. Compare orders, revenue, units, and average order value for B2B and non-B2B records. This is a valid segment analysis, but it is not repeat-customer analysis because no customer ID is available.

# %%
b2b_summary = (
    sales_df.groupby("b2b")
    .agg(
        revenue=("amount", "sum"),
        orders=("order_id", "nunique"),
        units_sold=("qty", "sum")
    )
)

b2b_summary["average_order_value"] = (
    b2b_summary["revenue"] / b2b_summary["orders"]
)
b2b_summary["revenue_share_percent"] = (
    b2b_summary["revenue"] / total_revenue * 100
).round(2)
b2b_summary.index = b2b_summary.index.map({True: "B2B", False: "Non-B2B"}).fillna("Unknown")

display(b2b_summary)
b2b_summary.to_csv(OUTPUT_DIR / "b2b_segment_summary.csv")

# %% [markdown]
# ## Cell 18 — Bar chart: revenue by category
#
# **Explanation:** A horizontal bar chart is suitable for comparing revenue across product categories. Categories are sorted from highest to lowest revenue, and the axis is labelled in Indian rupees (INR).

# %%
plot_data = category_summary.sort_values("revenue", ascending=True)

from matplotlib.ticker import FuncFormatter

fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(plot_data.index, plot_data["revenue"])
ax.set_title("Revenue by Product Category", fontsize=15, weight="bold")
ax.set_xlabel("Revenue (INR, millions)")
ax.xaxis.set_major_formatter(FuncFormatter(lambda value, position: f"₹{value / 1_000_000:.0f}M"))
ax.set_ylabel("Product Category")
ax.grid(axis="x", linestyle="--", alpha=0.35)

for bar in ax.patches:
    width = bar.get_width()
    ax.text(width, bar.get_y() + bar.get_height() / 2, f" ₹{width/1_000_000:.2f}M",
            va="center", ha="left", fontsize=8)

plt.tight_layout()
plt.savefig(CHART_DIR / "revenue_by_category.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Cell 19 — Line chart: monthly revenue trend
#
# **Explanation:** A line chart shows how recorded revenue changes over time. The chart uses monthly totals and marks each month clearly. Remember that March and June are partial months in this dataset.

# %%
from matplotlib.ticker import FuncFormatter

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(monthly_summary["month"], monthly_summary["revenue"], marker="o", linewidth=2)
ax.set_title("Monthly Revenue Trend", fontsize=15, weight="bold")
ax.set_xlabel("Month")
ax.set_ylabel("Revenue (INR, millions)")
ax.yaxis.set_major_formatter(FuncFormatter(lambda value, position: f"₹{value / 1_000_000:.0f}M"))
ax.grid(True, linestyle="--", alpha=0.35)

for x_value, y_value in zip(monthly_summary["month"], monthly_summary["revenue"]):
    ax.annotate(f"₹{y_value/1_000_000:.1f}M", (x_value, y_value),
                textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8)

plt.tight_layout()
plt.savefig(CHART_DIR / "monthly_revenue_trend.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Cell 20 — Pie chart: revenue contribution by category
#
# **Explanation:** A pie chart is used only for a limited number of groups. Display the five largest categories separately and combine the remaining categories into `Other` so the chart stays readable. The percentages represent shares of the core sales revenue defined above.

# %%
pie_values = category_summary["revenue"].sort_values(ascending=False)
top_pie = pie_values.head(5).copy()
other_revenue = pie_values.iloc[5:].sum()
if other_revenue > 0:
    top_pie.loc["Other"] = other_revenue

fig, ax = plt.subplots(figsize=(10, 7))
def show_large_percentages(percent):
    return f"{percent:.1f}%" if percent >= 3 else ""

wedges, _, _ = ax.pie(
    top_pie.values,
    labels=None,
    autopct=show_large_percentages,
    startangle=90,
    pctdistance=0.78
)
ax.set_title("Revenue Share by Product Category", fontsize=15, weight="bold")
ax.axis("equal")
legend_labels = [f"{name}: ₹{value / 1_000_000:.2f}M" for name, value in top_pie.items()]
ax.legend(wedges, legend_labels, title="Category", loc="center left", bbox_to_anchor=(1.0, 0.5))

plt.tight_layout()
plt.savefig(CHART_DIR / "revenue_share_by_category.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Cell 21 — Bar chart: courier status counts
#
# **Explanation:** This chart compares the number of order lines with each courier status. Missing courier status is shown as `Not recorded` in the chart only. It helps identify how many records are shipped, unshipped, cancelled, or missing courier tracking information.

# %%
courier_plot = courier_status_counts.sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(9, 5))
ax.barh(courier_plot.index.astype(str), courier_plot.values)
ax.set_title("Order Lines by Courier Status", fontsize=15, weight="bold")
ax.set_xlabel("Number of Order Lines")
ax.set_ylabel("Courier Status")
ax.grid(axis="x", linestyle="--", alpha=0.35)

plt.tight_layout()
plt.savefig(CHART_DIR / "courier_status_counts.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Cell 22 — Create a one-page dashboard mockup
#
# **Explanation:** Combine the main KPIs and three supporting charts into a single static dashboard. This meets the assignment requirement for a dashboard-style output. The dashboard is a mockup and does not need to be interactive.

# %%
from matplotlib.ticker import FuncFormatter

fig = plt.figure(figsize=(16, 11))
grid = fig.add_gridspec(3, 2, height_ratios=[0.65, 1.25, 1.1], hspace=0.42, wspace=0.28)
fig.suptitle("Amazon Sales Performance Dashboard", fontsize=20, weight="bold", y=0.98)

# KPI cards across the top
kpi_ax = fig.add_subplot(grid[0, :])
kpi_ax.axis("off")
kpi_items = [
    ("Revenue", f"₹{total_revenue/1_000_000:.2f}M"),
    ("Orders", f"{total_orders:,}"),
    ("Average Order Value", f"₹{average_order_value:,.0f}"),
    ("Units Sold", f"{total_units_sold:,}")
]
for i, (label, value) in enumerate(kpi_items):
    x_position = 0.02 + i * 0.245
    kpi_ax.text(x_position, 0.60, value, transform=kpi_ax.transAxes,
                fontsize=18, weight="bold", ha="left", va="center")
    kpi_ax.text(x_position, 0.25, label, transform=kpi_ax.transAxes,
                fontsize=11, ha="left", va="center")

# Category revenue bar chart
ax1 = fig.add_subplot(grid[1, 0])
bar_data = category_summary.sort_values("revenue", ascending=True)
ax1.barh(bar_data.index, bar_data["revenue"])
ax1.set_title("Revenue by Category", weight="bold")
ax1.set_xlabel("Revenue (INR, millions)")
ax1.xaxis.set_major_formatter(FuncFormatter(lambda value, position: f"₹{value / 1_000_000:.0f}M"))
ax1.grid(axis="x", linestyle="--", alpha=0.3)

# Monthly trend line chart
ax2 = fig.add_subplot(grid[1, 1])
ax2.plot(monthly_summary["month"], monthly_summary["revenue"], marker="o", linewidth=2)
ax2.set_title("Monthly Revenue Trend", weight="bold")
ax2.set_xlabel("Month")
ax2.set_ylabel("Revenue (INR, millions)")
ax2.yaxis.set_major_formatter(FuncFormatter(lambda value, position: f"₹{value / 1_000_000:.0f}M"))
ax2.tick_params(axis="x", rotation=15)
ax2.grid(True, linestyle="--", alpha=0.3)

# Category revenue share pie chart
ax3 = fig.add_subplot(grid[2, 0])
wedges, _, _ = ax3.pie(top_pie.values, labels=None, autopct=show_large_percentages, startangle=90)
ax3.set_title("Revenue Share by Category", weight="bold")
ax3.legend(wedges, top_pie.index, title="Category", loc="lower center",
           bbox_to_anchor=(0.5, -0.20), ncol=3, fontsize=8)

# Courier status chart
ax4 = fig.add_subplot(grid[2, 1])
ax4.barh(courier_plot.index.astype(str), courier_plot.values)
ax4.set_title("Courier Status Counts", weight="bold")
ax4.set_xlabel("Order Lines")
ax4.grid(axis="x", linestyle="--", alpha=0.3)

plt.savefig(CHART_DIR / "amazon_sales_dashboard.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Cell 23 — Generate evidence-based observations
#
# **Explanation:** Create short findings directly from the calculated tables. These observations can be used in the written report. They are generated dynamically, so the values will update if the dataset changes.

# %%
top_category_name = category_summary.index[0]
top_category_value = category_summary.iloc[0]["revenue"]
top_category_share = category_summary.iloc[0]["revenue_share_percent"]

best_city_name = city_summary.index[0] if not city_summary.empty else "Not available"
best_state_name = state_summary.index[0] if not state_summary.empty else "Not available"

peak_month_row = monthly_summary.loc[monthly_summary["revenue"].idxmax()]
b2b_revenue_share = (
    b2b_summary.loc["B2B", "revenue_share_percent"]
    if "B2B" in b2b_summary.index else 0
)

findings = [
    f"The core sales dataset contains {total_orders:,} unique orders and {total_units_sold:,} units sold.",
    f"Recorded revenue for the selected shipment statuses is ₹{total_revenue:,.2f}, with an average order value of ₹{average_order_value:,.2f}.",
    f"{top_category_name} is the highest revenue-generating category, contributing ₹{top_category_value:,.2f} ({top_category_share:.2f}% of core sales revenue).",
    f"{best_product_style} is the highest revenue-generating product style in the selected sales records.",
    f"{peak_month_row['month']} is the peak month by recorded revenue (₹{peak_month_row['revenue']:,.2f}); March and June are partial months in this dataset.",
    f"{best_city_name} has the highest number of unique orders among cities with available shipping-city data.",
    f"{best_state_name} is the highest revenue-generating state among records with available shipping-state data.",
    f"B2B records account for {b2b_revenue_share:.2f}% of core sales revenue."
]

for number, finding in enumerate(findings, start=1):
    print(f"{number}. {finding}")

# %% [markdown]
# ## Cell 24 — Save cleaned dataset and analysis tables
#
# **Explanation:** Export the cleaned dataset and the main analysis tables so the reviewer can inspect the results without rerunning every calculation. The original CSV is not overwritten. All generated files are placed in the `outputs` folder.

# %%
# Save the cleaned row-level dataset
df.to_csv(OUTPUT_DIR / "amazon_sales_cleaned.csv", index=False)

# Save the analysis dataset used for the core revenue KPIs
sales_df.to_csv(OUTPUT_DIR / "amazon_sales_core_sales.csv", index=False)

# Save observations and a text summary
with open(OUTPUT_DIR / "key_findings.txt", "w", encoding="utf-8") as file:
    file.write("AMAZON SALES ANALYSIS — KEY FINDINGS\n")
    file.write("=" * 45 + "\n\n")
    for number, finding in enumerate(findings, start=1):
        file.write(f"{number}. {finding}\n")

    file.write("\nDATA AND METHOD NOTES\n")
    file.write("- Six duplicate rows were removed after excluding source index/export artefact fields.\n")
    file.write("- Missing financial values were not imputed.\n")
    file.write("- Core sales KPIs include only positive quantity and amount rows with status 'Shipped' or 'Shipped - Delivered to Buyer'.\n")
    file.write("- The file contains no Customer ID or payment-mode field; repeat-customer and payment-mode analysis are unavailable.\n")
    file.write("- March 2022 and June 2022 are partial months in the supplied date range.\n")

print("Saved cleaned data, analysis data, tables, and key findings in:", OUTPUT_DIR.resolve())

# %% [markdown]
# ## Cell 25 — Final submission checklist
#
# **Explanation:** Confirm that the main output files exist before submitting the project. Submit the notebook together with the original CSV (so the reviewer can rerun it) and the generated `outputs` folder.

# %%
required_files = [
    OUTPUT_DIR / "amazon_sales_cleaned.csv",
    OUTPUT_DIR / "amazon_sales_core_sales.csv",
    OUTPUT_DIR / "missing_value_report.csv",
    OUTPUT_DIR / "kpi_summary.csv",
    OUTPUT_DIR / "category_performance.csv",
    OUTPUT_DIR / "monthly_sales_trend.csv",
    CHART_DIR / "revenue_by_category.png",
    CHART_DIR / "monthly_revenue_trend.png",
    CHART_DIR / "revenue_share_by_category.png",
    CHART_DIR / "amazon_sales_dashboard.png",
    OUTPUT_DIR / "key_findings.txt"
]

submission_check = pd.DataFrame({
    "File": [str(path) for path in required_files],
    "Created": [path.exists() for path in required_files]
})

display(submission_check)
print("All required files created:", submission_check["Created"].all())

# %% [markdown]
# ---
# ## Final notes for the report
#
# 1. State clearly that the analysis uses order-line records from March 31, 2022 to June 29, 2022.
# 2. Explain the six duplicate rows removed and why repeated `order_id` values were retained.
# 3. Mention that missing `amount` values were not filled in, because doing so would fabricate revenue.
# 4. Define the sales KPI filter exactly as shown in Cell 11.
# 5. Mention that no customer ID or payment-mode column exists in the supplied CSV, so those handbook questions cannot be answered from this file.
# 6. Include the exported charts and use the generated findings as a starting point for your own interpretation.
#
# **Submission tip:** Keep the raw CSV unchanged, submit this notebook, and include the generated `outputs` folder (cleaned data, KPI tables, charts, and `key_findings.txt`).
