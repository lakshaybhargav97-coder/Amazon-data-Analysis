# Amazon Sales Data Analysis — Week 1 Internship Assignment

**Organization:** WeIntern Pvt Ltd  
**Project:** Data Science Internship — Week 1  
**Analysis tools:** Python, Pandas, NumPy, Matplotlib, Jupyter Notebook  
**Dataset:** `Amazon Sale Report.csv`

---

## 1. Project Overview

This project completes the Week 1 Data Science Internship assignment using the supplied Amazon Sale Report dataset. The objective is to practise a complete data-analysis workflow: inspect raw transactional data, clean and validate it, calculate business performance indicators, identify sales and geographic patterns, create visualizations, and save the results in a review-ready structure.

The work is organized into three main parts from the assignment handbook:

1. **Task 1 — E-Commerce Dataset Cleaning:** inspect the source data, identify missing values and duplicate records, standardize fields, validate values, and export a cleaned dataset.
2. **Task 2 — Sales Data Analysis:** calculate revenue and order KPIs, compare product categories and styles, study monthly sales trends, and examine geographic and B2B segments.
3. **Task 3 — Visualization Challenge:** create bar, line, and pie charts, plus a one-page static dashboard mockup.

The main analysis is documented cell by cell in `Amazon_Sales_Week1_Analysis.ipynb`. Each analysis section includes a short explanation of its purpose and the decisions made.

## 2. Dataset Description

The input file is `Amazon Sale Report.csv`.

- **Original size:** 128,975 rows and 24 columns.
- **Date coverage:** 31 March 2022 to 29 June 2022.
- **Record type:** order-line / item-level transactional records. A single `Order ID` may appear on multiple rows when an order contains multiple product lines.
- **Important fields:** `Order ID`, `Date`, `Status`, `Fulfilment`, `Sales Channel`, `Style`, `SKU`, `Category`, `Size`, `Courier Status`, `Qty`, `Amount`, shipping city/state/postal code/country, `B2B`, and fulfilment/promotion fields.

The source also contains an `index` field and an `Unnamed: 22` export artefact. These are not used as business attributes and are removed during preparation.

## 3. Project Structure

After extracting the submission ZIP, the project is organized as follows:

```text
amazon-sales-week1-assignment/
│
├── Amazon Sale Report.csv                 # Original, unchanged source dataset
├── Amazon_Sales_Week1_Analysis.ipynb      # Main notebook with explanations and outputs
├── Amazon_Sales_Week1_Analysis.py         # Python script with # %% cell sections
├── README.md                              # Project documentation
│
└── outputs/
    ├── amazon_sales_cleaned.csv           # Cleaned row-level dataset
    ├── amazon_sales_core_sales.csv        # Records used for core sales KPIs
    ├── kpi_summary.csv                    # Main KPI results
    ├── missing_value_report.csv           # Missing count and percentage by field
    ├── missing_value_decisions.csv        # Documented missing-value treatment
    ├── data_validation_summary.csv        # Validation checks and counts
    ├── order_status_summary.csv           # Order status counts and unique orders
    ├── courier_status_counts.csv          # Courier status counts
    ├── category_performance.csv           # Category revenue, units, and orders
    ├── product_performance.csv            # Product-style performance
    ├── monthly_sales_trend.csv             # Monthly revenue, orders, and units
    ├── state_performance.csv              # State-level performance
    ├── city_performance.csv               # City-level performance
    ├── b2b_segment_summary.csv            # B2B / non-B2B comparison
    ├── key_findings.txt                   # Generated analytical observations
    │
    └── charts/
        ├── amazon_sales_dashboard.png      # One-page dashboard mockup
        ├── revenue_by_category.png         # Category revenue bar chart
        ├── monthly_revenue_trend.png       # Monthly revenue line chart
        ├── revenue_share_by_category.png   # Category revenue-share pie chart
        └── courier_status_counts.png       # Courier status bar chart
```

> The notebook creates the `outputs/` directory and writes the analysis files there when all cells are run successfully. If the submission ZIP already contains generated outputs, those files can be reviewed without rerunning the notebook.

## 4. Tools and Libraries

- **Python** — programming language for the analysis.
- **Pandas** — loading, cleaning, grouping, and summarizing tabular data.
- **NumPy** — numerical operations.
- **Matplotlib** — charts and the static dashboard mockup.
- **Jupyter Notebook / JupyterLab** — cell-wise execution and documentation.

Install the required packages with:

```bash
pip install pandas numpy matplotlib notebook
```

## 5. How to Run the Project

### Option A — Jupyter Notebook / JupyterLab

1. Download and extract the project ZIP, or clone the GitHub repository.
2. Keep `Amazon Sale Report.csv` in the same folder as the notebook.
3. Open a terminal in the project folder.
4. Install the libraries listed above.
5. Start Jupyter:

   ```bash
   jupyter notebook
   ```

   Or, to use JupyterLab:

   ```bash
   jupyter lab
   ```

6. Open `Amazon_Sales_Week1_Analysis.ipynb`.
7. Run the cells in order, from the first setup cell through the final checklist cell.
8. Review the generated tables and charts in the notebook and in the `outputs/` folder.

### Option B — Google Colab

1. Upload `Amazon_Sales_Week1_Analysis.ipynb` to Google Colab.
2. Run the notebook from the first cell.
3. When prompted by the data-loading cell, upload `Amazon Sale Report.csv`.
4. Run the remaining cells in order. The notebook saves the generated files under `outputs/` in the active Colab session.

### Option C — Python script

The `.py` file is organized with `# %%` cell markers and can be opened in editors that support interactive Python cells, such as Visual Studio Code. Keep the source CSV in the working directory, or update `DATA_PATH` in the setup section to point to its location.

## 6. Data Cleaning and Preparation

The notebook follows a documented, non-destructive cleaning process. The raw file is loaded separately and is not overwritten.

### 6.1 Column names and irrelevant fields

- Strip extra spaces and standardize column names to lowercase `snake_case`.
- Remove the source `index` field because it is only a row/export identifier.
- Remove `unnamed_22` because it is an empty export artefact, not an analytical field.
- Keep business fields needed for sales, status, product, and shipping analysis.

### 6.2 Duplicate records

- Check for fully duplicated records across meaningful columns.
- Remove **six exact duplicate rows**.
- Do not remove rows simply because `order_id` repeats. Repeated order IDs can represent valid multiple product lines belonging to one order.

**Row count after cleaning:** 128,969.

### 6.3 Data types and standardization

- Parse `date` into a datetime field using the date format in the source file.
- Convert quantity and amount fields to numeric values safely.
- Standardize text values by trimming unnecessary whitespace and normalizing text formatting where applicable.
- Keep postal codes as text because they are identifiers, not quantities.

### 6.4 Missing values

Missing values are measured and exported in `missing_value_report.csv`. They are not filled blindly.

| Field | Treatment |
|---|---|
| `amount` | Retained as missing; not imputed because an estimated value would create unsupported revenue. |
| Shipping city/state | Retained as missing; excluded from location summaries where a location is required. |
| `courier_status` | Retained as missing in the cleaned data; displayed as `Not recorded` only in the courier-status chart. |
| `promotion_ids` | Retained as missing; no promotion is inferred. |
| `fulfilled_by` | Retained as missing; it may not apply to every fulfilment type. |
| `currency` | Retained as missing; no currency is assumed for an incomplete record. |

### 6.5 Validation checks

The notebook checks invalid dates, negative and zero quantities, negative and zero amounts, missing amount values, missing geographic fields, and missing courier status. In the cleaned data, the validation summary reports:

- 0 invalid or missing dates after parsing.
- 0 negative quantities.
- 12,804 zero-quantity rows.
- 0 negative amounts.
- 2,343 zero-amount rows.
- 7,792 missing amount values.
- 33 rows with missing city or state information.
- 6,872 rows with missing courier status.

Zero quantity and zero amount records are retained in the cleaned dataset because they may be relevant to cancelled or other non-sales statuses. They are not included in the core positive-sales KPI dataset.

## 7. Sales Analysis Methodology

### 7.1 Definition of the core sales dataset

For the main revenue and sales KPIs, a row is included only when all of the following conditions are met:

- `status` is `Shipped` or `Shipped - Delivered to Buyer`.
- `qty` is greater than zero.
- `amount` is greater than zero.
- `date` is valid.

This produces **104,120 order-line records** in `amazon_sales_core_sales.csv`.

This is an explicit analysis rule for consistency. The generic `Shipped` status does not, by itself, establish a more precise delivery confirmation. Therefore, revenue in this project is described as **recorded revenue for the selected shipment statuses**, not audited accounting revenue.

### 7.2 KPI definitions

| KPI | Calculation / meaning |
|---|---|
| Total Revenue | Sum of `amount` in the core sales dataset. |
| Total Orders | Number of distinct `order_id` values in the core sales dataset. |
| Average Order Value (AOV) | Total Revenue divided by Total Orders. |
| Total Units Sold | Sum of `qty` in the core sales dataset. |
| Top Category | Category with the highest sum of `amount`. |
| Best Product Style | `style` with the highest sum of `amount`. |

Orders are counted using unique order IDs so that an order with multiple product lines is not counted as multiple orders. The `style` column is used as the product-level identifier because the source does not provide a separate descriptive product-name field.

### 7.3 Additional analysis

- **Category and product:** compare revenue, units sold, number of unique orders, and category revenue share.
- **Monthly trend:** aggregate revenue, orders, and units by month.
- **Order and courier status:** summarize order status and courier tracking status separately.
- **Geographic analysis:** compare shipping states and cities using available location information.
- **B2B segment:** compare B2B and non-B2B records using revenue, orders, units, and average order value.

## 8. Key Results

The following results are generated from the current supplied CSV and the core sales rule described above.

| KPI | Result |
|---|---:|
| Total recorded revenue | ₹68,972,435.00 |
| Total unique orders | 97,043 |
| Average order value | ₹710.74 |
| Total units sold | 104,500 |
| Highest-revenue category | Set |
| Highest-revenue product style | JNE3797 |

Additional observations:

1. **Set** is the top revenue-generating category, contributing ₹34,372,873, or approximately **49.84%** of the core sales revenue.
2. **April 2022** is the highest-revenue month in the supplied period, with recorded revenue of ₹25,664,935.
3. **Bengaluru** has the highest number of unique orders among records with an available shipping city.
4. **Maharashtra** is the highest-revenue state among records with an available shipping state.
5. B2B records contribute approximately **0.79%** of core sales revenue; the remaining share is from records marked non-B2B.
6. March and June are partial months in this dataset, so their totals should not be directly interpreted as full-month comparisons against April and May.

## 9. Visualizations

The project creates and saves the following figures:

- **Revenue by Category — bar chart:** compares category-level revenue.
- **Monthly Revenue Trend — line chart:** shows how recorded revenue changes across the available months.
- **Revenue Share by Category — pie chart:** shows the revenue contribution of the five largest categories and combines the remaining categories as `Other` for readability.
- **Courier Status Counts — bar chart:** compares order-line counts by courier status, including a chart-only `Not recorded` group.
- **Amazon Sales Dashboard — static mockup:** presents KPI values and supporting charts on one page.

All figures are stored in `outputs/charts/`.

### Dashboard preview

![Amazon Sales Performance Dashboard](outputs/charts/amazon_sales_dashboard.png)

## 10. Project Outputs

The `outputs/` folder contains:

- Cleaned row-level dataset and core sales dataset.
- KPI summary table.
- Missing-value report and documented missing-value decisions.
- Data validation summary.
- Order status and courier status summaries.
- Category, product-style, monthly, state, city, and B2B performance tables.
- Four individual charts and the dashboard mockup.
- Automatically generated key findings in `key_findings.txt`.

The original CSV is kept unchanged so that cleaning decisions can be reviewed and the analysis can be reproduced.

## 11. Dataset Limitations and Assumptions

- **No Customer ID:** the dataset cannot support reliable repeat-customer counts, customer lifetime value, or customer-level purchase frequency analysis. Geographic and B2B segment summaries are used instead; they are not a substitute for customer-level analysis.
- **No payment-mode field:** payment-method comparisons cannot be performed from this file.
- **No descriptive product-name field:** `style` is used as the product-style identifier for ranking products.
- **Shipment status interpretation:** the selected statuses are used as the stated KPI inclusion rule. The generic `Shipped` label does not prove final delivery.
- **Partial months:** March 2022 begins on 31 March and June 2022 ends on 29 June; monthly totals for these months cover only the available portion of each month.
- **Missing values:** missing financial and geographic values are retained rather than guessed. This means totals and geographic summaries use only the records that satisfy their respective calculation requirements.
- **Order lines vs. orders:** the source is item/order-line based. Row counts and distinct order counts are different measures and are labelled accordingly.

## 12. Assignment Deliverables Checklist

- [x] Raw dataset inspected and described.
- [x] Missing-value report created.
- [x] Duplicate records checked and documented.
- [x] Data types and validation checks performed.
- [x] Cleaned dataset exported separately from the original.
- [x] Cleaning decisions documented.
- [x] Main sales KPIs calculated.
- [x] Category, product, monthly, geographic, and B2B analysis completed.
- [x] Bar chart created.
- [x] Line chart created.
- [x] Pie chart created.
- [x] Static dashboard mockup created.
- [x] Findings and output files saved.
- [ ] Add the final GitHub repository URL before submitting, if required by the internship.

## 13. Author / Submission Details

**Project:** Amazon Sales Data Analysis — Week 1  
**Organization:** WeIntern Pvt Ltd  
**Prepared for:** Data Science Internship Assignment  
**Author:** Lakshay Bhargav.  
**Repository URL:** Add your GitHub repository link here after creating the repository.

---


