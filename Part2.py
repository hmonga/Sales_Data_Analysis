"""
Part 2: Data Cleaning and Validation
=====================================
This script cleans the sales data by handling missing values and invalid entries,
then validates the data quality using assert statements.
"""

import pandas as pd

print("=" * 60)
print("PART 2: DATA CLEANING AND VALIDATION")
print("=" * 60)

# Load the sales data
file = pd.read_csv("sales_data_updated.csv")

# ============================================================================
# PART 1 TRANSFORMATIONS (Outlier Handling)
# ============================================================================
print("\nApplying Part 1 transformations (outlier handling)...")

# Convert to numeric, handling any non-numeric values
rev = pd.to_numeric(file['Revenue'], errors='coerce')
sales = pd.to_numeric(file['Sales'], errors='coerce')

file['Sales'] = sales 
file['Revenue'] = rev

# Calculate quartiles for IQR method
q1_revenue = file['Revenue'].quantile(0.25)
q1_sales = file['Sales'].quantile(0.25)
q3_revenue = file['Revenue'].quantile(0.75)
q3_sales = file['Sales'].quantile(0.75)
IQR_revenue = q3_revenue - q1_revenue
IQR_sales = q3_sales - q1_sales

# Define outlier boundaries (1.5 * IQR rule)
Sales_LB, Sales_UB = q1_sales - 1.5*(IQR_sales), q3_sales + 1.5*(IQR_sales)
Revenue_LB, Revenue_UB = q1_revenue - 1.5*(IQR_revenue), q3_revenue + 1.5*(IQR_revenue)

# Replace outliers with mean values
mean_rev = file['Revenue'].mean()
mean_sales = file['Sales'].mean()
file.loc[(file['Sales'] < Sales_LB) | (file['Sales'] > Sales_UB), 'Sales'] = mean_sales
file.loc[(file['Revenue'] < Revenue_LB) | (file['Revenue'] > Revenue_UB), 'Revenue'] = mean_rev

file['Revenue'] = file['Revenue'].round(2)

# ============================================================================
# PART 2: DATA CLEANING
# ============================================================================
print("\n" + "=" * 60)
print("CLEANING DATA")
print("=" * 60)

# Replace invalid entries (junk values) with appropriate defaults
print("\nReplacing invalid entries...")
file['Product'] = file['Product'].str.replace(r'^(\#\#\#|\?\?\?|junk_value)$', 'Misc', regex=True)
file['Region'] = file['Region'].str.replace(r'^(\#\#\#|\?\?\?|junk_value)$', 'Unknown', regex=True)

# Fill missing values in numeric columns with median
print("\nFilling missing values in numeric columns with median...")
medianRev = file['Revenue'].median()
file['Revenue'] = file['Revenue'].fillna(medianRev)

medianSales = file['Sales'].median()
file['Sales'] = file['Sales'].fillna(medianSales)

# Fill missing values in categorical columns with appropriate defaults
print("Filling missing values in categorical columns...")
file['Region'] = file['Region'].fillna('Unknown')
file['Product'] = file['Product'].fillna('Misc')

# Display cleaned data
print("\n" + "-" * 60)
print("First 50 rows of cleaned data:")
print("-" * 60)
print(file.head(50))

print("\n" + "-" * 60)
print("Missing values after cleaning:")
print("-" * 60)
print(file.isnull().sum())

# ============================================================================
# DATA VALIDATION
# ============================================================================
print("\n" + "=" * 60)
print("VALIDATING DATA QUALITY")
print("=" * 60)

# Assert that there are no missing values
print("\nChecking for missing values...")
assert file['Date'].isnull().sum() == 0, "Date column has missing values"
assert file['Region'].isnull().sum() == 0, "Region column has missing values"
assert file['Product'].isnull().sum() == 0, "Product column has missing values"
assert file['Sales'].isnull().sum() == 0, "Sales column has missing values"
assert file['Revenue'].isnull().sum() == 0, "Revenue column has missing values"
print("✓ All columns have zero missing values")

# Assert that there are no invalid entries
print("\nChecking for invalid entries...")
assert not file['Region'].str.contains(r'^(###|\?\?\?|junk_value)$', regex=True).any(), "Region column contains invalid entries"
assert not file['Product'].str.contains(r'^(###|\?\?\?|junk_value)$', regex=True).any(), "Product column contains invalid entries"
print("✓ All invalid entries have been replaced")

print("\n" + "=" * 60)
print("PART 2 COMPLETE - DATA CLEANED AND VALIDATED!")
print("=" * 60)
