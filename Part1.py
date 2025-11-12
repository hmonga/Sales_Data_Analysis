"""
Part 1: Data Exploration and Outlier Detection
==============================================
This script performs initial data exploration, identifies and handles outliers,
and analyzes revenue patterns by product and region.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the sales data
print("=" * 60)
print("PART 1: DATA EXPLORATION AND OUTLIER DETECTION")
print("=" * 60)

file = pd.read_csv("sales_data_updated.csv")
print(f"\nDataset loaded successfully!")
print(f"Dataset shape: {file.shape[0]} rows × {file.shape[1]} columns")

# Display first 50 rows to understand data structure
print("\n" + "=" * 60)
print("First 50 rows of the dataset:")
print("=" * 60)
print(file.head(50))

# Finding Missing values
print("\n" + "=" * 60)
print("MISSING VALUE ANALYSIS")
print("=" * 60)
print(f"Total rows in dataset: {file.shape[0]}")
print("\nPercentage of missing values per column:")
missing_pct = (file.isnull().sum() / file.shape[0]) * 100
print(missing_pct) 


# ============================================================================
# OUTLIER DETECTION AND TREATMENT USING IQR METHOD
# ============================================================================
print("\n" + "=" * 60)
print("OUTLIER DETECTION AND TREATMENT")
print("=" * 60)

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

# Calculate Interquartile Range (IQR)
IQR_revenue = q3_revenue - q1_revenue
IQR_sales = q3_sales - q1_sales

# Define outlier boundaries (1.5 * IQR rule)
Sales_LB, Sales_UB = q1_sales - 1.5*(IQR_sales), q3_sales + 1.5*(IQR_sales)
Revenue_LB, Revenue_UB = q1_revenue - 1.5*(IQR_revenue), q3_revenue + 1.5*(IQR_revenue)

# Identify outliers
outliers_Sales = file[(file['Sales'] < Sales_LB) | (file['Sales'] > Sales_UB)] 
outliers_Revenue = file[(file['Revenue'] < Revenue_LB) | (file['Revenue'] > Revenue_UB)]

print(f"\nOutliers detected:")
print(f"  - Sales outliers: {len(outliers_Sales)} rows")
print(f"  - Revenue outliers: {len(outliers_Revenue)} rows")

# Replace outliers with mean values
mean_rev = file['Revenue'].mean()
mean_sales = file['Sales'].mean()
file.loc[(file['Sales'] < Sales_LB) | (file['Sales'] > Sales_UB), 'Sales'] = mean_sales
file.loc[(file['Revenue'] < Revenue_LB) | (file['Revenue'] > Revenue_UB), 'Revenue'] = mean_rev

print(f"\nOutliers replaced with mean values:")
print(f"  - Mean Sales: {mean_sales:.2f}")
print(f"  - Mean Revenue: {mean_rev:.2f}")

print("\n" + "-" * 60)
print("Sales Statistics (after outlier treatment):")
print("-" * 60)
print(file['Sales'].describe())

print("\n" + "-" * 60)
print("Revenue Statistics (after outlier treatment):")
print("-" * 60)
print(file['Revenue'].describe())

# ============================================================================
# REVENUE ANALYSIS BY PRODUCT
# ============================================================================
print("\n" + "=" * 60)
print("REVENUE ANALYSIS BY PRODUCT")
print("=" * 60)

# Round revenue to 2 decimal places for cleaner output
file['Revenue'] = file['Revenue'].round(2)

# Calculate total revenue by product
totalRev = file.groupby('Product')['Revenue'].sum() 
print("\nTotal Revenue by Product:")
print(totalRev)

print("\n" + "-" * 60)
print("Revenue Summary Statistics:")
print("-" * 60)
print(f"  Maximum Revenue (Product): ${totalRev.max():,.2f}")
print(f"  Median Revenue (Product): ${totalRev.median():,.2f}")
print(f"  Minimum Revenue (Product): ${totalRev.min():,.2f}")

# ============================================================================
# BEST PRODUCT BY REGION ANALYSIS
# ============================================================================
print("\n" + "=" * 60)
print("BEST PRODUCT BY REGION")
print("=" * 60)

# Calculate total revenue by product and region
totalRev = file.groupby(['Product','Region'])['Revenue'].sum() 

# Find the best product for each region (highest revenue)
best_product = totalRev.groupby(level='Region').apply(lambda x: x.idxmax())
print("\nBest performing product by region:")
print(best_product)

# Save results to CSV for further analysis
best_product.to_csv('Best_product.csv')
print("\n✓ Results saved to 'Best_product.csv'")



# ============================================================================
# DATA VISUALIZATION
# ============================================================================
print("\n" + "=" * 60)
print("GENERATING VISUALIZATIONS")
print("=" * 60)

# Prepare data for visualization
revenue_df = totalRev.reset_index(name='Revenue')

# Create a comprehensive bar chart
plt.figure(figsize=(14, 8))
sns.barplot(
    x='Region',
    y='Revenue',
    hue='Product',
    data=revenue_df,
    palette='Set2'
)

plt.title('Total Revenue by Product and Region', fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Region', fontsize=12, fontweight='bold')
plt.ylabel('Total Revenue ($)', fontsize=12, fontweight='bold')
plt.xticks(rotation=45, ha='right')
plt.legend(title='Product', bbox_to_anchor=(1.05, 1), loc='upper left', frameon=True)
plt.grid(axis='y', alpha=0.3, linestyle='--')
plt.tight_layout()

# Save the visualization
plt.savefig('revenue_by_product_region.png', dpi=300, bbox_inches='tight')
print("✓ Visualization saved as 'revenue_by_product_region.png'")

plt.show()
print("\n" + "=" * 60)
print("PART 1 COMPLETE!")
print("=" * 60)