"""
Part 3: Feature Engineering and Predictive Modeling
===================================================
This script performs feature engineering, builds a linear regression model
to predict sales, and evaluates the model with predictions.
"""

import pandas as pd
from sklearn.linear_model import LinearRegression

print("=" * 60)
print("PART 3: FEATURE ENGINEERING AND PREDICTIVE MODELING")
print("=" * 60)

# Load the sales data
file = pd.read_csv("sales_data_updated.csv")

# ============================================================================
# PART 1 TRANSFORMATIONS (Outlier Handling)
# ============================================================================
print("\nApplying Part 1 transformations (outlier handling)...")

rev = pd.to_numeric(file['Revenue'], errors='coerce')
sales = pd.to_numeric(file['Sales'], errors='coerce')

file['Sales'] = sales 
file['Revenue'] = rev

q1_revenue = file['Revenue'].quantile(0.25)
q1_sales = file['Sales'].quantile(0.25)
q3_revenue = file['Revenue'].quantile(0.75)
q3_sales = file['Sales'].quantile(0.75)
IQR_revenue = q3_revenue - q1_revenue
IQR_sales = q3_sales - q1_sales

Sales_LB, Sales_UB = q1_sales - 1.5*(IQR_sales), q3_sales + 1.5*(IQR_sales)
Revenue_LB, Revenue_UB = q1_revenue - 1.5*(IQR_revenue), q3_revenue + 1.5*(IQR_revenue)

mean_rev = file['Revenue'].mean()
mean_sales = file['Sales'].mean()
file.loc[(file['Sales'] < Sales_LB) | (file['Sales'] > Sales_UB), 'Sales'] = mean_sales
file.loc[(file['Revenue'] < Revenue_LB) | (file['Revenue'] > Revenue_UB), 'Revenue'] = mean_rev

file['Revenue'] = file['Revenue'].round(2)

# ============================================================================
# PART 2 TRANSFORMATIONS (Data Cleaning)
# ============================================================================
print("Applying Part 2 transformations (data cleaning)...")

file['Product'] = file['Product'].str.replace(r'^(\#\#\#|\?\?\?|junk_value)$', 'Misc', regex=True)
file['Region'] = file['Region'].str.replace(r'^(\#\#\#|\?\?\?|junk_value)$', 'Unknown', regex=True)

medianRev = file['Revenue'].median()
file['Revenue'] = file['Revenue'].fillna(medianRev)

medianSales = file['Sales'].median()
file['Sales'] = file['Sales'].fillna(medianSales)
 
file['Region'] = file['Region'].fillna('Unknown')
file['Product'] = file['Product'].fillna('Misc')

# ============================================================================
# PART 3: DATA TRANSFORMATION
# ============================================================================
print("\n" + "=" * 60)
print("DATA TRANSFORMATION")
print("=" * 60)

# Create pivot table for time-series analysis
print("\nCreating pivot table (Date x Product)...")
pivoted_file = file.pivot_table(
    index='Date',
    columns='Product',
    values='Sales',
    aggfunc='mean'
)
pivoted_file_new = pivoted_file.fillna(0)

print("\nPivot table preview:")
print(pivoted_file_new.head())

# ============================================================================
# FEATURE ENGINEERING - ONE-HOT ENCODING
# ============================================================================
print("\n" + "=" * 60)
print("FEATURE ENGINEERING")
print("=" * 60)

# One-hot encode categorical variables (Region and Product)
print("\nOne-hot encoding categorical variables...")
columns_encode = ['Region', 'Product']
encoded_df = pd.get_dummies(file, columns=columns_encode, drop_first=True)

# Convert boolean columns to integers
for col in encoded_df.select_dtypes(include=['bool']).columns:
    encoded_df[col] = encoded_df[col].astype(int)

print("\nEncoded dataframe preview:")
print(encoded_df.head())
print(f"\nEncoded dataframe shape: {encoded_df.shape}")

# ============================================================================
# MODEL BUILDING
# ============================================================================
print("\n" + "=" * 60)
print("BUILDING PREDICTIVE MODEL")
print("=" * 60)

# Prepare target variable (Sales)
y = encoded_df['Sales']

print("\nTarget variable (Sales) preview:")
print(y.head())

# Prepare feature variables (Region and Product encoded columns)
region_columns = [col for col in encoded_df.columns if col.startswith('Region_') or col.startswith('Product_')]
X = encoded_df[region_columns]

print(f"\nNumber of features: {len(X.columns)}")
print(f"Feature names: {list(X.columns)}")

# Train Linear Regression model
print("\nTraining Linear Regression model...")
model = LinearRegression()
model.fit(X, y)

print("\nModel trained successfully!")
print(f"Model Coefficients: {model.coef_}")
print(f"Model Intercept: {model.intercept_:.2f}")

# ============================================================================
# MAKING PREDICTIONS
# ============================================================================
print("\n" + "=" * 60)
print("MAKING PREDICTIONS")
print("=" * 60)

# Prediction 1: North region, SparkLED Bulbs
print("\nPrediction 1: North region, SparkLED Bulbs")
new_data_point = {col: [0] for col in X.columns}
if 'Region_North' in X.columns:
    new_data_point['Region_North'][0] = 1
if 'Product_SparkLED Bulbs' in X.columns:
    new_data_point['Product_SparkLED Bulbs'][0] = 1

new_X_north_sparkled = pd.DataFrame(new_data_point)
predicted_sales_north_sparkled = model.predict(new_X_north_sparkled)
print(f"Predicted Sales: {predicted_sales_north_sparkled[0]:.2f}")

# Prediction 2: East region, FreshBrew Coffee
print("\nPrediction 2: East region, FreshBrew Coffee")
new_data_point_east_coffee = {col: [0] for col in X.columns}
# Using Unknown as proxy for East (since East might be dropped in drop_first=True)
if 'Region_Unknown' in X.columns:
    new_data_point_east_coffee['Region_Unknown'][0] = 1
elif 'Region_East' in X.columns:
    new_data_point_east_coffee['Region_East'][0] = 1
if 'Product_FreshBrew Coffee' in X.columns:
    new_data_point_east_coffee['Product_FreshBrew Coffee'][0] = 1

new_X_east_coffee = pd.DataFrame(new_data_point_east_coffee)
predicted_sales_east_coffee = model.predict(new_X_east_coffee)
print(f"Predicted Sales: {predicted_sales_east_coffee[0]:.2f}")

# Prediction 3: West region, EcoClean Detergent
print("\nPrediction 3: West region, EcoClean Detergent")
new_data_point_west_detergent = {col: [0] for col in X.columns}
if 'Region_West' in X.columns:
    new_data_point_west_detergent['Region_West'][0] = 1
if 'Product_EcoClean Detergent' in X.columns:
    new_data_point_west_detergent['Product_EcoClean Detergent'][0] = 1

new_X_west_detergent = pd.DataFrame(new_data_point_west_detergent)
predicted_sales_west_detergent = model.predict(new_X_west_detergent)
print(f"Predicted Sales: {predicted_sales_west_detergent[0]:.2f}")

# ============================================================================
# MODEL EVALUATION - COMPARING WITH ACTUAL AVERAGES
# ============================================================================
print("\n" + "=" * 60)
print("MODEL EVALUATION")
print("=" * 60)

# Calculate actual average sales for comparison
print("\nCalculating actual average sales for comparison...")
north_sparkled_sales = file.loc[(file['Region'] == 'North') & (file['Product'] == 'SparkLED Bulbs'), 'Sales']
average_spark = north_sparkled_sales.mean()

east_coffee_sales = file.loc[(file['Region'] == 'East') & (file['Product'] == 'FreshBrew Coffee'), 'Sales']
average_coffee = east_coffee_sales.mean()

west_detergent_sales = file.loc[(file['Region'] == 'West') & (file['Product'] == 'EcoClean Detergent'), 'Sales']
average_detergent = west_detergent_sales.mean()

print("\n" + "-" * 60)
print("Comparison: Predicted vs Actual Average Sales")
print("-" * 60)
print(f"North, SparkLED Bulbs:")
print(f"  Predicted: {predicted_sales_north_sparkled[0]:.2f}")
print(f"  Actual Average: {average_spark:.2f}")
print(f"  Difference: {abs(predicted_sales_north_sparkled[0] - average_spark):.2f}")

print(f"\nEast, FreshBrew Coffee:")
print(f"  Predicted: {predicted_sales_east_coffee[0]:.2f}")
print(f"  Actual Average: {average_coffee:.2f}")
print(f"  Difference: {abs(predicted_sales_east_coffee[0] - average_coffee):.2f}")

print(f"\nWest, EcoClean Detergent:")
print(f"  Predicted: {predicted_sales_west_detergent[0]:.2f}")
print(f"  Actual Average: {average_detergent:.2f}")
print(f"  Difference: {abs(predicted_sales_west_detergent[0] - average_detergent):.2f}")

print("\n" + "=" * 60)
print("PART 3 COMPLETE!")
print("=" * 60)
