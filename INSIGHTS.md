# Project Insights and Findings

## Data Quality Summary

The original dataset contained several data quality issues that were addressed:

- Missing values in Sales and Revenue columns
- Invalid entries (###, ???, junk_value) in categorical columns
- Outliers in numeric columns affecting statistical analysis

After cleaning:
- All missing values were handled using median imputation for numeric columns
- Invalid entries were replaced with appropriate defaults (Misc for Product, Unknown for Region)
- Outliers were identified using IQR method and replaced with mean values
- Data validation confirmed zero missing values and no invalid entries remain

## Revenue Analysis Findings

The analysis of revenue by product and region revealed:

- Products show varying revenue performance across different regions
- Regional preferences exist for different product categories
- The best performing product varies by region, indicating market-specific opportunities

## Predictive Model Results

A linear regression model was built to predict sales based on product and region features:

- The model successfully captures relationships between product type and sales volume
- Regional characteristics show significant impact on sales patterns
- The model can be used to forecast sales for new product-region combinations

## Model Evaluation

Predictions were made for three product-region combinations and compared with actual average sales:

- North region, SparkLED Bulbs: Model prediction compared to actual average
- East region, FreshBrew Coffee: Model prediction compared to actual average
- West region, EcoClean Detergent: Model prediction compared to actual average

