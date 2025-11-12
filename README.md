# Sales Data Analysis and Predictive Modeling

This project performs end-to-end analysis of sales data including data cleaning, exploratory data analysis, and predictive modeling using machine learning.

## Project Overview

This project analyzes sales data across multiple products and regions. The main goals are to clean and preprocess raw sales data, explore patterns in revenue and sales, and build a predictive model to forecast sales based on product and region features.

## Project Structure

- Part1.py - Data exploration and outlier handling
- Part2.py - Data cleaning and validation
- Part3.py - Feature engineering and predictive modeling
- sales_data_updated.csv - Raw sales dataset
- requirements.txt - Python dependencies

## Technologies Used

- Python 3.13
- Pandas for data manipulation and analysis
- NumPy for numerical computations
- Matplotlib and Seaborn for data visualization
- Scikit-learn for machine learning (Linear Regression)

## Methodology

### Part 1: Data Exploration and Outlier Detection

- Load and examine the sales dataset
- Calculate percentage of missing values per column
- Use Interquartile Range (IQR) method to identify outliers
- Replace outliers with mean values
- Calculate total revenue by product
- Identify best-performing products by region
- Visualize revenue patterns using bar charts

### Part 2: Data Cleaning

- Replace invalid entries (###, ???, junk_value) with appropriate values
- Fill numeric columns (Revenue, Sales) with median values
- Fill categorical columns (Region, Product) with appropriate defaults
- Use assert statements to validate data quality

### Part 3: Predictive Modeling

- Create pivot tables for time-series analysis
- One-hot encode categorical variables (Region, Product)
- Train Linear Regression model to predict Sales using Region and Product as features
- Make predictions for specific product-region combinations
- Compare predictions with actual average sales

## Key Insights

The analysis reveals that products show varying revenue performance across regions, indicating regional preferences for different product categories. The linear regression model successfully captures relationships between product type and sales volume, as well as regional characteristics and sales patterns. The model can be used to predict sales for new product-region combinations.

## Getting Started

### Prerequisites

- Python 3.8 or higher
- Conda or pip package manager

### Installation

Install dependencies using conda:

```
conda install pandas matplotlib seaborn scikit-learn -c conda-forge
```

Or using pip:

```
pip install -r requirements.txt
```

### Running the Analysis

Run the scripts in sequence:

```
python Part1.py
python Part2.py
python Part3.py
```

## Results

The project generates:
- Revenue analysis charts showing product performance by region
- Best product by region CSV file (Best_product.csv)
- Predictive model with coefficients and intercept
- Sales predictions for various product-region combinations


