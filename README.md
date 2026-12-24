                                 Sales and Demand Forecasting Using Machine Learning

## 1. Project Overview

Sales and Demand Forecasting is a machine learning project that analyzes historical sales data to predict future sales. It helps businesses understand sales patterns, identify top-performing product categories and regions, and make better business decisions.

This project uses Python, Pandas, NumPy, and Matplotlib to analyze sales data, compare forecasting methods, and predict future sales.

## 2. Problem Statement

Businesses need to estimate future sales to manage inventory, plan resources, and improve business performance. Without proper forecasting, businesses may face overstocking, product shortages, and poor planning.

This project analyzes historical sales data and uses forecasting techniques to estimate future sales trends.

## 3. Objectives

- Analyze historical sales data.
- Clean and preprocess the dataset.
- Perform monthly sales analysis.
- Compare different forecasting models.
- Evaluate model performance using error metrics.
- Predict sales for the next three months.
- Generate visualizations and business insights.

## 4. Dataset

**Dataset Name:** Sample Superstore Sales Dataset

**Source:** GitHub

The dataset contains 8,399 records and 21 columns, including:

- Order Date
- Sales
- Profit
- Order Quantity
- Product Category
- Product Sub-Category
- Region
- Customer Information

The dataset is used to understand historical sales patterns and forecast future demand.

## 5. Technologies Used

- Python 3.12
- Pandas – Data processing and analysis
- NumPy – Numerical calculations and regression
- Matplotlib – Data visualization
- Git and GitHub – Version control and project hosting

## 6. Project Workflow

1. Dataset Collection
2. Data Cleaning and Preprocessing
3. Monthly Sales Aggregation
4. Exploratory Data Analysis
5. Forecasting Model Development
6. Model Evaluation and Comparison
7. Future Sales Prediction
8. Visualization and Business Insights

## 7. Forecasting Models

The project compares five forecasting approaches:

1. **Naive Forecast:** Uses the previous month's sales as the next month's prediction.
2. **Rolling Moving Average:** Uses the average of the previous three months' sales.
3. **Seasonal Naive:** Uses sales from the same month in the previous year.
4. **Linear Trend Regression:** Identifies the overall sales trend using linear regression.
5. **Seasonal Trend Regression:** Uses time trends and seasonal patterns to forecast sales.

The models are compared to identify the most suitable forecasting approach.

## 8. Model Evaluation

The forecasting models are evaluated using:

- **MAE (Mean Absolute Error):** Measures the average absolute difference between actual and predicted sales.
- **RMSE (Root Mean Squared Error):** Measures prediction errors while giving greater weight to larger errors.
- **MAPE (Mean Absolute Percentage Error):** Measures prediction error as a percentage.

The model with the lowest test MAE is selected as the best-performing model.

## 9. Business Insights

The analysis provides the following insights:

- Total Sales: 14,915,600.82
- Total Profit: 1,521,767.98
- Top Performing Category: Technology
- Top Performing Region: West

These insights help understand business performance and sales distribution.

## 10. Project Outputs

The project generates the following output files:

**CSV Files**
- monthly_sales.csv
- model_comparison.csv
- future_sales_forecast.csv
- category_sales_analysis.csv
- region_sales_analysis.csv

**Visualizations**
- monthly_sales_forecast.png
- model_comparison.png
- category_sales.png
- region_sales.png

**Business Report**
- business_insights.txt

## 11. How to Run the Project

### Step 1: Clone the Repository

```bash
git clone https://github.com/Sugunasasi/FUTURE_ML_01.git
```

### Step 2: Open the Project Folder

```bash
cd FUTURE_ML_01
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the Python Program

```bash
python sales_forecasting.py
```

The generated CSV files, visualizations, and business insights will be saved in the outputs folder.

## 12. Conclusion

This project demonstrates how historical sales data can be used to analyze business performance and forecast future sales. By comparing multiple forecasting techniques, the project identifies a suitable model for predicting upcoming sales.

The results can help businesses improve inventory planning, understand sales trends, and make data-driven decisions.

## 13. Future Enhancements

- Use advanced time-series forecasting algorithms.
- Improve prediction accuracy with additional features.
- Develop an interactive sales forecasting dashboard.
- Integrate real-time sales data for continuous forecasting.

---

**Internship:** Future Interns – Machine Learning Internship  
**Task:** FUTURE_ML_01 – Sales and Demand Forecasting  
**GitHub Repository:** https://github.com/Sugunasasi/FUTURE_ML_01
