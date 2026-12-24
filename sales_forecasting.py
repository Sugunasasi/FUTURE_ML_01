
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
os.makedirs("outputs", exist_ok=True)

print("=" * 60)
print("INTELLIGENT SALES FORECASTING AND BUSINESS INSIGHTS")
print("=" * 60)

# 1. LOAD DATA

df = pd.read_csv(
    "dataset/Sample - Superstore Sales (Excel).csv",
    encoding="cp1252"
)

df["Order Date"] = pd.to_datetime(
    df["Order Date"], format="mixed", errors="coerce"
)

df["Sales"] = pd.to_numeric(df["Sales"], errors="coerce")
df["Profit"] = pd.to_numeric(df["Profit"], errors="coerce")

df = df.dropna(subset=["Order Date", "Sales"])

print("\nDataset loaded successfully!")
print("Records:", len(df))
print("Columns:", len(df.columns))

# 2. MONTHLY SALES AGGREGATION

monthly_sales = (
    df.set_index("Order Date")["Sales"]
    .resample("MS")
    .sum()
)

monthly_sales = monthly_sales.asfreq("MS", fill_value=0)

monthly = pd.DataFrame({
    "Month": monthly_sales.index,
    "Sales": monthly_sales.values
})

monthly["Year"] = monthly["Month"].dt.year
monthly["Month_Number"] = monthly["Month"].dt.month
monthly["Quarter"] = monthly["Month"].dt.quarter
monthly["Time_Index"] = np.arange(len(monthly))

monthly.to_csv("outputs/monthly_sales.csv", index=False)

sales = monthly["Sales"].values
months = monthly["Month_Number"].values
time_index = np.arange(len(sales))

if len(sales) < 24:
    raise ValueError("At least 24 months of data are required.")

# 3. TRAIN AND TEST SPLIT

split = int(len(sales) * 0.80)

train_y = sales[:split]
test_y = sales[split:]

train_x = time_index[:split]
test_x = time_index[split:]

print("\nTraining months:", len(train_y))
print("Testing months:", len(test_y))

# 4. FEATURE ENGINEERING

def seasonal_features(indices):
    month_values = months[indices]

    return np.column_stack([
        np.ones(len(indices)),
        indices,
        np.sin(2 * np.pi * month_values / 12),
        np.cos(2 * np.pi * month_values / 12)
    ])

# 5. FORECASTING MODELS

# Model 1: Naive Forecast
naive_predictions = np.array([
    sales[i - 1] for i in test_x
])

# Model 2: Rolling Moving Average
moving_average_predictions = np.array([
    np.mean(sales[i - 3:i]) for i in test_x
])

# Model 3: Seasonal Naive Forecast
seasonal_naive_predictions = np.array([
    sales[i - 12] for i in test_x
])

# Model 4: Linear Trend Regression
trend_coefficients = np.polyfit(
    train_x, train_y, 1
)

trend_predictions = np.polyval(
    trend_coefficients, test_x
)

# Model 5: Seasonal Trend Regression
train_features = seasonal_features(train_x)
test_features = seasonal_features(test_x)

seasonal_coefficients = np.linalg.lstsq(
    train_features, train_y, rcond=None
)[0]

seasonal_predictions = test_features @ seasonal_coefficients

# 6. MODEL EVALUATION

def calculate_metrics(actual, predicted):
    mae = np.mean(np.abs(actual - predicted))

    rmse = np.sqrt(
        np.mean((actual - predicted) ** 2)
    )

    nonzero = actual != 0

    if np.any(nonzero):
        mape = np.mean(
            np.abs(
                (actual[nonzero] - predicted[nonzero])
                / actual[nonzero]
            )
        ) * 100
    else:
        mape = np.nan

    return mae, rmse, mape


model_predictions = {
    "Naive Forecast": naive_predictions,
    "Rolling Moving Average": moving_average_predictions,
    "Seasonal Naive": seasonal_naive_predictions,
    "Linear Trend Regression": trend_predictions,
    "Seasonal Trend Regression": seasonal_predictions
}

results = []

for name, predictions in model_predictions.items():

    mae, rmse, mape = calculate_metrics(
        test_y, predictions
    )

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "MAPE_Percent": mape
    })

comparison = pd.DataFrame(results)
comparison = comparison.sort_values("MAE")

comparison.to_csv(
    "outputs/model_comparison.csv",
    index=False
)

best_model = comparison.iloc[0]["Model"]
best_test_predictions = model_predictions[best_model]

print("\nMODEL PERFORMANCE COMPARISON")
print(comparison.round(2).to_string(index=False))

print("\nBest model based on test MAE:", best_model)

# 7. FORECAST NEXT THREE MONTHS

future_indices = np.arange(
    len(sales), len(sales) + 3
)

if best_model == "Naive Forecast":

    future_predictions = np.repeat(sales[-1], 3)

elif best_model == "Rolling Moving Average":

    history = list(sales)
    future_values = []

    for _ in range(3):
        prediction = np.mean(history[-3:])
        future_values.append(prediction)
        history.append(prediction)

    future_predictions = np.array(future_values)

elif best_model == "Seasonal Naive":

    history = list(sales)
    future_values = []

    for _ in range(3):
        prediction = history[-12]
        future_values.append(prediction)
        history.append(prediction)

    future_predictions = np.array(future_values)

elif best_model == "Linear Trend Regression":

    coefficients = np.polyfit(
        time_index, sales, 1
    )

    future_predictions = np.polyval(
        coefficients, future_indices
    )

else:

    all_features = seasonal_features(time_index)

    coefficients = np.linalg.lstsq(
        all_features, sales, rcond=None
    )[0]

    future_features = seasonal_features(future_indices)

    future_predictions = future_features @ coefficients

future_predictions = np.maximum(future_predictions, 0)

future_dates = pd.date_range(
    start=monthly["Month"].iloc[-1] + pd.offsets.MonthBegin(1),
    periods=3,
    freq="MS"
)

forecast = pd.DataFrame({
    "Month": future_dates,
    "Predicted_Sales": future_predictions
})

forecast.to_csv(
    "outputs/future_sales_forecast.csv",
    index=False
)

print("\nNEXT THREE MONTHS FORECAST")
print(forecast.round(2).to_string(index=False))

# 8. CATEGORY-WISE ANALYSIS

category_sales = (
    df.groupby("Product Category")
    .agg(
        Total_Sales=("Sales", "sum"),
        Total_Profit=("Profit", "sum")
    )
    .sort_values("Total_Sales", ascending=False)
    .reset_index()
)

category_sales.to_csv(
    "outputs/category_sales_analysis.csv",
    index=False
)

# 9. REGION-WISE ANALYSIS

region_sales = (
    df.groupby("Region")
    .agg(
        Total_Sales=("Sales", "sum"),
        Total_Profit=("Profit", "sum")
    )
    .sort_values("Total_Sales", ascending=False)
    .reset_index()
)

region_sales.to_csv(
    "outputs/region_sales_analysis.csv",
    index=False
)


# 10. MONTHLY SALES FORECAST GRAPH

plt.figure(figsize=(14, 7))

plt.plot(
    monthly["Month"].iloc[:split],
    train_y,
    label="Training Sales",
    marker="o"
)

plt.plot(
    monthly["Month"].iloc[split:],
    test_y,
    label="Actual Test Sales",
    marker="o"
)

plt.plot(
    monthly["Month"].iloc[split:],
    best_test_predictions,
    label="Test Predictions",
    linestyle="--",
    marker="s"
)

plt.plot(
    future_dates,
    future_predictions,
    label="Future Forecast",
    linestyle="--",
    marker="D",
    linewidth=2
)

plt.axvline(
    monthly["Month"].iloc[split],
    linestyle=":",
    label="Train-Test Split"
)

plt.title("Monthly Sales Forecasting", fontsize=16)
plt.xlabel("Month", fontsize=12)
plt.ylabel("Sales Amount", fontsize=12)
plt.xticks(rotation=45, ha="right")
plt.legend(loc="best")
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    "outputs/monthly_sales_forecast.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()



# 11. MODEL COMPARISON GRAPH

plt.figure(figsize=(12, 6))

model_plot = comparison.sort_values("MAE")

bars = plt.barh(
    model_plot["Model"],
    model_plot["MAE"]
)

max_value = model_plot["MAE"].max()

plt.xlim(0, max_value * 1.25)

for bar, value in zip(bars, model_plot["MAE"]):
    plt.text(
        value + max_value * 0.02,
        bar.get_y() + bar.get_height() / 2,
        f"{value:,.0f}",
        va="center",
        fontsize=10
    )

plt.title("Forecasting Model Performance Comparison", fontsize=15)
plt.xlabel("Mean Absolute Error (Lower is Better)")
plt.ylabel("Forecasting Model")
plt.gca().invert_yaxis()
plt.grid(axis="x", alpha=0.25)
plt.tight_layout()

plt.savefig("outputs/model_comparison.png", dpi=300)
plt.close()


# 12. CATEGORY SALES GRAPH

plt.figure(figsize=(10, 6))

category_plot = category_sales.sort_values("Total_Sales")

bars = plt.barh(
    category_plot["Product Category"],
    category_plot["Total_Sales"]
)

max_value = category_plot["Total_Sales"].max()

plt.xlim(0, max_value * 1.25)

for bar, value in zip(bars, category_plot["Total_Sales"]):
    plt.text(
        value + max_value * 0.02,
        bar.get_y() + bar.get_height() / 2,
        f"{value / 1_000_000:.2f}M",
        va="center",
        fontsize=10
    )

plt.title("Sales Performance by Product Category", fontsize=15)
plt.xlabel("Total Sales (Millions)")
plt.ylabel("Product Category")
plt.grid(axis="x", alpha=0.25)
plt.tight_layout()

plt.savefig("outputs/category_sales.png", dpi=300)
plt.close()


# 13. REGION SALES GRAPH

plt.figure(figsize=(12, 7))

region_plot = region_sales.sort_values("Total_Sales")

bars = plt.barh(
    region_plot["Region"],
    region_plot["Total_Sales"]
)

max_value = region_plot["Total_Sales"].max()

plt.xlim(0, max_value * 1.25)

for bar, value in zip(bars, region_plot["Total_Sales"]):
    plt.text(
        value + max_value * 0.02,
        bar.get_y() + bar.get_height() / 2,
        f"{value / 1_000_000:.2f}M",
        va="center",
        fontsize=10
    )

plt.title("Regional Sales Performance", fontsize=15)
plt.xlabel("Total Sales (Millions)")
plt.ylabel("Region")
plt.grid(axis="x", alpha=0.25)
plt.tight_layout()

plt.savefig("outputs/region_sales.png", dpi=300)
plt.close()


# 14. BUSINESS INSIGHTS REPORT

total_sales = df["Sales"].sum()
total_profit = df["Profit"].sum()

best_category = category_sales.iloc[0]
best_region = region_sales.iloc[0]
best_metrics = comparison.iloc[0]

with open(
    "outputs/business_insights.txt",
    "w",
    encoding="utf-8"
) as report:

    report.write("SALES FORECASTING BUSINESS INSIGHTS\n")
    report.write("=" * 45 + "\n\n")

    report.write(f"Total Sales: {total_sales:.2f}\n")
    report.write(f"Total Profit: {total_profit:.2f}\n")

    report.write(
        f"Top Category: {best_category['Product Category']}\n"
    )

    report.write(
        f"Top Region: {best_region['Region']}\n"
    )

    report.write(f"Best Model: {best_model}\n")
    report.write(f"MAE: {best_metrics['MAE']:.2f}\n")
    report.write(f"RMSE: {best_metrics['RMSE']:.2f}\n")
    report.write(f"MAPE: {best_metrics['MAPE_Percent']:.2f}%\n")

    report.write("\nFuture Sales Forecast:\n")
    report.write(forecast.round(2).to_string(index=False))

    report.write("\n\nCategory Analysis:\n")
    report.write(category_sales.round(2).to_string(index=False))

    report.write("\n\nRegion Analysis:\n")
    report.write(region_sales.round(2).to_string(index=False))

# 15. FINAL SUMMARY

print("\nBUSINESS INSIGHTS")
print("Total Sales:", round(total_sales, 2))
print("Total Profit:", round(total_profit, 2))
print("Top Category:", best_category["Product Category"])
print("Top Region:", best_region["Region"])

print("\nAll results saved in the outputs folder.")
print("\nPROJECT EXECUTION COMPLETED!")
