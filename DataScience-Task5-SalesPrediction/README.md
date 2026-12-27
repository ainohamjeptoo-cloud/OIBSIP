# Sales Prediction

Oasis Infobyte Data Science Internship - Task 5

Predicting product sales based on TV, Radio, and Newspaper advertising spend using Python and Scikit-learn.

# Task 5: Sales Prediction using Machine Learning

## Objective
Predict product sales based on advertising spend on TV, Radio, and Newspaper.

## Dataset
Advertising dataset with 200 records. Features: TV, Radio, Newspaper budgets (in $1000s). Target: Sales (in thousand units). No missing values or duplicates.

## Approach
1. Exploratory Data Analysis and Correlation Analysis
2. Visualization (Heatmap, Scatter Plots, Distributions)
3. Train/Test Split (80/20)
4. Model Training: Linear Regression, Ridge, Decision Tree, Random Forest, Gradient Boosting
5. Evaluation with R², MAE, RMSE

## Results
| Model | R² Score | MAE | RMSE |
|-------|----------|-----|------|
| Gradient Boosting | 0.9831 | 0.6187 | 0.7298 |
| Random Forest | 0.9813 | 0.6201 | 0.7686 |
| Decision Tree | 0.9311 | 0.9850 | 1.4748 |
| Linear Regression | 0.8994 | 1.4608 | 1.7816 |
| Ridge Regression | 0.8994 | 1.4608 | 1.7816 |

## Key Insights
- TV is strongest driver (61% importance, correlation 0.782)
- Radio second (38% importance) with highest per-dollar impact
- Newspaper negligible (<1% importance)

## Files
- `sales_prediction.ipynb` - Main notebook
- `advertising.csv` - Dataset
- `sales_model.pkl` - Trained Gradient Boosting model

## Libraries
Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn