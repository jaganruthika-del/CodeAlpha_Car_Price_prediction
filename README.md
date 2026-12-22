# Task 3: Car Price Prediction with Machine Learning

**CodeAlpha Data Science Internship**

## Objective
Predict the selling price of a used car from its name, year, present (showroom) price, kilometres driven, fuel type, seller type, transmission, and number of previous owners — using a complete machine-learning workflow: preprocessing, feature engineering, model comparison, and evaluation.

## Dataset
- File: `data/car data.csv` — the exact Kaggle dataset linked in the CodeAlpha task document: https://www.kaggle.com/datasets/vijayaadithyanvg/car-price-predictionused-cars
- 301 used cars; 299 remain after removing exact duplicate rows
- Columns: `Car_Name`, `Year`, `Selling_Price`, `Present_Price`, `Driven_kms`, `Fuel_Type`, `Selling_type`, `Transmission`, `Owner`
- Target: `Selling_Price`, in lakhs of Indian rupees
- No missing values

## Approach
1. **Cleaning:** removed exact duplicate rows and checked for missing values.
2. **Exploration:** selling-price distribution; average price by fuel type (Diesel cars averaged 10.10 lakhs vs 3.26 lakhs for Petrol) and transmission (Automatic 9.07 lakhs vs Manual 3.92 lakhs); present price had the strongest correlation with selling price (0.876).
3. **Feature engineering:**
   - `Car_Age` — years since manufacture, measured from 2018 (the newest year in the dataset)
   - `Log_Driven_kms` — log transform of kilometres driven, which is heavily right-skewed
4. **Preprocessing pipeline:** median imputation + scaling for numeric features; most-frequent imputation + one-hot encoding for categorical features such as car name and fuel type.
5. **Train/test split:** 239 training / 60 test cars, stratified by price band so both sets contain cheap and expensive cars.
6. **Model comparison:** Ridge Regression, K-Nearest Neighbours, Random Forest, Extra Trees, and Gradient Boosting, compared with 5-fold cross-validation.
7. **Evaluation:** R², MAE, and RMSE on the held-out test set, plus permutation feature importance.

## Results
- Best model by cross-validation: **Gradient Boosting** (CV R² = 0.9053)
- **Test R² = 0.8973** — the model explains about 90% of selling-price variation
- **MAE = 0.631 lakhs** (about ₹63,100) and **RMSE = 1.241 lakhs** on test cars
- Most important feature by far: `Present_Price`, followed by car age/year and kilometres driven.
- Example: a 2016 Swift with present price 8.50 lakhs and 25,000 km driven was predicted to sell for **7.26 lakhs**.

## Files
- `car_price_prediction.py` — complete, runnable code
- `data/car data.csv` — dataset (as downloaded from Kaggle)
- `outputs/price_distribution.svg` (also saved as `.png` when the code is run), `outputs/price_relationships.svg` (also saved as `.png` when the code is run), `outputs/actual_vs_predicted.svg` (also saved as `.png` when the code is run), `outputs/feature_importance.svg` (also saved as `.png` when the code is run) — charts
- `outputs/metrics.json`, `outputs/test_predictions.csv` — results

## How to run
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
python car_price_prediction.py
```

## Key learnings
- Regression predicts a number; here the number is the selling price.
- A preprocessing pipeline prevents data leakage because imputation, scaling, and encoding are fitted only on training data.
- Stratifying the split by price band gives a fairer test set when prices range from 0.10 to 35 lakhs.
- MAE is easy to explain in business terms: predictions were off by about ₹63,100 on average.
