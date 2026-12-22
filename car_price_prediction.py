"""
CodeAlpha Data Science - Task 3: Car Price Prediction with Machine Learning
----------------------------------------------------------------------------
Goal: Predict the selling price of a used car from its name, year, present
(showroom) price, kilometres driven, fuel type, seller type, transmission,
and number of previous owners.

Dataset: data/car data.csv - the exact Kaggle dataset linked in the
CodeAlpha task document
(https://www.kaggle.com/datasets/vijayaadithyanvg/car-price-predictionused-cars).
Prices are in lakhs of Indian rupees.

Workflow:
1. Load and clean the dataset.
2. Explore price patterns (age, kilometres driven, fuel, transmission).
3. Engineer features: car age and log kilometres driven.
4. Preprocess numeric/categorical features with a Scikit-learn pipeline
   (imputation, scaling, one-hot encoding).
5. Compare regression models with cross-validation and evaluate the
   best one on held-out test data (R2, MAE, RMSE).

Run:  python car_price_prediction.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "car data.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
TARGET = "Selling_Price"  # in lakhs of rupees


def load_and_engineer() -> pd.DataFrame:
    df = pd.read_csv(DATA_FILE)
    df = df.drop_duplicates().reset_index(drop=True)

    # Feature engineering.
    # The newest cars in the dataset are from 2018, so age is measured
    # relative to 2018 (the period when these prices were recorded).
    reference_year = int(df["Year"].max())
    df["Car_Age"] = reference_year - df["Year"]
    # Kilometres driven is heavily right-skewed, so a log transform
    # helps linear models.
    df["Log_Driven_kms"] = np.log1p(df["Driven_kms"])
    return df


def explore(df: pd.DataFrame) -> None:
    print("Dataset shape:", df.shape)
    print("\nFirst 5 rows:\n", df.head())
    print("\nMissing values:\n", df.isna().sum())
    print("\nSelling price summary (lakhs):\n", df[TARGET].describe().round(2))
    print(
        "\nAverage selling price by fuel type (lakhs):\n",
        df.groupby("Fuel_Type")[TARGET].mean().sort_values(ascending=False).round(2),
    )
    print(
        "\nAverage selling price by transmission (lakhs):\n",
        df.groupby("Transmission")[TARGET].mean().round(2),
    )
    print(
        "\nCorrelation with selling price:\n",
        df.corr(numeric_only=True)[TARGET].sort_values(ascending=False).round(3),
    )

    plt.figure(figsize=(8, 5))
    sns.histplot(df[TARGET], bins=25, kde=True)
    plt.xlabel("Selling price (lakhs of rupees)")
    plt.title("Distribution of used-car selling prices")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "price_distribution.png", dpi=150)
    plt.savefig(OUTPUT_DIR / "price_distribution.svg")
    plt.close()

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    sns.scatterplot(data=df, x="Present_Price", y=TARGET, hue="Fuel_Type", ax=axes[0])
    axes[0].set_title("Present (showroom) price vs selling price")
    sns.scatterplot(data=df, x="Car_Age", y=TARGET, hue="Transmission", ax=axes[1])
    axes[1].set_title("Car age vs selling price")
    sns.scatterplot(data=df, x="Driven_kms", y=TARGET, hue="Fuel_Type", ax=axes[2])
    axes[2].set_title("Kilometres driven vs selling price")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "price_relationships.png", dpi=150)
    plt.savefig(OUTPUT_DIR / "price_relationships.svg")
    plt.close()


def main() -> None:
    df = load_and_engineer()
    explore(df)

    numeric_features = [
        "Year", "Car_Age", "Present_Price", "Driven_kms",
        "Log_Driven_kms", "Owner",
    ]
    categorical_features = [
        "Car_Name", "Fuel_Type", "Selling_type", "Transmission",
    ]
    X = df[numeric_features + categorical_features]
    y = df[TARGET]

    # Stratify by price band so both sets contain cheap and expensive
    # cars; a purely random split can put almost all expensive cars in
    # one set and give a misleading test score.
    price_band = pd.qcut(y, q=5, labels=False, duplicates="drop")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=price_band
    )
    print(f"\nTraining rows: {len(X_train)} | Test rows: {len(X_test)}")

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            ),
        ]
    )

    models = {
        "Ridge Regression": Ridge(alpha=10.0),
        "K-Nearest Neighbours": KNeighborsRegressor(n_neighbors=5),
        "Random Forest": RandomForestRegressor(
            n_estimators=400, random_state=RANDOM_STATE
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=400, random_state=RANDOM_STATE
        ),
        "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
    }

    cv_results = {}
    pipelines = {}
    for name, model in models.items():
        pipe = Pipeline([("preprocessor", preprocessor), ("model", model)])
        pipelines[name] = pipe
        scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring="r2")
        cv_results[name] = round(float(scores.mean()), 4)
        print(f"{name:22s} CV R2: {scores.mean():.4f} (+/- {scores.std():.4f})")

    best_name = max(cv_results, key=cv_results.get)
    best_model = pipelines[best_name]
    best_model.fit(X_train, y_train)
    y_pred = best_model.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    print(f"\nBest model: {best_name}")
    print(f"Test R2: {r2:.4f} | MAE: {mae:.3f} lakhs | RMSE: {rmse:.3f} lakhs")

    # Actual vs predicted chart.
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, s=55, alpha=0.8)
    limits = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    plt.plot(limits, limits, "r--", label="Perfect prediction")
    plt.xlabel("Actual selling price (lakhs)")
    plt.ylabel("Predicted selling price (lakhs)")
    plt.title(f"Actual vs predicted selling price - {best_name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "actual_vs_predicted.png", dpi=150)
    plt.savefig(OUTPUT_DIR / "actual_vs_predicted.svg")
    plt.close()

    # Permutation importance: which original features matter most?
    importance = permutation_importance(
        best_model, X_test, y_test, n_repeats=20, random_state=RANDOM_STATE
    )
    importance_series = pd.Series(
        importance.importances_mean, index=X.columns
    ).sort_values(ascending=False)
    print("\nFeature importance (permutation):")
    print(importance_series.round(3))

    plt.figure(figsize=(9, 6))
    importance_series.sort_values().plot(kind="barh")
    plt.xlabel("Drop in R2 when feature is shuffled")
    plt.title("Feature importance for car price prediction")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "feature_importance.png", dpi=150)
    plt.savefig(OUTPUT_DIR / "feature_importance.svg")
    plt.close()

    # Example prediction for one car.
    example = pd.DataFrame(
        [
            {
                "Year": 2016,
                "Car_Age": 2,
                "Present_Price": 8.50,
                "Driven_kms": 25000,
                "Log_Driven_kms": float(np.log1p(25000)),
                "Owner": 0,
                "Car_Name": "swift",
                "Fuel_Type": "Petrol",
                "Selling_type": "Dealer",
                "Transmission": "Manual",
            }
        ]
    )
    example_prediction = float(best_model.predict(example)[0])
    print(
        "\nExample: 2016 Swift, present price 8.50 lakhs, 25,000 km, "
        f"Petrol, Manual -> predicted selling price {example_prediction:.2f} lakhs"
    )

    predictions = df.loc[X_test.index, ["Car_Name", "Year", "Fuel_Type"]].copy()
    predictions["actual_selling_price_lakhs"] = y_test.values
    predictions["predicted_selling_price_lakhs"] = np.round(y_pred, 3)
    predictions["error_lakhs"] = (
        predictions["actual_selling_price_lakhs"]
        - predictions["predicted_selling_price_lakhs"]
    ).round(3)
    predictions.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)

    summary = {
        "task": "Car Price Prediction with Machine Learning",
        "dataset": "car data.csv (Kaggle dataset linked in the CodeAlpha task document)",
        "dataset_rows": int(len(df)),
        "target": "Selling_Price (lakhs of rupees)",
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "engineered_features": ["Car_Age", "Log_Driven_kms"],
        "cross_validation_r2": cv_results,
        "best_model": best_name,
        "test_r2": round(float(r2), 4),
        "test_mae_lakhs": round(float(mae), 3),
        "test_rmse_lakhs": round(float(rmse), 3),
        "feature_importance": {
            k: round(float(v), 4) for k, v in importance_series.items()
        },
        "example_prediction_lakhs": round(example_prediction, 3),
    }
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved charts and metrics to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
