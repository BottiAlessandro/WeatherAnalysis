from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor


def _savefig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def run(weather_info: pd.DataFrame, isocode: pd.DataFrame, plots_dir: Path, tables_dir: Path) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    isocode = isocode.rename(columns={"English short name lower case": "country"})
    isocode = isocode.rename(columns={"Alpha-3 code": "ISO"})

    weather_info1 = weather_info[
        [
            "country",
            "last_updated",
            "temperature_celsius",
            "condition_text",
            "wind_kph",
            "pressure_mb",
            "precip_mm",
            "humidity",
            "cloud",
        ]
    ]

    weather_info1 = weather_info1.merge(isocode[["country", "ISO"]], on="country", how="left").dropna()
    weather_info1 = weather_info1.drop(columns=["country"])
    weather_info1["last_updated"] = pd.to_datetime(weather_info1["last_updated"])
    weather_info1["Start Year"] = weather_info1["last_updated"].dt.year
    weather_info1["Start Month"] = weather_info1["last_updated"].dt.month

    #Temperature regression

    #1)Uploading data
    df = weather_info1

    #Expected columns
    TARGET = "temperature_celsius"
    TIME_COL = "last_updated"

    CATEGORICAL_COLS = []
    for c in [
        "ISO",
        "condition_text",
        "season",
        "temp_lag_1",
        "temp_lag_6",
        "temp_lag_12",
        "temp_lag_24",
        "temp_lag_48",
        "temp_rolling_mean_24",
        "temp_rolling_std_24",
    ]:
        if c in df.columns:
            CATEGORICAL_COLS.append(c)

    #2)Time feature engineering
    df = df.copy()
    df[TIME_COL] = pd.to_datetime(df[TIME_COL], errors="coerce")

    #Removing invalid timestamps
    df = df.dropna(subset=[TIME_COL])
    df["hour"] = df[TIME_COL].dt.hour
    df["dayofweek"] = df[TIME_COL].dt.dayofweek
    df["month"] = df[TIME_COL].dt.month
    #Sort before creating lag features
    df = df.sort_values(TIME_COL)

    #Lag features for target variable
    lags = [1, 6, 12, 24, 48]
    for lag in lags:
        df[f"temp_lag_{lag}"] = df[TARGET].shift(lag)

    #Rolling statistics
    df["temp_rolling_mean_24"] = df[TARGET].rolling(window=24, min_periods=1).mean()
    df["temp_rolling_std_24"] = df[TARGET].rolling(window=24, min_periods=1).std()

    #Seasonal indicators
    df["season"] = ((df["month"] % 12 + 3) // 3).astype(int)

    #3)X and Y
    y = df[TARGET].astype(float)

    drop_cols = [TARGET, TIME_COL]
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])

    cat_cols = [c for c in CATEGORICAL_COLS if c in X.columns]
    num_cols = [c for c in X.columns if c not in cat_cols]

    #4)Time split (train = past, test = future)
    df_sorted = df.sort_values(TIME_COL)
    cut = int(len(df_sorted) * 0.8)

    train_idx = df_sorted.index[:cut]
    test_idx = df_sorted.index[cut:]

    X_train, y_train = X.loc[train_idx], y.loc[train_idx]
    X_test, y_test = X.loc[test_idx], y.loc[test_idx]

    time_test = df.loc[test_idx, TIME_COL].sort_values()

    #5)Pipeline
    preprocess = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), num_cols),
            ("cat", Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]), cat_cols),
        ],
        remainder="drop",
    )

    model = HistGradientBoostingRegressor(
        loss="squared_error",
        quantile=None,
        learning_rate=0.1,
        max_iter=100,
        max_leaf_nodes=31,
        max_depth=None,
        min_samples_leaf=20,
        l2_regularization=0.0,
        max_features=1.0,
        max_bins=255,
        categorical_features="from_dtype",
        monotonic_cst=None,
        interaction_cst=None,
        warm_start=False,
        early_stopping="auto",
        scoring="loss",
        validation_fraction=0.1,
        n_iter_no_change=10,
        tol=1e-07,
        verbose=0,
        random_state=42,
    )

    model1 = RandomForestRegressor(
        n_estimators=100,
        criterion="squared_error",
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        min_weight_fraction_leaf=0.0,
        max_features=1.0,
        max_leaf_nodes=None,
        min_impurity_decrease=0.0,
        bootstrap=True,
        oob_score=False,
        n_jobs=None,
        random_state=42,
        verbose=0,
        warm_start=False,
        ccp_alpha=0.0,
        max_samples=None,
        monotonic_cst=None,
    )

    pipe = Pipeline(steps=[
        ("preprocess", preprocess),
        ("model", model),
    ])

    pipe1 = Pipeline(steps=[
        ("preprocess", preprocess),
        ("model", model1),
    ])

    rows = []

    #6a)HGB
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)

    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    r2 = r2_score(y_test, pred)

    rows.append({"model": "hgb", "mae": float(mae), "rmse": float(rmse), "r2": float(r2)})

    residuals = y_test.values - pred

    #7a)Scatter plot
    plt.figure(figsize=(7, 6))
    plt.scatter(y_test, pred, alpha=0.6)
    min_v = min(y_test.min(), pred.min())
    max_v = max(y_test.max(), pred.max())
    plt.plot([min_v, max_v], [min_v, max_v])
    plt.title("Temperature: Real vs Predicted (HGB)")
    plt.xlabel("Real (°C)")
    plt.ylabel("Predicted (°C)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    _savefig(plots_dir / "weather_scatter_hgb.png")

    #8a)Residuals
    plt.figure(figsize=(7, 4))
    plt.hist(residuals, bins=30)
    plt.title("Residuals (HGB)")
    plt.xlabel("Error (°C)")
    plt.ylabel("Frequency")
    plt.grid(True, alpha=0.3)
    plt.xlim(-25, 15)
    plt.ylim(0, 4000)
    plt.tight_layout()
    _savefig(plots_dir / "weather_residuals_hgb.png")

    #9a)Time series
    WINDOW = min(300, len(test_idx))

    tmp = pd.DataFrame({
        "time": df.loc[test_idx, TIME_COL],
        "y_true": y_test.values,
        "y_pred": pred,
    }).sort_values("time").tail(WINDOW)

    plt.figure(figsize=(10, 4))
    plt.plot(tmp["time"], tmp["y_true"], label="Real")
    plt.plot(tmp["time"], tmp["y_pred"], label="Predicted")
    plt.title(f"Temperature (last {WINDOW} observation of the test set)(HGB)")
    plt.xlabel("Time")
    plt.ylabel("Temperature (°C)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    _savefig(plots_dir / "weather_timeseries_hgb.png")

    #6b)RF
    pipe1.fit(X_train, y_train)
    pred1 = pipe1.predict(X_test)

    mae = mean_absolute_error(y_test, pred1)
    rmse = np.sqrt(mean_squared_error(y_test, pred1))
    r2 = r2_score(y_test, pred1)

    rows.append({"model": "rf", "mae": float(mae), "rmse": float(rmse), "r2": float(r2)})

    residuals1 = y_test.values - pred1

    #7b)Scatter plot
    plt.figure(figsize=(7, 6))
    plt.scatter(y_test, pred1, alpha=0.6)
    min_v = min(y_test.min(), pred1.min())
    max_v = max(y_test.max(), pred1.max())
    plt.plot([min_v, max_v], [min_v, max_v])
    plt.title("Temperature: Real vs Predicted (RF)")
    plt.xlabel("Real (°C)")
    plt.ylabel("Predicted (°C)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    _savefig(plots_dir / "weather_scatter_rf.png")

    #8b)Residuals
    plt.figure(figsize=(7, 4))
    plt.hist(residuals1, bins=30)
    plt.title("Residuals (RF)")
    plt.xlabel("Error (°C)")
    plt.ylabel("Frequency")
    plt.grid(True, alpha=0.3)
    plt.xlim(-25, 15)
    plt.ylim(0, 4000)
    plt.tight_layout()
    _savefig(plots_dir / "weather_residuals_rf.png")

    #9b)Time series
    WINDOW = min(300, len(test_idx))

    tmp = pd.DataFrame({
        "time": df.loc[test_idx, TIME_COL],
        "y_true": y_test.values,
        "y_pred": pred1,
    }).sort_values("time").tail(WINDOW)

    plt.figure(figsize=(10, 4))
    plt.plot(tmp["time"], tmp["y_true"], label="Real")
    plt.plot(tmp["time"], tmp["y_pred"], label="Predicted")
    plt.title(f"Temperature (last {WINDOW} observation of the test set)(RF)")
    plt.xlabel("Time")
    plt.ylabel("Temperature (°C)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    _savefig(plots_dir / "weather_timeseries_rf.png")

    df_metrics = pd.DataFrame(rows)
    (tables_dir / "weather_metrics.txt").write_text(
        df_metrics.to_string(index=False) + "\n",
        encoding="utf-8",
    )