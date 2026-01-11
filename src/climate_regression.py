from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import linear_model


def run(
    glob_temp_anomalies: pd.DataFrame,
    co2: pd.DataFrame,
    nat_dis1: pd.DataFrame,
    plots_dir: Path,
    tables_dir: Path,
) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    glob_temp_anomalies1 = glob_temp_anomalies[glob_temp_anomalies["Entity"] == "World"]
    co21 = co2[co2["Entity"] == "World"]

    temp_col = "Global average temperature anomaly relative to 1861-1890"
    co2_col_candidates = ["Annual CO₂ emissions", "Annual CO2 emissions", "Annual CO2 Emissions"]
    co2_col = next((c for c in co2_col_candidates if c in co21.columns), None)
    if co2_col is None:
        raise KeyError(f"CO2 column not found. Available columns: {list(co21.columns)}")

    #Multivariate linear regression
    x_reg = pd.merge(
        glob_temp_anomalies1[["Year", temp_col]],
        co21[co21["Year"] > 1939],
        on="Year"
    )
    x_reg = x_reg[[temp_col, co2_col]]
    y_reg = nat_dis1[nat_dis1["Start Year"] < 2026].groupby("Start Year")["DisNo."].count()
    y = y_reg

    regr = linear_model.LinearRegression()
    regr.fit(x_reg, y_reg)

    r_squared = regr.score(x_reg, y_reg)
    adjusted_r_squared = 1 - (1 - r_squared) * (len(y) - 1) / (len(y_reg) - x_reg.shape[1] - 1)

    (tables_dir / "multivar_lr_metrics.txt").write_text(
        "\n".join([
            "multivar_linear_regression_metrics",
            f"coef={np.array2string(regr.coef_)}",
            f"intercept={float(regr.intercept_)}",
            f"r2={float(r_squared)}",
            f"adj_r2={float(adjusted_r_squared)}",
        ]) + "\n",
        encoding="utf-8",
    )

    #Plotting the hyperplane
    fig = plt.figure(figsize=(20, 12))
    ax = fig.add_subplot(111, projection="3d")

    #Plot the data points
    for i in range(0, len(y)):
        ax.scatter(
            x_reg.iloc[i, 0],
            x_reg.iloc[i, 1],
            y_reg.iloc[i],
            color="blue",
            marker="x"
        )

    #Plot the hyperplane
    #Calculate appropriate step sizes for X0 (T) and X1 (CO2) based on their ranges
    x_reg_T_min, x_reg_T_max = x_reg.iloc[:, 0].min(), x_reg.iloc[:, 0].max()
    x_reg_CO2_min, x_reg_CO2_max = x_reg.iloc[:, 1].min(), x_reg.iloc[:, 1].max()

    X0_step = (x_reg_T_max - x_reg_T_min) / 50
    X1_step = (x_reg_CO2_max - x_reg_CO2_min) / 50

    X0 = np.arange(x_reg_T_min, x_reg_T_max + X0_step, X0_step)
    X1 = np.arange(x_reg_CO2_min, x_reg_CO2_max + X1_step, X1_step)
    X0, X1 = np.meshgrid(X0, X1)

    Z = X0.copy()
    n = X0.shape[0]
    m = X0.shape[1]
    for i in range(0, n):
        for j in range(0, m):
            Z[i, j] = regr.predict([[X0[i, j], X1[i, j]]])[0]

    #Plot the hyperplane after computing all Z values
    ax.plot_surface(
        X0, X1, Z,
        color="red",
        linewidth=0,
        antialiased=False,
        alpha=0.5
    )

    #Update axis labels to reflect the data
    ax.set_xlabel("Temperature anomaly")
    ax.set_ylabel("CO2 Emissions")
    ax.set_zlabel("Number of Disasters")

    plt.tight_layout()
    plt.savefig(plots_dir / "multivar_lr_hyperplane.png", dpi=150, bbox_inches="tight")
    plt.close(fig)