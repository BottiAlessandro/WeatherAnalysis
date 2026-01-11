from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def savefig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


#Temperature anomalies (1850-2025)
def plot_temperature_anomalies(glob_temp_anomalies: pd.DataFrame, plots_dir: Path) -> None:
    glob_temp_anomalies1 = glob_temp_anomalies[glob_temp_anomalies["Entity"] == "World"]

    x_gt = glob_temp_anomalies1["Year"]
    y_gt = glob_temp_anomalies1["Global average temperature anomaly relative to 1861-1890"]

    plt.figure(figsize=(15, 7))
    plt.plot(x_gt, y_gt)
    plt.title("Temperature anomalies (1850-2025)", fontsize=18)
    plt.xlabel("Year", fontsize=15)
    plt.ylabel("Temperature anomalies (°C)", fontsize=15)
    savefig(plots_dir / "temperature_anomalies.png")


#CO2 emissions (1750-2025)
def plot_co2_emissions(co2: pd.DataFrame, plots_dir: Path) -> None:
    co21 = co2[co2["Entity"] == "World"]

    co2_col_candidates = ["Annual CO₂ emissions", "Annual CO2 emissions", "Annual CO2 Emissions"]
    co2_col = next((c for c in co2_col_candidates if c in co21.columns), None)
    if co2_col is None:
        raise KeyError(f"CO2 column not found. Available columns: {list(co21.columns)}")

    x_co = co21["Year"]
    y_co = co21[co2_col]

    plt.figure(figsize=(15, 7))
    plt.plot(x_co, y_co)
    plt.title("CO₂ Emissions (1750-2025)", fontsize=18)
    plt.xlabel("Year", fontsize=15)
    plt.ylabel("Tons of CO₂", fontsize=15)
    savefig(plots_dir / "co2_emissions.png")


#Plotting the number of disasters occured every year
def plot_disasters_by_year(nat_dis1: pd.DataFrame, plots_dir: Path) -> None:
    y = nat_dis1[nat_dis1["Start Year"] < 2026].groupby("Start Year")["DisNo."].count()
    yx = y.index
    yy = y

    plt.figure(figsize=(15, 7))
    plt.plot(yx, yy)
    plt.title("Disasters by Year", fontsize=18)
    plt.xlabel("Year", fontsize=15)
    plt.ylabel("Number of Disasters", fontsize=15)
    savefig(plots_dir / "disasters_by_year.png")


#Plotting the number of disasters occured in each country (Top 60, 1961–2025)
def plot_disasters_by_country(nat_dis1: pd.DataFrame, plots_dir: Path, top_n: int = 60) -> None:
    z = (
        nat_dis1.groupby("ISO")["DisNo."]
        .count()
        .sort_values(ascending=False)
        .head(top_n)
    )

    plt.figure(figsize=(28, 10), dpi=150)
    plt.bar(z.index, z.values)
    plt.title("Natural disasters occurred in each country (Top 60, 1961–2025)")
    plt.xlabel("Country (ISO)")
    plt.ylabel("Number of disasters")
    plt.xticks(rotation=90, fontsize=8)
    plt.tight_layout()
    savefig(plots_dir / f"disasters_by_country_top{top_n}.png")


#Plotting the disaster types and subtypes
def plot_top_disaster_subtypes(nat_dis1: pd.DataFrame, plots_dir: Path, top_n: int = 30) -> None:
    counts = nat_dis1["Disaster Subtype"].value_counts().head(top_n)

    plt.figure(figsize=(14, 8), dpi=150)
    plt.barh(counts.index[::-1], counts.values[::-1])
    plt.title(f"Top {top_n} disaster subtypes (count)")
    plt.xlabel("Count")
    plt.tight_layout()
    savefig(plots_dir / f"disaster_subtypes_top{top_n}.png")