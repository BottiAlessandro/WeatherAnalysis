import os

#Limit multithreading to reduce CPU/RAM spikes on small machines (e.g., 1 vCPU)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import warnings

import matplotlib
matplotlib.use("Agg")

from src.paths import get_paths
from src import data_loader
from src.natural_disasters import build_nat_dis1
from src import eda

from src import climate_regression
from src import storm_classification
from src import weather_regression
from src import arima_forecast


def main() -> int:
    warnings.filterwarnings("ignore")

    paths = get_paths()
    DATA_DIR = paths["raw"]

    PLOTS_DIR = paths["plots"]
    TABLES_DIR = paths["tables"]

    plots_eda = PLOTS_DIR / "eda"
    plots_reg = PLOTS_DIR / "regression"
    plots_cls = PLOTS_DIR / "classification"
    plots_weather = PLOTS_DIR / "weather"
    plots_arima = PLOTS_DIR / "arima"

    tables_reg = TABLES_DIR / "regression"
    tables_cls = TABLES_DIR / "classification"
    tables_weather = TABLES_DIR / "weather"
    tables_arima = TABLES_DIR / "arima"

    for d in [
        plots_eda, plots_reg, plots_cls, plots_weather, plots_arima,
        tables_reg, tables_cls, tables_weather, tables_arima
    ]:
        d.mkdir(parents=True, exist_ok=True)

    #Temperature anomalies (1850-2025)
    glob_temp_anomalies = data_loader.load_temperature_anomaly(DATA_DIR)
    eda.plot_temperature_anomalies(glob_temp_anomalies, plots_eda)

    #CO2 emissions (1750-2025)
    co2 = data_loader.load_annual_co2_world(DATA_DIR)
    eda.plot_co2_emissions(co2, plots_eda)

    #Natural disasters
    nat_dis = data_loader.load_natural_disasters(DATA_DIR)
    nat_dis_arima = nat_dis.copy(deep=True)

    #Monthly surface temperatures and precipitations
    sur_temp = data_loader.load_average_monthly_surface_temperature(DATA_DIR)
    prec = data_loader.load_average_precipitation_per_year(DATA_DIR)
    latlon = data_loader.load_latlon(DATA_DIR)

    nat_dis1 = build_nat_dis1(nat_dis, sur_temp, prec, latlon)

    #Plotting the number of disasters occured every year
    eda.plot_disasters_by_year(nat_dis1, plots_eda)

    #Plotting the number of disasters occured in each country (Top 60, 1961–2025)
    eda.plot_disasters_by_country(nat_dis1, plots_eda, top_n=60)

    #Plotting the disaster types and subtypes
    eda.plot_top_disaster_subtypes(nat_dis1, plots_eda, top_n=30)

    #Multivariate linear regression
    climate_regression.run(
        glob_temp_anomalies=glob_temp_anomalies,
        co2=co2,
        nat_dis1=nat_dis1,
        plots_dir=plots_reg,
        tables_dir=tables_reg,
    )

    #Classification task
    storm_classification.run(
        nat_dis1=nat_dis1,
        plots_dir=plots_cls,
        tables_dir=tables_cls,
        seed=45,
        step_deg=5,
    )

    weather_info = data_loader.load_global_weather_repository(DATA_DIR)
    isocode = data_loader.load_wikipedia_iso_country_codes(DATA_DIR)

    weather_regression.run(
        weather_info=weather_info,
        isocode=isocode,
        plots_dir=plots_weather,
        tables_dir=tables_weather,
    )

    #Forecasting task
    arima_forecast.run(
        nat_dis=nat_dis_arima,
        plots_dir=plots_arima,
        tables_dir=tables_arima,
        order=(4, 2, 0),
        train_size=85,
        future_years=26,
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())