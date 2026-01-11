from pathlib import Path
import pandas as pd


def load_temperature_anomaly(data_dir: Path) -> pd.DataFrame:
    return pd.read_csv(data_dir / "temperature-anomaly.csv")


def load_annual_co2_world(data_dir: Path) -> pd.DataFrame:
    return pd.read_csv(data_dir / "annual-co2-world.csv")


def load_average_monthly_surface_temperature(data_dir: Path) -> pd.DataFrame:
    return pd.read_csv(data_dir / "average-monthly-surface-temperature.csv")


def load_average_precipitation_per_year(data_dir: Path) -> pd.DataFrame:
    return pd.read_csv(data_dir / "average-precipitation-per-year.csv")


def load_latlon(data_dir: Path) -> pd.DataFrame:
    return pd.read_csv(data_dir / "LatLon.csv")


def load_natural_disasters(data_dir: Path) -> pd.DataFrame:
    return pd.read_excel(data_dir / "naturaldisasters.xlsx")


def load_global_weather_repository(data_dir: Path) -> pd.DataFrame:
    return pd.read_csv(data_dir / "GlobalWeatherRepository.csv")


def load_wikipedia_iso_country_codes(data_dir: Path) -> pd.DataFrame:
    return pd.read_csv(data_dir / "wikipedia-iso-country-codes.csv")