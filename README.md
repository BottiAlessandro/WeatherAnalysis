# **Weather Analysis**

This repository contains my capstone project, **Weather Analysis**, which combines **regression, classification, and forecasting** to explore climate signals and their relationship with natural disasters, producing reproducible plots and tables.

---

## **Repository Structure**

```text
WeatherAnalysis/
├── data/
│   ├── raw/                       # Main data used by the project (fixed versions for reproducibility)
│   │   ├── annual-co2-world.csv
│   │   ├── average-monthly-surface-temperature.csv
│   │   ├── average-precipitation-per-year.csv
│   │   ├── temperature-anomaly.csv
│   │   ├── GlobalWeatherRepository.csv
│   │   ├── wikipedia-iso-country-codes.csv
│   │   ├── LatLon.csv
│   │   └── naturaldisasters.xlsx
│   └── downloads/                 # Optional: download script (may produce updated datasets)
│       ├── download_data.py
│       └── .gitkeep
├── results/
│   ├── plots/                     # Generated figures (created after running the project)
│   ├── tables/                    # Generated .txt outputs (created after running the project)
│   └── .gitkeep
├── src/
│   ├── __init__.py
    ├── arima_forecast.py
│   ├── climate_regression.py
│   ├── data_loader.py
│   ├── eda.py
│   ├── natural_disasters.py
│   ├── paths.py
│   ├── storm_classification.py
│   └── weather_regression.py
├── main.py                        # Main pipeline runner (generates plots/tables)
├── environment.yml                # Conda environment (capstone)
├── PROPOSAL.md                    # Project proposal
├── .gitignore
└── README.md

# **Weather Analysis**

This repository contains my capstone project, **Weather Analysis**, which combines **regression, classification, and forecasting** to explore climate signals and their relationship with natural disasters, producing reproducible plots and tables.

---

## **Repository Structure**

```text
WeatherAnalysis/
├── data/
│   ├── raw/                       # Main data used by the project (fixed versions for reproducibility)
│   │   ├── annual-co2-world.csv
│   │   ├── average-monthly-surface-temperature.csv
│   │   ├── average-precipitation-per-year.csv
│   │   ├── temperature-anomaly.csv
│   │   ├── GlobalWeatherRepository.csv
│   │   ├── wikipedia-iso-country-codes.csv
│   │   ├── LatLon.csv
│   │   └── naturaldisasters.xlsx
│   └── downloads/                 # Optional: download script (may produce updated datasets)
│       ├── download_data.py
│       └── .gitkeep
├── results/
│   ├── plots/                     # Generated figures (created after running the project)
│   ├── tables/                    # Generated .txt outputs (created after running the project)
│   └── .gitkeep
├── src/
│   ├── arima_forecast.py
│   ├── climate_regression.py
│   ├── data_loader.py
│   ├── eda.py
│   ├── natural_disasters.py
│   ├── paths.py
│   ├── storm_classification.py
│   └── weather_regression.py
├── main.py                        # Main pipeline runner (generates plots/tables)
├── environment.yml                # Conda environment (capstone)
├── proposal.md                    # Project proposal
├── .gitignore
└── README.md

Installation Instructions

1) Clone the repository
git clone <YOUR_REPO_URL>
cd WeatherAnalysis

2) Create the Conda environment
conda env create -f environment.yml
conda activate capstone

How to Reproduce Results

Option A: Run main.py

This runs the full project pipeline using the datasets in data/raw (this choice is intentional for reproducibility, because public datasets can change over time, which may break compatibility with the code) and generates outputs in results/plots and results/tables.

conda activate capstone
python main.py

Some datasets can be downloaded again using: data/downloads/download_data.py .
This downloads the datasets that have a direct API/source and saves them into: data/downloads

Downloaded files may differ from the versions in data/raw (e.g., column names like Year vs year, updated values, or format changes). For this reason: main.py and the notebook are configured to use data/raw ; main.py and the notebook are configured to use data/raw.

Option A: Run the Notebook

Before running the Notebook, make sure you activate the appropriate kernel Python (capstone). Then run the cells you need.

Notes on Reproducibility
This project aims to produce consistent outputs across runs.

Some ML algorithms can involve randomness; the project uses a stable splitting strategy and fixed settings where relevant.

If you download updated datasets into data/downloads, results may differ and compatibility is not guaranteed without minor adjustments.



Quick Start
conda env create -f environment.yml
conda activate capstone
python main.py

Author 
Botti Alessandro 
