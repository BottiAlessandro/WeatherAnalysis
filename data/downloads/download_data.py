from pathlib import Path
import shutil

import pandas as pd


def find_project_root(marker=("data", "downloads")) -> Path:
    here = Path(__file__).resolve()
    for p in (here.parent, *here.parents):
        if (p / marker[0] / marker[1]).is_dir():
            return p
    raise FileNotFoundError(f"Cannot find '{marker[0]}/{marker[1]}' starting from: {here}")


def download_owid_csv(url: str, out_path: Path) -> None:
    df = pd.read_csv(
        url,
        storage_options={"User-Agent": "Capstone data fetch/1.0"},
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)


def pick_best_csv(files: list[Path], keywords: list[str]) -> Path:
    if not files:
        raise FileNotFoundError("No CSV files found in the downloaded dataset folder.")

    def score(p: Path) -> tuple[int, int]:
        name = p.name.lower()
        kw_score = sum(1 for k in keywords if k in name)
        size = p.stat().st_size
        return (kw_score, size)

    return sorted(files, key=score, reverse=True)[0]


def download_kaggle_csv(dataset_id: str, out_path: Path, keywords: list[str]) -> None:
    try:
        import kagglehub
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(
            "Kaggle download requires the 'capstone' conda environment.\n"
            "Make sure you created it and activated it:\n"
            "  conda env create -f environment.yml\n"
            "  conda activate capstone\n"
            "Then run this script again.\n"
        ) from e

    src_dir = Path(kagglehub.dataset_download(dataset_id))
    csv_files = sorted(src_dir.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found for Kaggle dataset: {dataset_id}")

    chosen = pick_best_csv(csv_files, keywords=keywords)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(chosen, out_path)


def main() -> int:
    root = find_project_root()
    downloads_dir = root / "data" / "downloads"
    downloads_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Project root: {root}")
    print(f"[INFO] Output folder: {downloads_dir}")

    download_owid_csv(
        "https://ourworldindata.org/grapher/annual-co2-emissions-per-country.csv?v=1&csvType=filtered&useColumnShortNames=false&country=~OWID_WRL&overlay=download-data",
        downloads_dir / "annual-co2-world.csv",
    )
    print("[OK] annual-co2-world.csv")

    download_owid_csv(
        "https://ourworldindata.org/grapher/average-precipitation-per-year.csv?v=1&csvType=full&useColumnShortNames=false",
        downloads_dir / "average-precipitation-per-year.csv",
    )
    print("[OK] average-precipitation-per-year.csv")

    download_owid_csv(
        "https://ourworldindata.org/grapher/temperature-anomaly.csv?v=1&csvType=full&useColumnShortNames=false",
        downloads_dir / "temperature-anomaly.csv",
    )
    print("[OK] temperature-anomaly.csv")

    download_owid_csv(
        "https://ourworldindata.org/grapher/average-monthly-surface-temperature.csv?v=1&csvType=full&useColumnShortNames=false",
        downloads_dir / "average-monthly-surface-temperature.csv",
    )
    print("[OK] average-monthly-surface-temperature.csv")

    download_kaggle_csv(
        dataset_id="nelgiriyewithana/global-weather-repository",
        out_path=downloads_dir / "GlobalWeatherRepository.csv",
        keywords=["globalweatherrepository", "global", "weather", "repository"],
    )
    print("[OK] GlobalWeatherRepository.csv")

    download_kaggle_csv(
        dataset_id="juanumusic/countries-iso-codes",
        out_path=downloads_dir / "wikipedia-iso-country-codes.csv",
        keywords=["wikipedia", "iso", "country", "code", "alpha"],
    )
    print("[OK] wikipedia-iso-country-codes.csv")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#Creating LatLon.csv file

'''dataISO = data1[['ISO']].drop_duplicates(subset = 'ISO')
dataISO[dataISO.isna().any(axis=1)]

geolocator = Nominatim(user_agent="geoapp")

def get_coords(iso_code):
    try:
        location = geolocator.geocode(iso_code)
        if location:
            return pd.Series([location.latitude, location.longitude])
        else: # Added else block to explicitly return Series when location is None
            return pd.Series([None, None])
    except:
        return pd.Series([None, None])

dataISO[["lat", "lon"]] = dataISO["ISO"].apply(get_coords)

dataISO.to_csv('LatLon.csv')'''

# Creating natural disasternaturaldisasters.xlsx file

'''Go to https://public.emdat.be/, create an account, access data, 
select Classification Natural, and download the Excel file from 1900 to present.'''
