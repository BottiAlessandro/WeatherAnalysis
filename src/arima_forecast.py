import io
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import pmdarima as pm
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA


def _clean_arima_pngs(plots_dir: Path) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)
    for p in plots_dir.glob("arima*.png"):
        try:
            p.unlink()
        except OSError:
            pass


def _savefig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path)
    plt.close()


#Forecasting task
def run(
    nat_dis: pd.DataFrame,
    plots_dir: Path,
    tables_dir: Path,
    *,
    order: tuple[int, int, int] = (4, 2, 0),
    train_size: int = 85,
    future_years: int = 26,
    cutoff_year: int = 2025,
) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    _clean_arima_pngs(plots_dir)

    df = nat_dis.copy()

    #Remove unwanted subgroups
    if "Disaster Subgroup" in df.columns:
        df = df[~df["Disaster Subgroup"].isin(["Geophysical", "Biological", "Extra-terrestrial"])].copy()

    cols = ["DisNo.", "Disaster Type", "Disaster Subtype", "ISO", "Start Year", "Total Damage ('000 US$)"]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"nat_dis missing required columns: {missing}")

    data_arima = df[cols].dropna()
    data_arima = data_arima.loc[data_arima["Start Year"] < cutoff_year]

    somma = data_arima.groupby("Start Year")["Total Damage ('000 US$)"].sum()
    somma = np.log(somma).round(1)

    somma = somma.sort_index()
    try:
        somma.index = somma.index.astype(int)
    except Exception:
        pass

    result = adfuller(somma)
    (tables_dir / "adf_stat_and_pvalue.txt").write_text(
        f"ADF Statistic: {result[0]:f}\n" + f"p-value: {result[1]:f}\n",
        encoding="utf-8",
    )

    def test_stationarity(timeseries: pd.Series, *, fig_name: str, txt_name: str) -> None:
        rolmean = timeseries.rolling(10).mean()
        rolstd = timeseries.rolling(10).std()

        plt.figure(figsize=(10, 5))
        plt.plot(timeseries, color="blue", label="Original")
        plt.plot(rolmean, color="red", label="Rolling Mean")
        plt.plot(rolstd, color="black", label="Rolling Std")
        plt.legend(loc="best")
        plt.title("Rolling Mean & Standard Deviation")
        _savefig(plots_dir / fig_name)

        dftest = adfuller(timeseries, autolag="AIC")
        dfoutput = pd.Series(
            dftest[0:4],
            index=["Test Statistic", "p-value", "#Lags Used", "Number of Observations Used"],
        )
        for key, value in dftest[4].items():
            dfoutput[f"Critical Value ({key})"] = value

        (tables_dir / txt_name).write_text(
            "Results of Dickey-Fuller Test:\n" + dfoutput.to_string() + "\n",
            encoding="utf-8",
        )

    test_stationarity(somma, fig_name="arima_stationarity_somma.png", txt_name="dickey_fuller_somma.txt")

    #Making the time series stationary
    col = somma
    test_stationarity(col.diff().diff().dropna(), fig_name="arima_stationarity_diff.png", txt_name="dickey_fuller_diff.txt")

    #PACFs and ACFs
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharex=False)

    axes[0].plot(somma)
    axes[0].set_title("Serie")
    plot_acf(somma, lags=30, ax=axes[2])
    axes[2].set_title("ACF")
    plot_pacf(somma, lags=30, ax=axes[1], method="ywm")
    axes[1].set_title("PACF")

    plt.tight_layout()
    _savefig(plots_dir / "arima_acf_pacf_somma.png")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharex=False)

    #2nd Order Differencing (plot)
    axes[0].plot(somma.diff().diff())
    axes[0].set_title("2nd Order Differencing")

    diff2 = somma.diff().diff().dropna()
    plot_acf(diff2, lags=30, ax=axes[2])
    axes[2].set_title("ACF")
    plot_pacf(diff2, lags=30, ax=axes[1], method="ywm")
    axes[1].set_title("PACF")

    _savefig(plots_dir / "arima_acf_pacf_diff.png")

    #Autoarima
    buf = io.StringIO()
    with redirect_stdout(buf):
        model_auto = pm.auto_arima(
            col,
            start_p=1,
            start_q=1,
            test="adf",
            max_p=4,
            max_q=2,
            m=1,
            d=2,
            seasonal=False,
            start_P=0,
            D=0,
            trace=True,
            error_action="ignore",
            suppress_warnings=True,
            stepwise=True,
        )

    autoarima_report = buf.getvalue().rstrip() + "\n\n" + str(model_auto.summary()).rstrip() + "\n"
    (tables_dir / "autoarima_model_summary.txt").write_text(autoarima_report, encoding="utf-8")

    #ARIMA
    train = col.iloc[:train_size]
    test = col.iloc[train_size:]

    model = ARIMA(train, order=order)
    model_fit = model.fit()
    (tables_dir / "arima_model_summary.txt").write_text(model_fit.summary().as_text(), encoding="utf-8")

    #Predictions
    start = len(train)
    end = len(train) + len(test) - 1
    pred = model_fit.predict(start=start, end=end, typ="levels")
    (tables_dir / "arima_pred_mean.txt").write_text(
        pd.DataFrame({"predicted_mean": pred}).to_string(index=True) + "\n",
        encoding="utf-8",
    )

    #Plot residual errors
    residuals = pd.DataFrame(model_fit.resid)
    fig, ax = plt.subplots(1, 2)
    residuals.plot(title="Residuals", ax=ax[0])
    residuals.plot(kind="kde", title="Density", ax=ax[1])
    _savefig(plots_dir / "arima_residuals.png")

    forecast_results = model_fit.get_forecast(steps=len(test), alpha=0.01)

    fc = forecast_results.predicted_mean
    conf = forecast_results.conf_int()

    fc_series = pd.Series(fc.values, index=test.index)
    lower_series = pd.Series(conf.iloc[:, 0].values, index=test.index)
    upper_series = pd.Series(conf.iloc[:, 1].values, index=test.index)

    plt.figure(figsize=(12, 5), dpi=100)
    plt.plot(train, label="training")
    plt.plot(test, label="actual")
    plt.plot(fc_series, label="forecast")
    plt.fill_between(lower_series.index, lower_series, upper_series, color="k", alpha=0.15)
    plt.title("Forecast vs Actuals")
    plt.legend(loc="upper left", fontsize=8)
    plt.ylim(0, 30)
    _savefig(plots_dir / "arima_forecast_vs_actuals.png")

    #Accuracy metrics
    def forecast_accuracy(forecast: pd.Series, actual: np.ndarray) -> dict:
        mape = np.mean(np.abs(forecast - actual) / np.abs(actual))
        mae = np.mean(np.abs(forecast - actual))
        rmse = np.mean((forecast - actual) ** 2) ** 0.5
        corr = np.corrcoef(forecast.values, actual)[0, 1]
        return {"mape": mape, "mae": mae, "rmse": rmse, "corr": corr}

    metrics = forecast_accuracy(pred, test.values)
    (tables_dir / "arima_accuracy.txt").write_text(
        pd.DataFrame([metrics]).to_string(index=False) + "\n",
        encoding="utf-8",
    )

    #Forecasting new values
    model2 = ARIMA(col, order=order).fit()
    pred2 = model2.predict(start=len(col), end=len(col) + future_years - 1)

    index_of_pred2 = np.arange(col.index.max() + 1, col.index.max() + 1 + future_years)
    pred2_series = pd.Series(pred2.values, index=index_of_pred2)

    plt.plot(col)
    plt.plot(pred2_series, color="darkgreen")
    plt.title("Original dataset and forecasted values", fontsize=15)
    plt.xlabel("Year", fontsize=15)
    plt.ylabel("Logarithm of the costs (,000 $)", fontsize=10)
    _savefig(plots_dir / "arima_future_forecast.png")