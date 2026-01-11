from pathlib import Path
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn import svm


def _savefig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def _safe_name(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", name).strip("_").lower()


#Classification task
def run(
    nat_dis1: pd.DataFrame,
    plots_dir: Path,
    tables_dir: Path,
    seed: int = 45,
    step_deg: int = 5,
) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    #Storm dataset
    data_storm = nat_dis1.loc[nat_dis1["Disaster Subtype"].isin([
        "Blizzard/Winter storm",
        "Cold wave",
        "Extra-tropical storm",
        "Heat wave",
        "Storm (General)",
        "Tornado",
        "Tropical cyclone",
        "Severe weather",
        "Severe winter conditions",
    ])].copy()

    data_storm = data_storm.rename(columns={"Average surface temperature": "temp"})
    data_storm = data_storm.rename(columns={"Annual precipitation": "prec"})

    #Accounting for the specular seasons in the southern hemisphere
    def add_season_features(df, month_col="Start Month", lat_col="lat", hemisphere_aware=True):
        out = df.copy()
        m = out[month_col].astype(int)

        if hemisphere_aware and lat_col in out.columns:
            south = out[lat_col].astype(float) < 0
            m = m.where(~south, ((m + 6 - 1) % 12) + 1)

        season = ((m % 12) // 3) + 1
        out["season_1to4"] = season.astype(int)
        return out

    #Converting latitude and longitude into a grid
    def add_grid_id(df, lat_col="lat", lon_col="lon", step_deg=5):
        out = df.copy()
        lat = out[lat_col].astype(float)
        lon = out[lon_col].astype(float)

        lon = ((lon + 180) % 360) - 180

        n_lat = int(180 / step_deg)
        n_lon = int(360 / step_deg)

        lat_idx = np.floor((lat + 90) / step_deg).clip(0, n_lat - 1).astype(int)
        lon_idx = np.floor((lon + 180) / step_deg).clip(0, n_lon - 1).astype(int)

        out["lat_idx"] = lat_idx
        out["lon_idx"] = lon_idx
        out["grid_id"] = (lat_idx * n_lon + lon_idx).astype(int)
        return out

    data_storm = add_season_features(data_storm, month_col="Start Month", lat_col="lat", hemisphere_aware=True)
    data_storm = add_grid_id(data_storm, lat_col="lat", lon_col="lon", step_deg=step_deg)

    #Creating new disaster maps
    GROUP_MAP1 = {
        "Severe weather": "Severe Storm",
        "Storm (General)": "Severe Storm",
        "Tornado": "Severe Storm",
    }
    GROUP_MAP2 = {
        "Blizzard/Winter storm": "Severe Winter",
        "Cold wave": "Severe Winter",
        "Severe winter conditions": "Severe Winter",
    }

    data_storm["Disaster Subtype"] = data_storm["Disaster Subtype"].replace(GROUP_MAP1)
    data_storm["Disaster Subtype"] = data_storm["Disaster Subtype"].replace(GROUP_MAP2)

    data_storm = data_storm.dropna(subset=[
        "temp", "monthly_precip_est", "durata", "season_1to4", "grid_id",
        "Disaster Subtype", "ISO", "Subregion"
    ]).copy()

    #Computing class distributions
    distribuzione = data_storm["Disaster Subtype"].value_counts(normalize=True) * 100
    df_dist = distribuzione.rename("pct").reset_index().rename(columns={"index": "Disaster Subtype"})
    (tables_dir / "storm_class_distribution.txt").write_text(df_dist.to_string(index=False) + "\n", encoding="utf-8")

    #Classes weights
    classi = data_storm["Disaster Subtype"].unique()
    pesi_classi = {}
    for classe in classi:
        peso = 1 / (len(data_storm[data_storm["Disaster Subtype"] == classe]) / len(data_storm))
        pesi_classi[classe] = round(float(peso), 2)

    df_weights = pd.DataFrame(
        [{"Disaster Subtype": k, "weight": v} for k, v in pesi_classi.items()]
    ).sort_values("Disaster Subtype")
    (tables_dir / "storm_class_weights.txt").write_text(df_weights.to_string(index=False) + "\n", encoding="utf-8")

    means = data_storm.groupby("Disaster Subtype")[["temp", "monthly_precip_est", "durata"]].mean()

    #Mean surface temperature histogram
    plt.figure()
    plt.bar(means.index, means["temp"])
    plt.title("Mean monthly temperature per class")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    _savefig(plots_dir / "storm_mean_temperature_per_class.png")

    #Mean monthly precipitation histogram
    plt.figure()
    plt.bar(means.index, means["monthly_precip_est"])
    plt.title("Mean monthly precipitation per class")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    _savefig(plots_dir / "storm_mean_precipitation_per_class.png")

    #Mean duration histogram
    plt.figure()
    plt.bar(means.index, means["durata"])
    plt.title("Mean duration per class")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    _savefig(plots_dir / "storm_mean_duration_per_class.png")

    #Median month of occurrence histogram
    medians = data_storm.groupby("Disaster Subtype")["season_1to4"].median()
    plt.figure()
    plt.bar(medians.index, medians.values)
    plt.title("Monthly occurrence median per class")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    _savefig(plots_dir / "storm_median_occurrence_per_class.png")

    #PCA
    X = data_storm[["temp", "monthly_precip_est", "durata", "season_1to4", "grid_id"]]
    y = data_storm["Disaster Subtype"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA(n_components=3)
    X_pca = pca.fit_transform(X_scaled)

    (tables_dir / "storm_pca_explained_variance.txt").write_text(
        "Variance explained by PC1 and PC2:\n"
        + str(pca.explained_variance_ratio_) + "\n"
        + "Total variance: " + str(float(np.sum(pca.explained_variance_ratio_))) + "\n",
        encoding="utf-8",
    )

    data_storm = data_storm.copy()
    data_storm["PC1"] = X_pca[:, 0]
    data_storm["PC2"] = X_pca[:, 1]

    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        data=data_storm,
        x="PC1", y="PC2",
        hue="Disaster Subtype",
        palette="Set1",
        alpha=0.8,
    )
    plt.title("PCA")
    plt.grid(True)
    plt.legend(title="Disaster class", fontsize=8)
    plt.tight_layout()
    _savefig(plots_dir / "storm_pca.png")

    #Train/test split
    def seleziona_test_set(df, seed=45):
        np.random.seed(seed)
        regioni = df["Subregion"].unique()
        paesi_test = []
        warning_regioni = []

        for regione in regioni:
            paesi = df[df["Subregion"] == regione]["ISO"].unique()
            if len(paesi) > 1:
                scelta = np.random.choice(paesi, size=1, replace=False)[0]
                paesi_test.append(scelta)
            else:
                warning_regioni.append(regione)

        return paesi_test, warning_regioni

    paesi_test, warning_regioni = seleziona_test_set(data_storm, seed=seed)

    train_set = data_storm[~data_storm["ISO"].isin(paesi_test)]
    test_set = data_storm[data_storm["ISO"].isin(paesi_test)]

    assert len(set(train_set["ISO"]) & set(test_set["ISO"])) == 0, "Error: overlapping countries!"

    train_dist = train_set["Subregion"].value_counts(normalize=True)
    test_dist = test_set["Subregion"].value_counts(normalize=True)

    lines = []
    for r in warning_regioni:
        lines.append(f"Warning: {r} has only 1 country — excluded from the test set")

    lines.append("\n" + "=" * 40)
    lines.append("Training set distribution:")
    lines.append(train_dist.to_string())

    lines.append("\nTest set distribution:")
    lines.append(test_dist.to_string())

    (tables_dir / "storm_train_test_subregion_distribution.txt").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    #Models/training
    def prepara_dati(train, test):
        X_train = train[["temp", "monthly_precip_est", "durata", "season_1to4", "grid_id"]]
        y_train = train["Disaster Subtype"]

        X_test = test[["temp", "monthly_precip_est", "durata", "season_1to4", "grid_id"]]
        y_test = test["Disaster Subtype"]

        le = LabelEncoder()
        y_train = le.fit_transform(y_train)
        y_test = le.transform(y_test)

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        return X_train, X_test, y_train, y_test, le

    X_train, X_test, y_train, y_test, label_encoder = prepara_dati(train_set, test_set)

    class_weight_num = {
        int(label_encoder.transform([k])[0]): float(v)
        for k, v in pesi_classi.items()
        if k in label_encoder.classes_
    }

    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            class_weight=class_weight_num,
            max_depth=10,
            random_state=42
        ),
        "Multivariate Logistic Regression": LogisticRegression(
            penalty="elasticnet",
            max_iter=5000,
            class_weight=class_weight_num,
            solver="saga",
            l1_ratio=0.5
        ),
        "Neural Network": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            max_iter=5000,
            early_stopping=True,
            alpha=0.001
        ),
        "Support Vector Machine": svm.SVC(
            kernel="poly",
            degree=3,
            C=1,
            class_weight=class_weight_num,
            max_iter=-1,
            decision_function_shape="ovo"
        )
    }

    results = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        unique_test_labels = np.unique(y_test)
        target_names_for_report = label_encoder.inverse_transform(unique_test_labels)

        report = classification_report(
            y_test,
            y_pred,
            labels=unique_test_labels,
            target_names=target_names_for_report,
            zero_division=0
        )

        results[name] = {
            "model": model,
            "report": report,
            "classes": label_encoder.classes_
        }

        (tables_dir / f"storm_report_{_safe_name(name)}.txt").write_text(report + "\n", encoding="utf-8")

    #Performance analysis
    class_performance = []
    for model_name, res in results.items():
        report_lines = res["report"].split("\n")[2:-3]
        for line in report_lines:
            if line.strip():
                parts = line.split()
                if len(parts) >= 5:
                    precision = float(parts[-4])
                    recall = float(parts[-3])
                    f1 = float(parts[-2])
                    class_name = " ".join(parts[:-4])

                    class_performance.append({
                        "Model": model_name,
                        "Class": class_name,
                        "F1": f1,
                        "Precision": precision,
                        "Recall": recall
                    })

    df_perf = pd.DataFrame(class_performance)

    plt.figure(figsize=(12, 8))
    for model in df_perf["Model"].unique():
        model_df = df_perf[df_perf["Model"] == model]
        plt.plot(model_df["Class"], model_df["F1"], "o-", label=model)

    plt.title("F1-Score per disaster type")
    plt.ylabel("F1-Score")
    plt.xlabel("Disaster type")
    plt.xticks(rotation=45, ha="right")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    _savefig(plots_dir / "storm_f1_by_class.png")