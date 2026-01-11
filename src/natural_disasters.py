import numpy as np
import pandas as pd


def build_nat_dis1(nat_dis, sur_temp, prec, latlon):
    #Monthly surface temperatures and precipitations
    sur_temp = sur_temp.rename(columns={"Code": "ISO"})
    sur_temp = sur_temp.rename(columns={"year": "Start Year"})
    sur_temp["Day"] = pd.to_datetime(sur_temp["Day"])
    sur_temp["Start Month"] = sur_temp["Day"].dt.month.astype(float)

    prec = prec.rename(columns={"Code": "ISO"})
    prec = prec.rename(columns={"Year": "Start Year"})
    sur_temp_prec = sur_temp[["ISO", "Start Year", "Average surface temperature", "Start Month"]].merge(
        prec[["ISO", "Start Year", "Annual precipitation"]],
        on=["ISO", "Start Year"],
        how="left"
    ).drop_duplicates()

    #Removing unwanted disaster types
    nat_dis = nat_dis.drop(nat_dis[nat_dis["Disaster Subgroup"] == "Geophysical"].index)
    nat_dis = nat_dis.drop(nat_dis[nat_dis["Disaster Subgroup"] == "Biological"].index)
    nat_dis = nat_dis.drop(nat_dis[nat_dis["Disaster Subgroup"] == "Extra-terrestrial"].index)

    #Selecting columns
    nat_dis1 = nat_dis[[
        "DisNo.", "Disaster Type", "Disaster Subtype", "ISO", "Subregion",
        "Start Year", "Start Day", "End Day", "Start Month", "End Month"
    ]]
    nat_dis1 = nat_dis1.merge(sur_temp_prec, on=["ISO", "Start Year", "Start Month"], how="left").dropna()
    nat_dis1["Annual precipitation"] = nat_dis1["Annual precipitation"]

    #Latitude and longitude
    df1 = latlon[["ISO", "lat", "lon"]]
    nat_dis1 = nat_dis1.merge(df1, on=["ISO"], how="left").dropna()
    nat_dis1[["Average surface temperature", "Annual precipitation"]] = nat_dis1[
        ["Average surface temperature", "Annual precipitation"]
    ].round(0)

    #Seasonal weights
    nat_dis1["hemisphere"] = nat_dis1["lat"].apply(lambda x: "N" if x >= 0 else "S")
    weights_north = {
        1: 0.10, 2: 0.09, 3: 0.08, 4: 0.07, 5: 0.06, 6: 0.05,
        7: 0.04, 8: 0.05, 9: 0.07, 10: 0.10, 11: 0.14, 12: 0.15
    }
    weights_south = {m: weights_north[(m + 6 - 1) % 12 + 1] for m in range(1, 13)}

    nat_dis1["monthly_precip_est"] = nat_dis1.apply(
        lambda r: r["Annual precipitation"] *
                  (weights_north if r["hemisphere"] == "N" else weights_south)[r["Start Month"]],
        axis=1
    )

    nat_dis1["monthly_precip_est"] = nat_dis1["monthly_precip_est"].round(0)

    nat_dis1 = nat_dis1.drop_duplicates(subset=["DisNo."])
    nat_dis1 = nat_dis1.drop(nat_dis1[nat_dis1["Disaster Type"] == "Fog"].index)

    #Creating a column containing the lengths of the disasters
    nat_dis1["durata"] = np.where(
        nat_dis1["End Month"] >= nat_dis1["Start Month"],
        #Normal case: within same year
        (nat_dis1["End Month"] - nat_dis1["Start Month"]) * 30 + (nat_dis1["End Day"] - nat_dis1["Start Day"]) + 1,
        #Year wraparound case
        (12 - nat_dis1["Start Month"] + nat_dis1["End Month"]) * 30 + (nat_dis1["End Day"] - nat_dis1["Start Day"]) + 1
    )

    nat_dis1["durata"] = nat_dis1.groupby("Disaster Subtype")["durata"].transform(
        lambda x: x.fillna(x.mean())
    ).round()
    nat_dis1 = nat_dis1.drop(columns=["Start Day", "End Day", "End Month"])

    return nat_dis1