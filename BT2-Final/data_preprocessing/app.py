import pandas as pd
import numpy as np
import unidecode

df = pd.read_csv("nhatot_merged.csv")

keep_columns = [
    "price", "price_million_per_m2", "size", "living_size", "width", "length",
    "floors", "rooms", "toilets",
    "region", "area", "ward", "street_name","area_name",
    "longitude", "latitude",
    "property_legal_document", "house_type", "furnishing_sell",
    "subject", "body",
    "list_time",
    "number_of_images"
]
df = df[keep_columns].copy()

df = df[df["price"] > 0]
df = df[(df["longitude"] != 0) & (df["latitude"] != 0)]

group = df.groupby("area")
num_cols = ["size", "living_size", "width", "length"]

for col in num_cols:
    df[col] = group[col].transform(lambda x: x.fillna(x.median()))

for col in ["floors", "rooms", "toilets"]:
    df[col] = group[col].transform(lambda x: x.fillna(round(x.median())))

df["number_of_images"] = df["number_of_images"].fillna(0)

text_cols = [
    "region", "area", "ward", "street_name",
    "property_legal_document", "house_type", "furnishing_sell",
    "subject", "body"
]

for col in text_cols:
    df[col] = df[col].fillna("").astype(str).str.strip().str.lower()
    df[col] = df[col].apply(lambda x: unidecode.unidecode(x))


ts_length = df["list_time"].astype(str).str.len().mode()[0]

if ts_length == 13:
    df["list_time"] = pd.to_datetime(df["list_time"], unit="ms", errors="coerce")
elif ts_length == 10:
    df["list_time"] = pd.to_datetime(df["list_time"], unit="s", errors="coerce")
else:
    df["list_time"] = pd.to_datetime(df["list_time"], errors="coerce")

df["list_year"] = df["list_time"].dt.year
df["list_month"] = df["list_time"].dt.month
df["list_day"] = df["list_time"].dt.day
df["list_dayofweek"] = df["list_time"].dt.dayofweek

df.drop(columns=["list_time"], inplace=True)

df = df[(df["size"] >= 10) & (df["size"] <= 1000)]
df = df[(df["price"] >= 1e8) & (df["price"] <= 5e11)]
df = df[(df["floors"] >= 1) & (df["floors"] <= 40)]
df = df[(df["rooms"] >= 1) & (df["rooms"] <= 30)]
df = df[(df["longitude"] != 0) & (df["latitude"] != 0)]

df.to_csv("dataset.csv", index=False)

