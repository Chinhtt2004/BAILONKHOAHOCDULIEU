import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder

df = pd.read_csv("dataset.csv")

numeric_cols = [
    "price", "price_million_per_m2", "size", "living_size",
    "width", "length", "floors", "rooms", "toilets",
    "longitude", "latitude",
    "number_of_images",
    "list_year", "list_month", "list_day", "list_dayofweek"
]

categorical_cols = [
    "region", "area", "ward", "street_name","area_name",
    "property_legal_document", "house_type", "furnishing_sell"
]

scaler = StandardScaler()
df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

le = LabelEncoder()
for col in categorical_cols:
    df[col] = le.fit_transform(df[col])

df.to_csv("dataset_scaled.csv", index=False)


