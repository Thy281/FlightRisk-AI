# %%

import sys
from pathlib import Path

project_root = Path.cwd()
while project_root != project_root.parent and not (project_root / "src" / "config" / "spark.py").exists():
    project_root = project_root.parent

if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from pyspark.sql import  DataFrame, functions as F

from src.config.spark import get_spark_session
from src.data.ingestion import load_airports, load_data

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_FLIGHTS = PROJECT_ROOT / "data/raw/flights"
RAW_WEATHER = PROJECT_ROOT / "data/raw/weather"
RAW_AIRPORTS = PROJECT_ROOT / "data/raw/airports"

OUTPUT_FLIGHTS = PROJECT_ROOT / "data/interim/flights"
OUTPUT_WEATHER = PROJECT_ROOT / "data/interim/weather"
OUTPUT_AIRPORTS = PROJECT_ROOT / "data/interim/airports"

spark = get_spark_session()

df_flights = load_data(
    spark, str(RAW_FLIGHTS)
)
df_weather = load_data(
    spark, str(RAW_WEATHER)
)
df_airports = load_airports(
    spark, str(RAW_AIRPORTS)
)

# %%
# Cleaning Flights DataFrame

def clean_flights(df: DataFrame) -> DataFrame:

    numerical_features = [
        "Year",
        "Month",
        "DayofMonth",
        "DayOfWeek",
        "CRSDepTime",
        "CRSArrTime",
        "CRSElapsedTime",
        "Distance"
    ]

    categorical_features = [
        "Reporting_Airline",
        "Origin",
        "Dest"
    ]

    df = df.select(
        *numerical_features,
        *categorical_features,
        "FlightDate",
        "Cancelled",
    )

    df = df.withColumns({
        column: F.col(column).cast("double")
        for column in numerical_features
    })

    df = df.withColumns({
        column: F.upper(F.trim(F.col(column)))
        for column in categorical_features
    })

    df = df.withColumns({
        "FlightDate": F.to_date(F.col("FlightDate")),
        "Cancelled": F.col("Cancelled").cast("double").cast("int")
    })

    df = df.dropna(
        subset = ["FlightDate", "Cancelled", "Dest", "Origin"]
    )

    df = df.filter(F.col("Cancelled").isin([0, 1]))

    return df
# %%
# Cleaning Weather DataFrame

def clean_weather(df: DataFrame) -> DataFrame:

    numerical_features = [
        "tmpf",
        "relh",
        "sknt",
        "gust",
        "vsby",
        "drct",
        "dwpf",
        "alti"
    ]

    numerical_features = [
        column for column in numerical_features
        if column in df.columns
    ]

    df = df.select(
        *[
            column for column in ["airport", "station", "valid", "metar"]
            if column in df.columns
        ],
        *numerical_features
    )

    df = df.replace(
        ["M", "NA", "null", "NULL", "NaN", "nan", "NAN", ""],
        None
    )

    if numerical_features:
        df = df.withColumns({
            column: F.col(column).cast("double")
            for column in numerical_features
        })

    df = df.withColumns({
        "airport": F.upper(F.trim(F.col("airport"))),
        "station": F.upper(F.trim(F.col("station"))),
        "valid": F.to_timestamp("valid"),
        "metar": F.trim(F.col("metar"))
    })

    df = df.dropna(
        subset = ["valid", "station"]
    )

    df = df.dropDuplicates()
    
    return df

# %%
# Cleaning Airport DataFrame

def clean_airports(df: DataFrame) -> DataFrame:
    
    categorical_features = [
        "IATA",
        "TzDatabaseTimezone"
    ]

    df = (
        df.select(*categorical_features)
        .replace(["\\N", "", "null", "NULL", "NaN", "nan", "NAN"], None)
        .withColumn("IATA", F.upper(F.trim(F.col("IATA"))))
        .withColumn("TzDatabaseTimezone", F.trim(F.col("TzDatabaseTimezone")))
        .dropna()
        .dropDuplicates()
    )

    return df

# %%
# Cleaning and Saving DataFrames

def save_data(df: DataFrame, output_path: Path) -> None:

    output_path.parent.mkdir(parents=True, exist_ok=True)

    df.write.mode("overwrite").parquet(str(output_path))

    print(f"Dataset salvo em: {output_path}")

save_data(clean_flights(df_flights), OUTPUT_FLIGHTS)
save_data(clean_weather(df_weather), OUTPUT_WEATHER)
save_data(clean_airports(df_airports), OUTPUT_AIRPORTS)
# %%
