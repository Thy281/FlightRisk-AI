"""Etapa 1 - Limpeza: data/raw -> data/interim.

Cada fonte é limpa sozinha. Nenhum join acontece aqui.
"""

from pathlib import Path

from pyspark.sql import DataFrame, SparkSession, functions as F

from src.config import paths
from src.config.spark import get_spark_session
from src.data.ingestion import load_airports, load_data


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


def save_data(df: DataFrame, output_path: Path) -> None:

    output_path.parent.mkdir(parents=True, exist_ok=True)

    df.write.mode("overwrite").parquet(str(output_path))

    print(f"Dataset salvo em: {output_path}")


def run(spark: SparkSession) -> None:
    flights = load_data(spark, str(paths.RAW_FLIGHTS))
    weather = load_data(spark, str(paths.RAW_WEATHER))
    airports = load_airports(spark, str(paths.RAW_AIRPORTS))

    save_data(clean_flights(flights), paths.INTERIM_FLIGHTS)
    save_data(clean_weather(weather), paths.INTERIM_WEATHER)
    save_data(clean_airports(airports), paths.INTERIM_AIRPORTS)


if __name__ == "__main__":
    spark = get_spark_session()
    try:
        run(spark)
    finally:
        spark.stop()
