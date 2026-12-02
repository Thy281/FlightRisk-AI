# %%
from pyspark.sql import SparkSession, DataFrame

AIRPORT_COLUMNS = [
    "AirportID", "Name", "City", "Country", "IATA", "ICAO",
    "Latitude", "Longitude", "Altitude", "Timezone", "DST",
    "TzDatabaseTimezone", "Type", "Source",
]

def load_data(
    spark: SparkSession,
    path: str,
    header: bool = True,
    columns: list[str] | None = None,
) -> DataFrame:

    df = (
        spark.read
        .option("header", header)
        .option("inferSchema", False)
        .csv(path)
    )

    return df.toDF(*columns) if columns is not None else df


def load_airports(spark: SparkSession, path: str) -> DataFrame:
    return load_data(spark, path, header=False, columns=AIRPORT_COLUMNS)
# %%
