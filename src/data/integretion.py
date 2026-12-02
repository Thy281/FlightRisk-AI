# %%

import sys
from pathlib import Path

project_root = Path.cwd()
while project_root != project_root.parent and not (project_root / "src" / "config" / "spark.py").exists():
    project_root = project_root.parent

if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from pyspark.sql import  DataFrame, functions as F
from pyspark.sql.window import Window
from src.config.spark import get_spark_session

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FLIGHTS_PATH = PROJECT_ROOT / "data/interim/flights"
WEATHER_PATH = PROJECT_ROOT / "data/interim/weather"
AIRPORTS_PATH = PROJECT_ROOT / "data/interim/airports"
OUTPUT_PATH = PROJECT_ROOT / "data/processed/abt"

spark = get_spark_session()

df_flights = spark.read.parquet(str(FLIGHTS_PATH))
df_weather = spark.read.parquet(str(WEATHER_PATH))
df_airports = spark.read.parquet(str(AIRPORTS_PATH))

# %%
# Data Inspection

df_flights.printSchema()
df_weather.printSchema()
df_airports.printSchema()

df_flights.show(10)
df_flights.select("Origin", "Dest").show(10)
df_weather.select("station", "valid", "metar").show(10)
df_airports.select("IATA").show(10)

# %%
# Airport Matching

flight_airports = (
    df_flights.select(F.col("Origin").alias("airport"))
    .union(
        df_flights.select(F.col("Dest").alias("airport"))
    )
    .distinct()
)

weather_airports = (
    df_weather.select(F.col("station").alias("airport"))
    .distinct()
)

matched_airports = flight_airports.join(
    weather_airports,
    on="airport",
    how="inner"
)

missing_airports = flight_airports.join(
    weather_airports,
    on="airport",
    how="left_anti"
)

print(f"Total de aeroportos: {flight_airports.count()}")
print(f"Aeroportos correspondentes: {matched_airports.count()}")
print(f"Aeroportos sem METAR: {missing_airports.count()}")

missing_airports.show(400, truncate=False)

# %%
# Flight Coverage

missing_origin = df_flights.join(
    missing_airports,
    df_flights["Origin"] == missing_airports["airport"],
    how="left_semi"
)

missing_dest = df_flights.join(
    missing_airports,
    df_flights["Dest"] == missing_airports["airport"],
    how="left_semi"
)

total_flights = df_flights.count()

origin_count = missing_origin.count()
dest_count = missing_dest.count()

print(f"Total de voos: {total_flights}")

print(
    f"Origem sem METAR: {origin_count} "
    f"({origin_count / total_flights:.2%})"
)

print(
    f"Destino sem METAR: {dest_count} "
    f"({dest_count / total_flights:.2%})"
)

# %%
# Missing Airport Distribution

(
    missing_origin
    .groupBy("Origin")
    .count()
    .orderBy(F.desc("count"))
    .show(38)
)

# %%
# Timezone Validation

conflicting_airports = (
    df_airports
    .groupBy("IATA")
    .agg(F.countDistinct("TzDatabaseTimezone").alias("count"))
    .filter(F.col("count") > 1)
)

conflicting_airports.show(truncate=False)

# %%
# Timezone Mapping

def join_timezone(
    flights: DataFrame,
    airports: DataFrame
) -> DataFrame:

    origin = airports.select(
        F.col("IATA").alias("Origin"),
        F.col("TzDatabaseTimezone").alias("origin_timezone")
    )

    dest = airports.select(
        F.col("IATA").alias("Dest"),
        F.col("TzDatabaseTimezone").alias("dest_timezone")
    )

    flights = (
        flights
        .join(F.broadcast(origin), on="Origin", how="left")
        .join(F.broadcast(dest), on="Dest", how="left")
    )

    return flights

# %%
# Timezone Integration

df_flights_timezone = join_timezone(
    df_flights,
    df_airports
)

df_flights_timezone.select(
    "Origin",
    "origin_timezone",
    "Dest",
    "dest_timezone"
).show(10, truncate=False)

# %%
# Timezone Coverage

df_flights_timezone.select(
    F.count("*").alias("total_flights"),
    F.count(F.when(F.col("origin_timezone").isNull(), 1)).alias("missing_origin_timezone"),
    F.count(F.when(F.col("dest_timezone").isNull(), 1)).alias("missing_dest_timezone")
).show()

print(f"Voos antes do timezone join: {df_flights.count()}")
# %%
# Missing Timezone Distribution

(
    df_flights_timezone
    .filter(F.col("origin_timezone").isNull())
    .groupBy("Origin")
    .count()
    .orderBy(F.desc("count"))
    .show(truncate=False)
)

(
    df_flights_timezone
    .filter(F.col("dest_timezone").isNull())
    .groupBy("Dest")
    .count()
    .orderBy(F.desc("count"))
    .show(truncate=False)
)
# %%
# Missing Timezone Correction

def fix_missing_timezones(df: DataFrame) -> DataFrame:

    timezones = {
        "XWA": "America/Chicago",
        "BIH": "America/Los_Angeles",
        "EAR": "America/Chicago"
    }

    for airport, timezone in timezones.items():

        for column in ["Origin", "Dest"]:

            timezone_column = f"{column.lower()}_timezone"

            df = df.withColumn(
                timezone_column,
                F.when(
                    (F.col(column) == airport) &
                    (F.col(timezone_column).isNull()),
                    F.lit(timezone)
                ).otherwise(F.col(timezone_column))
            )

    return df
df_flights_timezone = fix_missing_timezones(df_flights_timezone)
# %%
# Timezone Coverage Validation

df_flights_timezone.select(
    F.count("*").alias("total_flights"),

    F.count(
        F.when(F.col("origin_timezone").isNull(), 1)
    ).alias("missing_origin_timezone"),

    F.count(
        F.when(F.col("dest_timezone").isNull(), 1)
    ).alias("missing_dest_timezone")
).show()
# %%
# Timestamp Engineering

def create_timestamps(
    df: DataFrame,
    prediction_hours: int = 2
) -> DataFrame:

    if prediction_hours <= 0:
        raise ValueError("prediction_hours deve ser maior que zero.")

    departure_time = F.lpad(
        F.col("CRSDepTime").cast("int"), 4, "0"
    )

    departure_date = F.when(
        departure_time == '2400',
        F.date_add(F.col("FlightDate"), 1)
    ).otherwise(F.col("FlightDate"))

    departure_time = F.when(
        departure_time == "2400",
        F.lit("0000")
    ).otherwise(departure_time)

    df = (
        df.withColumn(
            "scheduled_departure_local",
            F.to_timestamp(
                F.concat_ws(
                    " ",
                    departure_date.cast("string"),
                    departure_time
                ),
                "yyyy-MM-dd HHmm"
            )
        )
        .withColumn(
            "scheduled_departure_utc",
            F.to_utc_timestamp(
                F.col("scheduled_departure_local"),
                F.col("origin_timezone")
            )
        )
        .withColumn(
            "prediction_timestamp",
            F.col("scheduled_departure_utc")
            - F.expr(f"INTERVAL {prediction_hours} HOURS")
        )
    )

    return df

df_flights = create_timestamps(
    df_flights_timezone,
    prediction_hours=2
)

df_flights.select(
    "Origin",
    "CRSDepTime",
    "origin_timezone",
    "scheduled_departure_local",
    "scheduled_departure_utc",
    "prediction_timestamp"
).show(10, truncate=False)

# %%
# Timestamp Validation

df_flights.select(
    F.count("*").alias("total_flights"),

    F.count_if(
        F.col("scheduled_departure_local").isNull()
    ).alias("missing_local"),

    F.count_if(
        F.col("scheduled_departure_utc").isNull()
    ).alias("missing_utc"),

    F.count_if(
        F.col("prediction_timestamp").isNull()
    ).alias("missing_prediction")

).show()

# %%
# Weather Validation

df_weather.printSchema()

df_weather.select(
    "station",
    "valid",
    "metar"
).show(10, truncate=False)

# %%
# Temporal Coverage

df_weather.select(
    F.min("valid").alias("weather_start"),
    F.max("valid").alias("weather_end")
).show(truncate=False)

df_flights.select(
    F.min("prediction_timestamp").alias("prediction_start"),
    F.max("prediction_timestamp").alias("prediction_end")
).show(truncate=False)

# %%
# As-Of Temporal Join

def temporal_join(
    flights: DataFrame,
    weather: DataFrame,
    weather_lookback_hours: int = 3
) -> DataFrame:

    if weather_lookback_hours <= 0:
        raise ValueError(
            "weather_lookback_hours deve ser maior que zero."
        )

    # Criar chaves temporais dos aeroportos
    flight_keys = (
        flights.select(
            F.col("Origin").alias("airport"),
            F.col("prediction_timestamp").alias("event_time")
        )
        .unionByName(
            flights.select(
                F.col("Dest").alias("airport"),
                F.col("prediction_timestamp").alias("event_time")
            )
        )
        .distinct()
    )

    # Preparar observações meteorológicas
    weather_events = (
        weather
        .filter(F.col("metar").isNotNull())
        .groupBy("station", "valid")
        .agg(F.max("metar").alias("metar"))
        .select(
            F.col("station").alias("airport"),
            F.col("valid").alias("event_time"),
            F.lit(0).alias("event_type"),
            F.struct(
                F.col("valid"),
                F.col("metar")
            ).alias("observation")
        )
    )

    # Preparar eventos de previsão
    flight_events = (
        flight_keys
        .withColumn("event_type", F.lit(1))
        .withColumn(
            "observation",
            F.lit(None).cast(
                "struct<valid:timestamp,metar:string>"
            )
        )
    )

    # Unificar eventos
    timeline = weather_events.unionByName(flight_events)

    # Criar janela temporal por aeroporto
    window = (
        Window
        .partitionBy("airport")
        .orderBy("event_time", "event_type")
        .rowsBetween(
            Window.unboundedPreceding,
            Window.currentRow
        )
    )

    # Selecionar a última observação disponível
    timeline = timeline.withColumn(
        "latest_weather",
        F.last(
            "observation",
            ignorenulls=True
        ).over(window)
    )

    # Limitar a idade da observação meteorológica
    matched = (
        timeline
        .filter(F.col("event_type") == 1)
        .withColumn(
            "latest_weather",
            F.when(
                F.col("latest_weather.valid") >=
                F.col("event_time") - F.expr(
                    f"INTERVAL {weather_lookback_hours} HOURS"
                ),
                F.col("latest_weather")
            )
        )
    )

    # Preparar integração da origem
    origin_weather = matched.select(
        F.col("airport").alias("Origin"),
        F.col("event_time").alias("prediction_timestamp"),
        F.col("latest_weather.valid").alias("origin_weather_time"),
        F.col("latest_weather.metar").alias("origin_metar")
    )

    # Preparar integração do destino
    dest_weather = matched.select(
        F.col("airport").alias("Dest"),
        F.col("event_time").alias("prediction_timestamp"),
        F.col("latest_weather.valid").alias("dest_weather_time"),
        F.col("latest_weather.metar").alias("dest_metar")
    )

    # Integrar com os voos originais
    df = (
        flights
        .join(
            origin_weather,
            on=["Origin", "prediction_timestamp"],
            how="left"
        )
        .join(
            dest_weather,
            on=["Dest", "prediction_timestamp"],
            how="left"
        )
    )

    return df

# %%
df_abt = temporal_join(
    df_flights,
    df_weather,
    weather_lookback_hours=3
)
# %%
df_abt.select(
    "Origin",
    "Dest",
    "prediction_timestamp",
    "origin_weather_time",
    "dest_weather_time",
    "origin_metar",
    "dest_metar"
).show(10, truncate=False)

# %%
# ABT Validation

df_abt.select(
    F.count("*").alias("total_flights"),

    F.count_if(
        F.col("origin_metar").isNull()
    ).alias("missing_origin_metar"),

    F.count_if(
        F.col("dest_metar").isNull()
    ).alias("missing_dest_metar"),

    F.count_if(
        F.col("origin_weather_time") >
        F.col("prediction_timestamp")
    ).alias("origin_leakage"),

    F.count_if(
        F.col("dest_weather_time") >
        F.col("prediction_timestamp")
    ).alias("dest_leakage")

).show()
# %%
# Weather Availability

def create_weather_features(df: DataFrame) -> DataFrame:

    df = (
        df.withColumn(
            "origin_weather_available",
            F.col("origin_metar").isNotNull().cast("int")
        )
        .withColumn(
            "dest_weather_available",
            F.col("dest_metar").isNotNull().cast("int")
        )
        .withColumn(
            "origin_weather_age_minutes",
            (
                F.col("prediction_timestamp").cast("long")
                - F.col("origin_weather_time").cast("long")
            ) / 60
        )
        .withColumn(
            "dest_weather_age_minutes",
            (
                F.col("prediction_timestamp").cast("long")
                - F.col("dest_weather_time").cast("long")
            ) / 60
        )
    )

    return df
# %%
df_abt = create_weather_features(df_abt)

df_abt.select(
    F.min("origin_weather_age_minutes").alias("origin_min"),
    F.max("origin_weather_age_minutes").alias("origin_max"),
    F.avg("origin_weather_age_minutes").alias("origin_avg"),

    F.min("dest_weather_age_minutes").alias("dest_min"),
    F.max("dest_weather_age_minutes").alias("dest_max"),
    F.avg("dest_weather_age_minutes").alias("dest_avg")
).show()

# %%
df_abt.groupBy(
    "origin_weather_available",
    "dest_weather_available"
).count().show()

# %%
# Save Processed Data

ABT_PATH = PROJECT_ROOT / "data/processed/abt"

df_abt.write.mode("overwrite").parquet(str(ABT_PATH))

print("ABT saved successfully.")

# %%
# Validate Saved Data

df_processed = spark.read.parquet(str(ABT_PATH))

df_processed.printSchema()

print(f"Rows: {df_processed.count()}")
print(f"Columns: {len(df_processed.columns)}")
# %%
