# %%
# Inspeção da integração (etapa 2).
# As funções vêm de src/data/integration.py. Este arquivo não grava dados.

from pyspark.sql import functions as F

from src.config import paths
from src.config.spark import get_spark_session
from src.data.integration import (
    create_timestamps,
    create_weather_features,
    fix_missing_timezones,
    join_timezone,
    temporal_join,
)

spark = get_spark_session("FlightRisk-JoinChecks")

df_flights = spark.read.parquet(str(paths.INTERIM_FLIGHTS))
df_weather = spark.read.parquet(str(paths.INTERIM_WEATHER))
df_airports = spark.read.parquet(str(paths.INTERIM_AIRPORTS))

# %%
# Data Inspection

df_flights.printSchema()
df_weather.printSchema()
df_airports.printSchema()

df_flights.show(10)
df_flights.select("Origin", "Dest").show(10)
df_weather.select("airport", "station", "valid", "metar").show(10)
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

# O join usa a coluna "airport" (IATA), não "station" (ID da estação).
weather_airports = (
    df_weather.select("airport")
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
spark.stop()
