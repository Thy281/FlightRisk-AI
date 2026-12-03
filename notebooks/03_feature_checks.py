# %%
# Inspeção das features (etapa 3).
# As funções vêm de src/features/engineering.py. Este arquivo não grava dados.

from pyspark.sql import functions as F

from src.config import paths
from src.config.spark import get_spark_session
from src.features.engineering import build_features

spark = get_spark_session("FlightRisk-FeatureChecks")

df_abt = spark.read.parquet(str(paths.ABT))

print(f"Original columns: {len(df_abt.columns)}")

df_abt = build_features(df_abt)

print(f"Total columns: {len(df_abt.columns)}")

# %%
# Wind Feature Validation

df_abt.select(
    "origin_metar",
    "origin_wind_direction",
    "origin_wind_speed",
    "origin_wind_gust",
    "origin_variable_wind"
).show(10, truncate=False)

# %%
# Visibility Feature Validation

df_abt.select(
    "origin_metar",
    "origin_visibility",
    "origin_visibility_below_limit",
    "origin_visibility_above_limit"
).show(10, truncate=False)

# %%
# Temperature Feature Validation

df_abt.select(
    "origin_metar",
    "origin_temperature",
    "origin_dew_point",
    "origin_dew_point_spread"
).show(10, truncate=False)

# %%
# Altimeter & Cloud Feature Validation

df_abt.select(
    "origin_metar",
    "origin_altimeter",
    "origin_cloud_ceiling",
    "origin_has_ceiling",
    "origin_clear_sky"
).show(10, truncate=False)

# %%
# Weather Phenomena Validation

df_abt.select(
    "origin_metar",
    "origin_rain",
    "origin_snow",
    "origin_fog",
    "origin_thunderstorm",
    "origin_freezing_weather"
).show(10, truncate=False)

# %%
# Descriptive Statistics

numerical_features = [
    "origin_wind_direction",
    "origin_wind_speed",
    "origin_wind_gust",
    "origin_visibility",
    "origin_temperature",
    "origin_dew_point",
    "origin_dew_point_spread",
    "origin_altimeter",
    "origin_cloud_ceiling",
    "dest_wind_direction",
    "dest_wind_speed",
    "dest_wind_gust",
    "dest_visibility",
    "dest_temperature",
    "dest_dew_point",
    "dest_dew_point_spread",
    "dest_altimeter",
    "dest_cloud_ceiling"
]

df_abt.select(*numerical_features).describe().show()

# %%
# Missing Values Validation

df_abt.select(
    F.count("*").alias("total_flights"),

    *[
        F.count_if(
            F.col(column).isNull()
        ).alias(f"missing_{column}")

        for column in numerical_features
    ]
).show(vertical=True, truncate=False)

# %%
# Data Quality Validation

df_abt.select(
    F.count("*").alias("total_flights"),

    F.count_if(
        F.col("origin_wind_speed") < 0
    ).alias("invalid_origin_wind"),

    F.count_if(
        F.col("dest_wind_speed") < 0
    ).alias("invalid_dest_wind"),

    F.count_if(
        F.col("origin_visibility") < 0
    ).alias("invalid_origin_visibility"),

    F.count_if(
        F.col("dest_visibility") < 0
    ).alias("invalid_dest_visibility"),

    F.count_if(
        F.col("origin_weather_time")
        > F.col("prediction_timestamp")
    ).alias("origin_leakage"),

    F.count_if(
        F.col("dest_weather_time")
        > F.col("prediction_timestamp")
    ).alias("dest_leakage")

).show(vertical=True)

# %%
spark.stop()
