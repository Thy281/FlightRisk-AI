"""Etapa 2 - Integração: data/interim -> data/processed/abt.

voos + aeroportos -> fuso horário e horário UTC
voos + clima      -> último METAR antes do momento da previsão

A ABT tem sempre uma linha por voo.
"""

from pyspark.sql import DataFrame, SparkSession, functions as F
from pyspark.sql.window import Window

from src.config import paths
from src.config.spark import get_spark_session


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
        # "airport" é o código IATA, o mesmo usado nos voos.
        # "station" é o ID da estação e difere em 37 aeroportos
        # (ex.: HNL -> PHNL, SJU -> TJSJ, AZA -> IWA).
        .withColumn(
            "airport",
            F.coalesce(F.col("airport"), F.col("station"))
        )
        .groupBy("airport", "valid")
        .agg(F.max("metar").alias("metar"))
        .select(
            F.col("airport"),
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


def build_abt(
    flights: DataFrame,
    weather: DataFrame,
    airports: DataFrame,
    prediction_hours: int = 2,
    weather_lookback_hours: int = 3
) -> DataFrame:

    df = join_timezone(flights, airports)
    df = fix_missing_timezones(df)
    df = create_timestamps(df, prediction_hours)
    df = temporal_join(df, weather, weather_lookback_hours)
    df = create_weather_features(df)

    return df


def validate_abt(abt: DataFrame, expected_rows: int) -> None:

    checks = abt.select(
        F.count("*").alias("rows"),
        F.count_if(
            F.col("origin_weather_time") > F.col("prediction_timestamp")
        ).alias("origin_leakage"),
        F.count_if(
            F.col("dest_weather_time") > F.col("prediction_timestamp")
        ).alias("dest_leakage")
    ).first()

    assert checks["rows"] == expected_rows, (
        f"A ABT tem {checks['rows']} linhas; esperado: {expected_rows}"
    )
    assert checks["origin_leakage"] == 0, "Clima da origem posterior à previsão"
    assert checks["dest_leakage"] == 0, "Clima do destino posterior à previsão"


def run(spark: SparkSession) -> None:
    flights = spark.read.parquet(str(paths.INTERIM_FLIGHTS))
    weather = spark.read.parquet(str(paths.INTERIM_WEATHER))
    airports = spark.read.parquet(str(paths.INTERIM_AIRPORTS))

    abt = build_abt(flights, weather, airports)
    abt.write.mode("overwrite").parquet(str(paths.ABT))

    validate_abt(spark.read.parquet(str(paths.ABT)), flights.count())

    print(f"ABT salva em: {paths.ABT}")


if __name__ == "__main__":
    spark = get_spark_session()
    try:
        run(spark)
    finally:
        spark.stop()
