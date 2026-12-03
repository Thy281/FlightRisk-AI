"""Regras da integração: horário UTC correto, sem vazamento, uma linha por voo."""

from datetime import date, datetime

from pyspark.sql import functions as F

from src.data.integration import create_timestamps, temporal_join


def ts(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d %H:%M")


def test_local_time_becomes_utc(spark):
    df = spark.createDataFrame(
        [(date(2025, 1, 15), 725.0, "America/Chicago")],
        "FlightDate date, CRSDepTime double, origin_timezone string"
    )

    row = create_timestamps(df, prediction_hours=2).first()

    assert row["scheduled_departure_local"] == ts("2025-01-15 07:25")
    assert row["scheduled_departure_utc"] == ts("2025-01-15 13:25")
    assert row["prediction_timestamp"] == ts("2025-01-15 11:25")


def test_2400_is_midnight_of_the_next_day(spark):
    df = spark.createDataFrame(
        [(date(2025, 1, 15), 2400.0, "America/New_York")],
        "FlightDate date, CRSDepTime double, origin_timezone string"
    )

    row = create_timestamps(df).first()

    assert row["scheduled_departure_local"] == ts("2025-01-16 00:00")


def make_flights(spark, rows):
    return spark.createDataFrame(
        [(origin, dest, ts(when)) for origin, dest, when in rows],
        "Origin string, Dest string, prediction_timestamp timestamp"
    )


def make_weather(spark, rows):
    return spark.createDataFrame(
        [(airport, station, ts(when), metar)
         for airport, station, when, metar in rows],
        "airport string, station string, valid timestamp, metar string"
    )


def test_join_takes_the_last_observation_before_the_prediction(spark):
    flights = make_flights(spark, [("ORD", "JFK", "2025-01-15 11:25")])
    weather = make_weather(spark, [
        ("ORD", "ORD", "2025-01-15 10:00", "OLD"),
        ("ORD", "ORD", "2025-01-15 11:00", "LATEST"),
        ("ORD", "ORD", "2025-01-15 11:30", "FUTURE"),
        ("JFK", "JFK", "2025-01-15 11:20", "DEST"),
    ])

    row = temporal_join(flights, weather).first()

    assert row["origin_metar"] == "LATEST"
    assert row["dest_metar"] == "DEST"
    assert row["origin_weather_time"] <= row["prediction_timestamp"]


def test_observation_older_than_the_lookback_is_discarded(spark):
    flights = make_flights(spark, [("ORD", "JFK", "2025-01-15 11:25")])
    weather = make_weather(spark, [
        ("ORD", "ORD", "2025-01-15 06:00", "TOO_OLD"),
    ])

    row = temporal_join(flights, weather, weather_lookback_hours=3).first()

    assert row["origin_metar"] is None


def test_join_uses_the_iata_code_not_the_station_id(spark):
    # Honolulu: IATA "HNL", estação "PHNL".
    flights = make_flights(spark, [("HNL", "LAX", "2025-01-15 11:25")])
    weather = make_weather(spark, [
        ("HNL", "PHNL", "2025-01-15 11:00", "HONOLULU"),
    ])

    row = temporal_join(flights, weather).first()

    assert row["origin_metar"] == "HONOLULU"


def test_join_keeps_one_row_per_flight(spark):
    flights = make_flights(spark, [
        ("ORD", "JFK", "2025-01-15 11:25"),
        ("ORD", "JFK", "2025-01-15 11:25"),
        ("JFK", "ORD", "2025-01-15 12:00"),
        ("XXX", "ORD", "2025-01-15 12:00"),
    ])
    weather = make_weather(spark, [
        ("ORD", "ORD", "2025-01-15 11:00", "A"),
        ("ORD", "ORD", "2025-01-15 11:00", "B"),
        ("JFK", "JFK", "2025-01-15 11:10", "C"),
    ])

    joined = temporal_join(flights, weather)

    assert joined.count() == flights.count()
    assert joined.filter(F.col("Origin") == "XXX").first()["origin_metar"] is None
