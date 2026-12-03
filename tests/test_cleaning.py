from src.data.cleaning import clean_airports, clean_flights

FLIGHT_COLUMNS = [
    "Year", "Month", "DayofMonth", "DayOfWeek", "CRSDepTime", "CRSArrTime",
    "CRSElapsedTime", "Distance", "Reporting_Airline", "Origin", "Dest",
    "FlightDate", "Cancelled",
]


def flight(**changes):
    row = {
        "Year": "2025", "Month": "1", "DayofMonth": "15", "DayOfWeek": "3",
        "CRSDepTime": "0725", "CRSArrTime": "0830", "CRSElapsedTime": "65.00",
        "Distance": "302.00", "Reporting_Airline": "wn", "Origin": " hou ",
        "Dest": "MSY", "FlightDate": "2025-01-15", "Cancelled": "0.00",
    }
    row.update(changes)
    return tuple(row[column] for column in FLIGHT_COLUMNS)


def test_clean_flights_casts_and_normalizes(spark):
    schema = ", ".join(f"{column} string" for column in FLIGHT_COLUMNS)
    df = spark.createDataFrame([flight()], schema)

    row = clean_flights(df).first()

    assert row["Origin"] == "HOU"
    assert row["Reporting_Airline"] == "WN"
    assert row["CRSDepTime"] == 725.0
    assert row["Cancelled"] == 0
    assert str(row["FlightDate"]) == "2025-01-15"


def test_clean_flights_drops_rows_without_a_valid_target(spark):
    schema = ", ".join(f"{column} string" for column in FLIGHT_COLUMNS)
    df = spark.createDataFrame(
        [
            flight(),
            flight(Cancelled="1.00"),
            flight(Cancelled=None),
            flight(Cancelled="2.00"),
            flight(Origin=None),
        ],
        schema
    )

    assert clean_flights(df).count() == 2


def test_clean_airports_drops_missing_codes(spark):
    df = spark.createDataFrame(
        [
            ("hou", "America/Chicago", "x"),
            ("\\N", "America/Chicago", "x"),
            ("JFK", "\\N", "x"),
            ("HOU", "America/Chicago", "y"),
        ],
        "IATA string, TzDatabaseTimezone string, Name string"
    )

    rows = clean_airports(df).collect()

    assert [(r["IATA"], r["TzDatabaseTimezone"]) for r in rows] == [
        ("HOU", "America/Chicago")
    ]
