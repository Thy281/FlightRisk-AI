"""Etapa 3 - Features: data/processed/abt -> data/processed/features.

Extrai variáveis do texto METAR (origem e destino) e do horário do voo.
"""

from pyspark.sql import Column, DataFrame, SparkSession
from pyspark.sql import functions as F

from src.config import paths
from src.config.spark import get_spark_session


def get_metar_body(prefix: str) -> Column:
    """Remove a seção de observações adicionais (RMK)."""

    metar = F.upper(F.trim(F.col(f"{prefix}_metar")))

    return F.trim(
        F.regexp_replace(metar, r"\s+RMK\b.*$", "")
    )


def safe_double(value: Column) -> Column:
    """Converte uma string numérica sem converter strings vazias."""

    return F.when(
        value.rlike(r"^-?\d+(?:\.\d+)?$"),
        value.cast("double")
    )


def extract_wind_features(
    df: DataFrame,
    prefix: str
) -> DataFrame:

    metar = get_metar_body(prefix)

    pattern = r"\b(\d{3}|VRB)(\d{2,3})(?:G(\d{2,3}))?KT\b"

    direction = F.regexp_extract(metar, pattern, 1)
    speed = F.regexp_extract(metar, pattern, 2)
    gust = F.regexp_extract(metar, pattern, 3)

    return (
        df.withColumn(
            f"{prefix}_wind_direction",
            F.when(
                direction.rlike(r"^\d{3}$") & (speed != "00"),
                direction.cast("double")
            )
        )
        .withColumn(
            f"{prefix}_wind_speed",
            safe_double(speed)
        )
        .withColumn(
            f"{prefix}_wind_gust",
            F.when(
                gust != "",
                safe_double(gust)
            )
        )
        .withColumn(
            f"{prefix}_variable_wind",
            F.when(
                direction != "",
                (direction == "VRB").cast("int")
            )
        )
    )


def extract_visibility_features(
    df: DataFrame,
    prefix: str
) -> DataFrame:

    metar = get_metar_body(prefix)

    pattern = (
        r"(?:^|\s)([MP]?)"
        r"(?:(\d+)\s+)?"
        r"(\d+)(?:/(\d+))?SM(?:\s|$)"
    )

    qualifier = F.regexp_extract(metar, pattern, 1)
    whole = F.regexp_extract(metar, pattern, 2)
    numerator = F.regexp_extract(metar, pattern, 3)
    denominator = F.regexp_extract(metar, pattern, 4)

    whole_value = F.coalesce(
        safe_double(whole),
        F.lit(0.0)
    )

    numerator_value = safe_double(numerator)
    denominator_value = safe_double(denominator)

    visibility = (
        F.when(
            denominator_value > 0,
            whole_value + (
                numerator_value / denominator_value
            )
        )
        .when(
            denominator == "",
            numerator_value
        )
    )

    return (
        df.withColumn(
            f"{prefix}_visibility",
            visibility
        )
        .withColumn(
            f"{prefix}_visibility_below_limit",
            F.when(
                visibility.isNotNull(),
                (qualifier == "M").cast("int")
            )
        )
        .withColumn(
            f"{prefix}_visibility_above_limit",
            F.when(
                visibility.isNotNull(),
                (qualifier == "P").cast("int")
            )
        )
    )


def extract_temperature_features(
    df: DataFrame,
    prefix: str
) -> DataFrame:

    metar = get_metar_body(prefix)

    pattern = r"(?:^|\s)(M?\d{2})/(M?\d{2}|//)?(?:\s|$)"

    temperature = F.regexp_extract(metar, pattern, 1)
    dew_point = F.regexp_extract(metar, pattern, 2)

    temperature = safe_double(
        F.regexp_replace(temperature, "^M", "-")
    )

    dew_point = safe_double(
        F.regexp_replace(dew_point, "^M", "-")
    )

    return (
        df.withColumn(
            f"{prefix}_temperature",
            temperature
        )
        .withColumn(
            f"{prefix}_dew_point",
            dew_point
        )
        .withColumn(
            f"{prefix}_dew_point_spread",
            temperature - dew_point
        )
    )


def extract_altimeter_features(
    df: DataFrame,
    prefix: str
) -> DataFrame:

    metar = get_metar_body(prefix)

    altimeter_inhg = F.regexp_extract(
        metar,
        r"\bA(\d{4})\b",
        1
    )

    altimeter_hpa = F.regexp_extract(
        metar,
        r"\bQ(\d{4})\b",
        1
    )

    pressure = (
        F.when(
            altimeter_inhg != "",
            safe_double(altimeter_inhg) / 100
        )
        .when(
            altimeter_hpa != "",
            safe_double(altimeter_hpa) / 33.8638866667
        )
    )

    return df.withColumn(
        f"{prefix}_altimeter",
        pressure
    )


def extract_cloud_features(
    df: DataFrame,
    prefix: str
) -> DataFrame:

    metar = get_metar_body(prefix)

    tokens = F.split(metar, r"\s+")

    ceiling_layers = F.filter(
        tokens,
        lambda token: token.rlike(
            r"^(?:BKN|OVC|VV)\d{3}(?:CB|TCU)?$"
        )
    )

    ceiling_heights = F.transform(
        ceiling_layers,
        lambda token: (
            F.regexp_extract(
                token,
                r"^(?:BKN|OVC|VV)(\d{3})",
                1
            ).cast("double") * 100
        )
    )

    cloud_ceiling = F.array_min(ceiling_heights)

    unknown_ceiling = metar.rlike(
        r"(?:^|\s)(?:BKN|OVC|VV)///(?:CB|TCU)?(?:\s|$)"
    )

    sky_reported = metar.rlike(
        r"(?:^|\s)(?:(?:FEW|SCT|BKN|OVC|VV)"
        r"\d{3}(?:CB|TCU)?|CLR|SKC|NSC|NCD)"
        r"(?:\s|$)"
    )

    clear_sky = metar.rlike(
        r"(?:^|\s)(?:CLR|SKC|NSC|NCD)(?:\s|$)"
    )

    return (
        df.withColumn(
            f"{prefix}_cloud_ceiling",
            F.when(~unknown_ceiling, cloud_ceiling)
        )
        .withColumn(
            f"{prefix}_has_ceiling",
            F.when(
                unknown_ceiling | cloud_ceiling.isNotNull(),
                F.lit(1)
            )
            .when(
                sky_reported,
                F.lit(0)
            )
        )
        .withColumn(
            f"{prefix}_clear_sky",
            F.when(
                sky_reported | unknown_ceiling,
                clear_sky.cast("int")
            )
        )
    )


def extract_weather_phenomena(
    df: DataFrame,
    prefix: str
) -> DataFrame:

    metar = get_metar_body(prefix)

    tokens = F.split(metar, r"\s+")

    weather_pattern = (
        r"^(?:[-+]|VC)?"
        r"(?:MI|PR|BC|DR|BL|SH|TS|FZ)?"
        r"(?:DZ|RA|SN|SG|IC|PL|GR|GS|UP|"
        r"BR|FG|FU|VA|DU|SA|HZ|PY|PO|SQ|FC|SS|DS)+$"
    )

    weather_tokens = F.filter(
        tokens,
        lambda token: (
            token.rlike(weather_pattern)
            | token.rlike(r"^(?:VC)?(?:TS|SH)$")
        )
    )

    weather_text = F.concat_ws(" ", weather_tokens)

    valid_report = (
        metar.isNotNull()
        & (F.length(metar) > 0)
        & ~metar.rlike(r"(?:^|\s)NIL(?:\s|$)")
        & ~metar.rlike(r"(?:^|\s)////(?:\s|$)")
        & ~metar.rlike(r"(?:^|\s)\$?(?:AUTO\s+)?MISSING(?:\s|$)")
        & (
            metar.rlike(r"\b\d{6}Z\b")
        )
    )

    phenomena = {
        "rain": r"RA|DZ",
        "snow": r"SN|SG",
        "fog": r"FG",
        "mist": r"BR",
        "thunderstorm": r"TS",
        "freezing_weather": r"FZ",
        "hail": r"GR|GS",
        "haze": r"HZ",
        "ice_pellets": r"PL",
        "dust": r"DU|DS|SA|SS"
    }

    for feature, pattern in phenomena.items():

        df = df.withColumn(
            f"{prefix}_{feature}",
            F.when(
                valid_report,
                weather_text.rlike(pattern).cast("int")
            )
        )

    return df


def create_cyclical_weather_features(
    df: DataFrame,
    prefix: str
) -> DataFrame:

    direction = F.col(f"{prefix}_wind_direction")

    return (
        df.withColumn(
            f"{prefix}_wind_direction_sin",
            F.sin(F.radians(direction))
        )
        .withColumn(
            f"{prefix}_wind_direction_cos",
            F.cos(F.radians(direction))
        )
    )


def create_flight_features(
    df: DataFrame
) -> DataFrame:

    departure_hour = (
        F.hour("scheduled_departure_local")
        + F.minute("scheduled_departure_local") / 60.0
    )

    return (
        df.withColumn(
            "departure_hour",
            departure_hour
        )
        .withColumn(
            "departure_hour_sin",
            F.sin(
                F.col("departure_hour")
                * F.lit(2 * 3.141592653589793 / 24)
            )
        )
        .withColumn(
            "departure_hour_cos",
            F.cos(
                F.col("departure_hour")
                * F.lit(2 * 3.141592653589793 / 24)
            )
        )
        .withColumn(
            "day_of_week_sin",
            F.sin(
                (F.col("DayOfWeek") - 1)
                * F.lit(2 * 3.141592653589793 / 7)
            )
        )
        .withColumn(
            "day_of_week_cos",
            F.cos(
                (F.col("DayOfWeek") - 1)
                * F.lit(2 * 3.141592653589793 / 7)
            )
        )
        .withColumn(
            "month_sin",
            F.sin(
                (F.col("Month") - 1)
                * F.lit(2 * 3.141592653589793 / 12)
            )
        )
        .withColumn(
            "month_cos",
            F.cos(
                (F.col("Month") - 1)
                * F.lit(2 * 3.141592653589793 / 12)
            )
        )
        .withColumn(
            "is_weekend",
            F.col("DayOfWeek").isin(6, 7).cast("int")
        )
    )


def extract_metar_features(
    df: DataFrame,
    prefix: str
) -> DataFrame:

    df = extract_wind_features(df, prefix)

    df = extract_visibility_features(df, prefix)

    df = extract_temperature_features(df, prefix)

    df = extract_altimeter_features(df, prefix)

    df = extract_cloud_features(df, prefix)

    df = extract_weather_phenomena(df, prefix)

    df = create_cyclical_weather_features(df, prefix)

    return df


def build_features(abt: DataFrame) -> DataFrame:

    df = extract_metar_features(abt, "origin")
    df = extract_metar_features(df, "dest")
    df = create_flight_features(df)

    return df


def run(spark: SparkSession) -> None:
    abt = spark.read.parquet(str(paths.ABT))

    build_features(abt).write.mode("overwrite").parquet(str(paths.FEATURES))

    original_rows = abt.count()
    processed_rows = spark.read.parquet(str(paths.FEATURES)).count()

    assert original_rows == processed_rows, (
        f"Features têm {processed_rows} linhas; a ABT tem {original_rows}"
    )

    print(f"Features salvas em: {paths.FEATURES}")


if __name__ == "__main__":
    spark = get_spark_session()
    try:
        run(spark)
    finally:
        spark.stop()
