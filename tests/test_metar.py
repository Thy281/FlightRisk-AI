"""As regex de METAR são a parte mais frágil do projeto.

Cada teste usa um METAR real ou no formato real e confere o valor extraído.
"""

import pytest

from src.features.engineering import extract_metar_features

METARS = {
    "snow": (
        "KORD 101332Z 19007KT 1 1/4SM R10L/5500VP6000FT -SN BR "
        "FEW008 BKN023 OVC036 M03/M05 A2996 RMK AO2 SLP160"
    ),
    "gust": "KJFK 212251Z 31021G28KT 10SM FEW250 10/M11 A2990",
    "calm": "KIWA 010253Z 00000KT 10SM CLR 12/01 A3010 RMK AO2 TSE10",
    "fog": "KLAX 010253Z VRB03KT M1/4SM FG VV002 10/10 A3000",
    "storm": "KDEN 010253Z 27010KT 3SM +TSRA BKN030CB 20/18 A2985",
    "missing": None,
}


@pytest.fixture(scope="module")
def features(spark):
    df = spark.createDataFrame(
        list(METARS.items()),
        "case string, origin_metar string"
    )
    rows = extract_metar_features(df, "origin").collect()
    return {row["case"]: row for row in rows}


def test_wind(features):
    assert features["snow"]["origin_wind_direction"] == 190
    assert features["snow"]["origin_wind_speed"] == 7
    assert features["snow"]["origin_wind_gust"] is None
    assert features["gust"]["origin_wind_gust"] == 28


def test_calm_wind_has_no_direction(features):
    assert features["calm"]["origin_wind_speed"] == 0
    assert features["calm"]["origin_wind_direction"] is None


def test_variable_wind(features):
    assert features["fog"]["origin_variable_wind"] == 1
    assert features["fog"]["origin_wind_direction"] is None
    assert features["gust"]["origin_variable_wind"] == 0


def test_visibility_with_fraction(features):
    assert features["snow"]["origin_visibility"] == 1.25
    assert features["gust"]["origin_visibility"] == 10
    assert features["fog"]["origin_visibility"] == 0.25
    assert features["fog"]["origin_visibility_below_limit"] == 1


def test_negative_temperature(features):
    assert features["snow"]["origin_temperature"] == -3
    assert features["snow"]["origin_dew_point"] == -5
    assert features["snow"]["origin_dew_point_spread"] == 2
    assert features["gust"]["origin_dew_point"] == -11


def test_altimeter(features):
    assert features["snow"]["origin_altimeter"] == pytest.approx(29.96)


def test_ceiling_is_the_lowest_broken_or_overcast_layer(features):
    assert features["snow"]["origin_cloud_ceiling"] == 2300
    assert features["fog"]["origin_cloud_ceiling"] == 200
    assert features["storm"]["origin_cloud_ceiling"] == 3000


def test_no_ceiling(features):
    assert features["gust"]["origin_cloud_ceiling"] is None
    assert features["gust"]["origin_has_ceiling"] == 0
    assert features["calm"]["origin_clear_sky"] == 1


def test_phenomena(features):
    assert features["snow"]["origin_snow"] == 1
    assert features["snow"]["origin_mist"] == 1
    assert features["snow"]["origin_rain"] == 0
    assert features["fog"]["origin_fog"] == 1
    assert features["storm"]["origin_thunderstorm"] == 1
    assert features["storm"]["origin_rain"] == 1


def test_remarks_are_ignored(features):
    # "TSE10" está depois de RMK: a trovoada já acabou.
    assert features["calm"]["origin_thunderstorm"] == 0


def test_missing_metar_gives_nulls(features):
    row = features["missing"]
    assert row["origin_wind_speed"] is None
    assert row["origin_visibility"] is None
    assert row["origin_rain"] is None
