# Seleção de atributos do baseline, reutilizável por outros modelos.
# Cada modelo mantém o próprio alvo e deve rever a seleção para evitar vazamento.

CATEGORICAL_COLS = ("Origin", "Dest", "Reporting_Airline")
NUMERIC_COLS = (
    "Distance",
    "CRSElapsedTime",
    "departure_hour_sin",
    "departure_hour_cos",
    "day_of_week_sin",
    "day_of_week_cos",
    "month_sin",
    "month_cos",
    "is_weekend",
    "origin_weather_available",
    "dest_weather_available",
    "origin_wind_speed",
    "dest_wind_speed",
    "origin_wind_gust",
    "dest_wind_gust",
    "origin_temperature",
    "dest_temperature",
    "origin_cloud_ceiling",
    "dest_cloud_ceiling",
)
# Preserva a informação de que rajada ou altura do teto não foram reportadas.
# O indicador de disponibilidade do METAR ajuda a distinguir os casos.
MISSING_FLAG_INPUTS = (
    "origin_wind_gust",
    "dest_wind_gust",
    "origin_cloud_ceiling",
    "dest_cloud_ceiling",
)
# Visibilidade, altímetro, METAR bruto e timestamps não entram no baseline.
