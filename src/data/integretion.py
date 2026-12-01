# %%

import sys
from pathlib import Path

project_root = Path.cwd()
while project_root != project_root.parent and not (project_root / "src" / "config" / "spark.py").exists():
    project_root = project_root.parent

if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from pyspark.sql import  DataFrame, functions as F
from src.config.spark import get_spark_session

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FLIGHTS_PATH = PROJECT_ROOT / "data/interim/flights"
WEATHER_PATH = PROJECT_ROOT / "data/interim/weather"
OUTPUT_PATH = PROJECT_ROOT / "data/processed/abt"

spark = get_spark_session()

df_flights = spark.read.parquet(str(FLIGHTS_PATH))
df_weather = spark.read.parquet(str(WEATHER_PATH))

# %%
# Data Inspection

df_flights.printSchema()
df_weather.printSchema()

df_flights.show(10)
df_flights.select("Origin", "Dest").show(10)
df_weather.select("station", "valid", "metar").show(10)


# %%
