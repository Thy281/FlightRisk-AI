# %%

import sys
from pathlib import Path

project_root = Path.cwd()
while project_root != project_root.parent and not (project_root / "src" / "data" / "ingestion.py").exists():
    project_root = project_root.parent

if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.config.spark import get_spark_session
from src.data.ingestion import load_airports, load_data

def main():

    spark = get_spark_session()

    try:
        flights = load_data(
            spark, "data/raw/flights/"
        )

        weather = load_data(
            spark, "data/raw/weather/"
        )

        airports = load_airports(
            spark, "data/raw/airports/"
        )

        flights.printSchema()
        weather.printSchema()
        airports.printSchema()

        flights.show(5)
        weather.show(5)
        airports.show(5)

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
# %%
