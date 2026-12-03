# %%

from src.config import paths
from src.config.spark import get_spark_session
from src.data.ingestion import load_airports, load_data

def main():

    spark = get_spark_session()

    try:
        flights = load_data(
            spark, str(paths.RAW_FLIGHTS)
        )

        weather = load_data(
            spark, str(paths.RAW_WEATHER)
        )

        airports = load_airports(
            spark, str(paths.RAW_AIRPORTS)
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
