# %%
from pyspark.sql import SparkSession, DataFrame

def load_data(
    spark: SparkSession,
    path: str
) -> DataFrame:

    return (
        spark.read
        .option("header", True)
        .option("inferSchema", False)
        .csv(path)
    )
# %%
