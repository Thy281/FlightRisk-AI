# %%
import os
import subprocess
import sys

from pyspark.sql import SparkSession

def get_spark_session(
    app_name: str = "FlightRisk"
) -> SparkSession:
    if sys.platform == "darwin" and not os.environ.get("JAVA_HOME"):
        java_home = subprocess.run(
            ["/usr/libexec/java_home", "-v", "21"],
            capture_output=True,
            text=True,
            check=False,
        )
        if java_home.returncode == 0 and java_home.stdout.strip():
            os.environ["JAVA_HOME"] = java_home.stdout.strip()

    return (
        SparkSession.builder
        .appName(app_name)
        .master("local[4]")
        .config("spark.driver.memory", "6g")
        .config("spark.sql.shuffle.partitions", "64")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
# %%
