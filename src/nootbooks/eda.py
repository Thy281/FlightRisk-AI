# %%
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from pyspark.sql import DataFrame, SparkSession, functions as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config.spark import get_spark_session
from src.data.ingestion import load_data

DATASETS = {
    "Voos": PROJECT_ROOT / "data" / "raw" / "flights" / "flights.csv",
    "Clima": PROJECT_ROOT / "data" / "raw" / "weather" / "weather.csv",
}


def count_missing_values(dataframe: DataFrame) -> dict[str, int]:
    expressions = []
    for column_name in dataframe.columns:
        quoted_name = f"`{column_name.replace('`', '``')}`"
        is_missing = F.col(quoted_name).isNull() | (F.trim(F.col(quoted_name)) == "")
        expressions.append(
            F.coalesce(
                F.sum(F.when(is_missing, 1).otherwise(0)), F.lit(0)
            ).alias(column_name)
        )

    values = dataframe.agg(*expressions).first().asDict()
    return {column_name: int(count) for column_name, count in values.items()}


def analyze_dataset(
    spark: SparkSession,
    dataset_name: str,
    file_path: Path,
) -> tuple[dict[str, int | str], pd.DataFrame]:
    dataframe = load_data(spark, str(file_path))
    row_count = dataframe.count()
    missing_counts = count_missing_values(dataframe)
    distinct_count = dataframe.dropDuplicates().count()
    duplicate_count = row_count - distinct_count
    missing_by_column = pd.DataFrame(
        [
            {"column": column_name, "missing_values": count}
            for column_name, count in missing_counts.items()
        ]
    ).sort_values("missing_values", ascending=False)

    summary = {
        "dataset": dataset_name,
        "rows": row_count,
        "columns": len(dataframe.columns),
        "duplicate_rows": duplicate_count,
        "missing_values": sum(missing_counts.values()),
        "columns_with_missing": sum(count > 0 for count in missing_counts.values()),
    }

    print(f"\n{dataset_name}: {row_count:,} linhas x {len(dataframe.columns):,} colunas")
    print(f"Linhas duplicadas além da primeira ocorrência: {duplicate_count:,}")
    print(f"Valores ausentes no total: {summary['missing_values']:,}")
    columns_with_missing = missing_by_column[
        missing_by_column["missing_values"] > 0
    ]
    if columns_with_missing.empty:
        print("Nenhum valor ausente encontrado.")
    else:
        print("Valores ausentes por coluna:")
        print(columns_with_missing.to_string(index=False))

    return summary, missing_by_column


def plot_dataset_summary(summary: pd.DataFrame) -> None:
    metrics = [
        ("rows", "Quantidade de linhas"),
        ("columns", "Quantidade de colunas"),
        ("duplicate_rows", "Linhas duplicadas"),
    ]
    figure, axes = plt.subplots(1, len(metrics), figsize=(15, 5))
    for axis, (metric, title) in zip(axes, metrics):
        sns.barplot(data=summary, x="dataset", y=metric, ax=axis, color="#4C78A8")
        axis.set_title(title)
        axis.set_xlabel("")
        axis.set_ylabel("Quantidade")
        axis.tick_params(axis="x", rotation=15)

    figure.suptitle("Dimensões e duplicatas dos dados brutos")
    figure.tight_layout()
    plt.show()


def plot_missing_values(missing_by_dataset: dict[str, pd.DataFrame]) -> None:
    figure, axes = plt.subplots(
        1, len(missing_by_dataset), figsize=(16, 7), squeeze=False
    )
    for axis, (dataset_name, missing_data) in zip(axes[0], missing_by_dataset.items()):
        top_missing = missing_data[missing_data["missing_values"] > 0].head(20)
        axis.set_title(f"Valores ausentes por coluna — {dataset_name}")
        axis.set_xlabel("Quantidade de valores ausentes")
        axis.set_ylabel("Coluna")
        if top_missing.empty:
            axis.text(0.5, 0.5, "Nenhum valor ausente", ha="center", va="center")
            axis.set_axis_off()
        else:
            sns.barplot(
                data=top_missing,
                x="missing_values",
                y="column",
                ax=axis,
                color="#F58518",
            )

    figure.tight_layout()
    plt.show()


def main() -> None:
    spark = get_spark_session("FlightRisk-EDA")
    summaries = []
    missing_by_dataset = {}

    try:
        for dataset_name, file_path in DATASETS.items():
            if not file_path.exists():
                raise FileNotFoundError(f"Arquivo não encontrado: {file_path}")
            summary, missing_data = analyze_dataset(
                spark, dataset_name, file_path
            )
            summaries.append(summary)
            missing_by_dataset[dataset_name] = missing_data
    finally:
        spark.stop()

    summary_dataframe = pd.DataFrame(summaries)
    print("\nResumo da análise:")
    print(summary_dataframe.to_string(index=False))
    plot_dataset_summary(summary_dataframe)
    plot_missing_values(missing_by_dataset)

# %%

if __name__ == "__main__":
    main()

# %%
