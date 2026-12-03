# %%
import argparse
import os
import sys
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import mlflow
import mlflow.spark
import pyspark
from mlflow.models import infer_signature
from pyspark import StorageLevel
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.sql import DataFrame, functions as F

from src.config.feature_config import CATEGORICAL_COLS, NUMERIC_COLS
from src.config.spark import get_spark_session
from src.models.pipeline_classfier import CLASSIFIER_MODELS, LABEL_COL, build_pipeline
from src.models.preprocessing import FEATURES_PATH, load_features

FEATURE_COLS = [*CATEGORICAL_COLS, *NUMERIC_COLS]
DEFAULT_TRACKING_URI = f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"

# %%

def temporal_split(df: DataFrame, test_start: str) -> tuple[DataFrame, DataFrame]:
    cutoff = date.fromisoformat(test_start)
    required = ["FlightDate", LABEL_COL, *FEATURE_COLS]
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"Colunas ausentes: {', '.join(missing)}")

    prepared = df.select(*required).withColumn(
        "FlightDate", F.to_date("FlightDate")
    ).withColumn(LABEL_COL, F.col(LABEL_COL).cast("double"))
    invalid = prepared.filter(
        F.col("FlightDate").isNull()
        | F.col(LABEL_COL).isNull()
        | ~F.col(LABEL_COL).isin(0.0, 1.0)
    )
    if invalid.limit(1).count():
        raise ValueError("FlightDate deve ser válida e Cancelled deve conter apenas 0 ou 1.")

    return (
        prepared.filter(F.col("FlightDate") < F.lit(cutoff)),
        prepared.filter(F.col("FlightDate") >= F.lit(cutoff)),
    )


def summarize_split(df: DataFrame, name: str) -> dict:
    rows = df.groupBy(LABEL_COL).agg(
        F.count("*").alias("rows"),
        F.min("FlightDate").alias("start"),
        F.max("FlightDate").alias("end"),
    ).collect()
    if {row[LABEL_COL] for row in rows} != {0.0, 1.0}:
        raise ValueError(f"O conjunto {name} precisa conter voos das duas classes (0 e 1).")
    counts = {int(row[LABEL_COL]): row["rows"] for row in rows}
    return {
        "rows": sum(counts.values()),
        "cancelled": counts[1],
        "not_cancelled": counts[0],
        "start": str(min(row["start"] for row in rows)),
        "end": str(max(row["end"] for row in rows)),
    }


def evaluate_binary(predictions: DataFrame) -> dict[str, float]:
    actual = F.col(LABEL_COL)
    predicted = F.col("prediction")
    counts = predictions.agg(
        F.count_if((actual == 1) & (predicted == 1)).alias("tp"),
        F.count_if((actual == 0) & (predicted == 1)).alias("fp"),
        F.count_if((actual == 1) & (predicted == 0)).alias("fn"),
        F.count_if((actual == 0) & (predicted == 0)).alias("tn"),
    ).first().asDict()
    tp, fp, fn, tn = (counts[key] for key in ("tp", "fp", "fn", "tn"))
    if tp + fn == 0 or tn + fp == 0:
        raise ValueError("A avaliação ROC requer exemplos das duas classes.")

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    evaluator = BinaryClassificationEvaluator(
        labelCol=LABEL_COL,
        rawPredictionCol="rawPrediction",
        metricName="areaUnderROC",
    )
    return {
        "f1": f1,
        "recall": recall,
        "precision": precision,
        "roc_auc": evaluator.evaluate(predictions),
        "pr_auc": evaluator.setMetricName("areaUnderPR").evaluate(predictions),
        "true_positives": float(tp),
        "false_positives": float(fp),
        "false_negatives": float(fn),
        "true_negatives": float(tn),
    }


def train_classifier(
    df: DataFrame,
    *,
    test_start: str,
    model_name: str = "logistic_regression",
    tracking_uri: str | None = None,
    experiment_name: str = "FlightRisk-Cancellation",
) -> tuple[str, dict[str, float]]:
    pipeline = build_pipeline(model_name)
    train, test = temporal_split(df, test_start)
    train.persist(StorageLevel.MEMORY_AND_DISK)
    test.persist(StorageLevel.MEMORY_AND_DISK)
    predictions = None
    try:
        summary = {
            "train": summarize_split(train, "treino"),
            "test": summarize_split(test, "teste"),
        }
        uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI") or DEFAULT_TRACKING_URI
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(experiment_name)

        with mlflow.start_run(run_name=f"{model_name}-{test_start}") as run:
            mlflow.set_tags({"task": "cancellation_classification", "positive_class": "1"})
            mlflow.log_params({
                "model_name": model_name,
                "label_col": LABEL_COL,
                "split_strategy": "chronological",
                "test_start": test_start,
                "train_rows": summary["train"]["rows"],
                "test_rows": summary["test"]["rows"],
                "train_cancelled": summary["train"]["cancelled"],
                "test_cancelled": summary["test"]["cancelled"],
            })
            estimator = pipeline.getStages()[-1]
            mlflow.log_params({
                f"model.{param.name}": value
                for param, value in estimator.extractParamMap().items()
            })
            mlflow.log_dict(summary, "data_split.json")
            mlflow.log_dict({
                "categorical": list(CATEGORICAL_COLS),
                "numeric": list(NUMERIC_COLS),
            }, "features.json")

            model = pipeline.fit(train)
            predictions = model.transform(test).persist(StorageLevel.MEMORY_AND_DISK)
            metrics = evaluate_binary(predictions)
            mlflow.log_metrics(metrics)
            mlflow.spark.log_model(
                spark_model=model,
                artifact_path="model",
                signature=infer_signature(
                    train.select(*FEATURE_COLS), predictions.select("prediction")
                ),
                pip_requirements=[f"pyspark=={pyspark.__version__}"],
            )
            run_id = run.info.run_id
            print(f"MLflow run: {run_id}")
            print(f"Treino: {summary['train']['rows']} | Teste: {summary['test']['rows']}")
            for name in ("f1", "recall", "precision", "roc_auc", "pr_auc"):
                print(f"{name}: {metrics[name]:.4f}")
            return run_id, metrics
    finally:
        if predictions is not None:
            predictions.unpersist()
        train.unpersist()
        test.unpersist()


def main() -> None:
    parser = argparse.ArgumentParser(description="Treina classificadores e registra resultados no MLflow.")
    parser.add_argument("--model", choices=[*CLASSIFIER_MODELS, "all"], default="logistic_regression")
    parser.add_argument("--test-start", required=True, help="Primeira data do teste, no formato YYYY-MM-DD.")
    parser.add_argument("--features-path", type=Path, default=FEATURES_PATH)
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument("--experiment", default="FlightRisk-Cancellation")
    args = parser.parse_args()
    try:
        date.fromisoformat(args.test_start)
    except ValueError:
        parser.error("--test-start deve estar no formato YYYY-MM-DD.")

    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    spark = get_spark_session("FlightRisk-Training")
    try:
        df = load_features(spark, args.features_path)
        models = CLASSIFIER_MODELS if args.model == "all" else (args.model,)
        for model_name in models:
            train_classifier(
                df,
                test_start=args.test_start,
                model_name=model_name,
                tracking_uri=args.tracking_uri,
                experiment_name=args.experiment,
            )
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
