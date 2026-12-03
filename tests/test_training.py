from datetime import date

import mlflow
import mlflow.spark
import pytest
from mlflow import MlflowClient
from pyspark.ml.linalg import Vectors

from src.config.feature_config import CATEGORICAL_COLS, NUMERIC_COLS
from src.models.traning.train import evaluate_binary, temporal_split, train_classifier


def feature_frame(spark):
    rows = []
    for day in range(1, 13):
        label = float(day % 2)
        rows.append({
            **{column: float(day) for column in NUMERIC_COLS},
            **{column: "AAA" if label else "BBB" for column in CATEGORICAL_COLS},
            "FlightDate": date(2025, 1, day),
            "Cancelled": label,
        })
    return spark.createDataFrame(rows)


def test_temporal_split_keeps_cutoff_in_test(spark):
    train, test = temporal_split(feature_frame(spark), "2025-01-09")
    assert train.count() == 8
    assert test.count() == 4
    assert max(row.FlightDate for row in train.select("FlightDate").collect()) < date(2025, 1, 9)
    assert min(row.FlightDate for row in test.select("FlightDate").collect()) == date(2025, 1, 9)


def test_metrics_measure_cancelled_class(spark):
    rows = [
        (1.0, 1.0, Vectors.dense([-0.9, 0.9])),
        (0.0, 1.0, Vectors.dense([-0.8, 0.8])),
        (1.0, 0.0, Vectors.dense([-0.7, 0.7])),
        (0.0, 0.0, Vectors.dense([-0.2, 0.2])),
        (0.0, 0.0, Vectors.dense([-0.1, 0.1])),
    ]
    metrics = evaluate_binary(spark.createDataFrame(rows, ["Cancelled", "prediction", "rawPrediction"]))
    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["f1"] == pytest.approx(0.5)
    assert metrics["roc_auc"] == pytest.approx(5 / 6)
    assert metrics["true_negatives"] == 2


def test_training_logs_metrics_and_reloadable_pipeline(spark, tmp_path):
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    client = MlflowClient(tracking_uri=tracking_uri)
    client.create_experiment("training-test", artifact_location=(tmp_path / "artifacts").as_uri())
    df = feature_frame(spark)
    run_id, metrics = train_classifier(
        df,
        test_start="2025-01-09",
        tracking_uri=tracking_uri,
        experiment_name="training-test",
    )
    run = client.get_run(run_id)
    assert run.info.status == "FINISHED"
    assert run.data.params["train_rows"] == "8"
    assert run.data.params["test_rows"] == "4"
    for key in ("f1", "recall", "precision", "roc_auc"):
        assert run.data.metrics[key] == pytest.approx(metrics[key])
    restored = mlflow.spark.load_model(f"runs:/{run_id}/model")
    assert restored.transform(df).select("prediction").count() == 12


def test_training_rejects_single_class_test(spark, tmp_path):
    with pytest.raises(ValueError, match="duas classes"):
        train_classifier(
            feature_frame(spark),
            test_start="2025-01-12",
            tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        )
