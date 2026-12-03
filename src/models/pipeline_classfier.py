# %%
# Pipeline de classificação de cancelamentos (0 ou 1).

import sys
from pathlib import Path

# Localiza a raiz antes de importar módulos do próprio projeto.
project_root = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
while project_root != project_root.parent:
    if (project_root / "src" / "config" / "spark.py").is_file():
        break
    project_root = project_root.parent

if not (project_root / "src" / "config" / "spark.py").is_file():
    raise ImportError("Raiz do FlightRisk-AI não encontrada. Abra o projeto no VS Code.")

if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from pyspark.ml import Pipeline
from pyspark.ml.classification import (
    GBTClassifier,
    LogisticRegression,
    NaiveBayes,
    RandomForestClassifier,
)

from src.config import feature_config
from src.models.preprocessing import FEATURES_COL, build_preprocessing_stages
from src.models.preprocessing import load_features as load_features

LABEL_COL = "Cancelled"
CLASSIFIER_MODELS = (
    "logistic_regression",
    "random_forest",
    "naive_bayes",
    "gbt",
)

# %%

def build_pipeline(model_name: str = "logistic_regression") -> Pipeline:
    # Cria um pipeline não ajustado. Execute .fit() apenas no treino.

    name = model_name.strip().lower()
    params = {"featuresCol": FEATURES_COL, "labelCol": LABEL_COL}

    if name == "logistic_regression":
        classifier = LogisticRegression(
            **params,
            family="binomial",
            maxIter=30,
            regParam=0.01,
        )

    elif name == "random_forest":
        classifier = RandomForestClassifier(
            **params,
            numTrees=30,
            maxDepth=6,
            seed=42,
        )

    elif name == "naive_bayes":
        classifier = NaiveBayes(**params, modelType="gaussian")

    elif name == "gbt":
        classifier = GBTClassifier(
            **params,
            maxIter=30,
            maxDepth=4,
            seed=42,
        )

    else:
        options = ", ".join(CLASSIFIER_MODELS)
        raise ValueError(f"Classificador desconhecido: {model_name!r}. Opções: {options}")

    return Pipeline(
        stages=[
            *build_preprocessing_stages(feature_config),
            classifier,
        ],
    )

# %%
