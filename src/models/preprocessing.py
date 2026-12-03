# %%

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

from pyspark.ml.feature import (
    Imputer,
    OneHotEncoder,
    SQLTransformer,
    StringIndexer,
    VectorAssembler,
)

from pyspark.sql import DataFrame, SparkSession

from src.config import feature_config

PROJECT_ROOT = project_root
FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "features"

FEATURES_COL = "features"

# %%

def load_features(
    spark: SparkSession,
    path: str | Path = FEATURES_PATH,
) -> DataFrame:
    # Lê o Parquet produzido pelo engineering.py, sem iniciar o treino.
    return spark.read.parquet(str(path))


def build_preprocessing_stages(config=feature_config):
    # Cria uma nova sequência de estágios para cada estimador.
    indexed_cols = [f"{col}_idx" for col in config.CATEGORICAL_COLS]
    encoded_cols = [f"{col}_ohe" for col in config.CATEGORICAL_COLS]
    imputed_cols = [f"{col}_imputed" for col in config.NUMERIC_COLS]
    flag_cols = [f"{col}_missing" for col in config.MISSING_FLAG_INPUTS]

    flag_expressions = ", ".join(
        f"CASE WHEN `{col}` IS NULL OR isnan(CAST(`{col}` AS DOUBLE)) "
        f"THEN 1.0 ELSE 0.0 END AS `{flag}`"
        for col, flag in zip(config.MISSING_FLAG_INPUTS, flag_cols)
    )
    missing_flags = SQLTransformer(
        statement=f"SELECT *, {flag_expressions} FROM __THIS__",
    )
    imputer = Imputer(
        inputCols=list(config.NUMERIC_COLS),
        outputCols=imputed_cols,
        strategy="median",
    )
    indexer = StringIndexer(
        inputCols=list(config.CATEGORICAL_COLS),
        outputCols=indexed_cols,
        handleInvalid="keep",
    )
    encoder = OneHotEncoder(
        inputCols=indexed_cols,
        outputCols=encoded_cols,
        handleInvalid="keep",
        dropLast=False,
    )
    assembler = VectorAssembler(
        inputCols=imputed_cols + flag_cols + encoded_cols,
        outputCol=FEATURES_COL,
        handleInvalid="error",
    )
    return [missing_flags, imputer, indexer, encoder, assembler]
