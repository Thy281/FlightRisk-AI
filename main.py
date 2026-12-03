"""Executa o pipeline. Cada etapa lê a saída da anterior.

    python main.py                      # todas as etapas
    python main.py integrate features   # só as etapas indicadas
"""

import argparse

from src.config.spark import get_spark_session
from src.data import cleaning, integration
from src.features import engineering

STEPS = {
    "clean": cleaning.run,          # data/raw       -> data/interim
    "integrate": integration.run,   # data/interim   -> data/processed/abt
    "features": engineering.run,    # processed/abt  -> data/processed/features
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "steps",
        nargs="*",
        help=f"Etapas a executar: {', '.join(STEPS)}. Padrão: todas.",
    )
    selected = parser.parse_args().steps or list(STEPS)

    unknown = [name for name in selected if name not in STEPS]
    if unknown:
        parser.error(f"Etapa desconhecida: {', '.join(unknown)}")

    spark = get_spark_session()

    try:
        for name in STEPS:
            if name in selected:
                print(f"== Etapa: {name}")
                STEPS[name](spark)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
