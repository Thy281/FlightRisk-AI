"""Caminhos do projeto. Mude aqui e todas as etapas acompanham."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA = PROJECT_ROOT / "data"

# Dados brutos (imutáveis)
RAW_FLIGHTS = DATA / "raw" / "flights"
RAW_WEATHER = DATA / "raw" / "weather"
RAW_AIRPORTS = DATA / "raw" / "airports"

# Dados limpos, uma pasta por fonte
INTERIM_FLIGHTS = DATA / "interim" / "flights"
INTERIM_WEATHER = DATA / "interim" / "weather"
INTERIM_AIRPORTS = DATA / "interim" / "airports"

# Tabelas prontas para análise e modelagem
ABT = DATA / "processed" / "abt"
FEATURES = DATA / "processed" / "features"
