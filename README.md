# FlightRisk-AI

Prevê o cancelamento de voos domésticos dos EUA **2 horas antes da partida**, com dados de voos e clima.

## Fontes de dados

| Fonte | Arquivo | Papel |
|---|---|---|
| Voos (BTS On-Time) | `data/raw/flights/flights.csv` | Tabela principal. Uma linha por voo. Contém o alvo `Cancelled`. |
| Aeroportos (OpenFlights) | `data/raw/airports/airports.dat` | Dicionário. Liga o código IATA ao fuso horário. |
| Clima (METAR) | `data/raw/weather/weather.csv` | Série temporal por estação. |

```
voos ──(IATA)──> aeroportos      : horário local -> UTC
voos ──(aeroporto + horário)──> clima : último METAR antes da previsão
```

A tabela final tem sempre uma linha por voo.

## Instalação

Os CSV brutos usam Git LFS. Sem este passo, os arquivos são só ponteiros de 134 bytes:

```bash
git lfs install
git lfs pull
```

Crie o ambiente com Python 3.11 e instale as dependências:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

O `requirements.txt` também instala o projeto em modo editável (`-e .`). Assim `from src...` funciona em scripts, notebooks e testes, de qualquer pasta.

Os caminhos de dados ficam em `src/config/paths.py`.

O PySpark 4 precisa de Java 17 ou 21. No macOS com várias versões do Java:

```bash
export JAVA_HOME=$(/usr/libexec/java_home -v 21)
```

## Ordem de execução

Execute a partir da raiz do projeto. Cada etapa lê a saída da anterior.

| # | Comando | Lê | Grava |
|---|---|---|---|
| 1 | `python src/data/cleaning.py` | `data/raw/` | `data/interim/` |
| 2 | `python src/data/integration.py` | `data/interim/` | `data/processed/abt/` |
| 3 | `python src/features/engineering.py` | `data/processed/abt/` | `data/processed/features/` |

A análise exploratória está em `notebooks/01_eda_raw.py`.

## Estado do projeto

- [x] Limpeza
- [x] Integração (join temporal sem vazamento)
- [x] Features de METAR
- [ ] Divisão treino/teste por data
- [ ] Modelo baseline e avaliação

## Notebooks

Para abrir o JupyterLab:

```bash
.venv/bin/jupyter lab
```

No VS Code, selecione `.venv/bin/python` como interpretador. Os arquivos com `# %%` executam como células.
