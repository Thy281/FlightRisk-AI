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

```bash
python main.py                      # todas as etapas
python main.py integrate features   # só as etapas indicadas
```

| # | Etapa | Código | Lê | Grava |
|---|---|---|---|---|
| 1 | `clean` | `src/data/cleaning.py` | `data/raw/` | `data/interim/` |
| 2 | `integrate` | `src/data/integration.py` | `data/interim/` | `data/processed/abt/` |
| 3 | `features` | `src/features/engineering.py` | `data/processed/abt/` | `data/processed/features/` |

## Estrutura

```
src/         só funções; nada executa ao importar
main.py      executa as etapas em ordem
notebooks/   inspeção e gráficos; não grava dados
  01_eda_raw.py         dados brutos
  02_join_checks.py     cobertura de aeroportos, fuso e join de clima
  03_feature_checks.py  features extraídas do METAR
```

## Treinamento e MLflow

Após gerar as features, execute o treinamento de classificação com uma data de corte explícita:

```bash
.venv/bin/python src/models/traning/train.py --model logistic_regression --test-start 2025-03-01
```

Voos anteriores à data de corte entram no treino; voos a partir dela entram no teste. O pré-processamento é ajustado apenas no treino. Os dois conjuntos precisam conter as classes 0 e 1.

Use `--model random_forest`, `--model naive_bayes`, `--model gbt` ou `--model all` para os outros classificadores. Cada modelo gera uma execução no experimento `FlightRisk-Cancellation`.

O MLflow registra `f1`, `recall` e `precision` da classe 1 (cancelamento), `roc_auc` (área sob a curva ROC), `pr_auc`, contagens da matriz de confusão, hiperparâmetros, datas e tamanho dos conjuntos, atributos e o pipeline completo. Quando nenhuma previsão é positiva, precision e F1 são registrados como zero. ROC AUC usa os escores do modelo, não as classes previstas.

Por padrão, o tracking usa `mlflow.db` na raiz do projeto. `--tracking-uri` ou a variável `MLFLOW_TRACKING_URI` permitem usar outro servidor. Para consultar as execuções locais, rode na raiz:

```bash
.venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```

Abra http://127.0.0.1:5001. O teste deve ser usado para a avaliação final; para escolher hiperparâmetros, separe uma validação temporal dentro do treino.

## Testes

```bash
pytest
```

Os testes cobrem as regex de METAR, o join temporal (sem vazamento, uma linha por voo) e a limpeza. Eles usam dados pequenos criados em memória e não precisam dos CSV.

## Estado do projeto

- [x] Limpeza
- [x] Integração (join temporal sem vazamento)
- [x] Features de METAR
- [x] Divisão treino/teste por data
- [x] Código de treinamento baseline e avaliação com MLflow (validado com dados pequenos)

## Notebooks

Para abrir o JupyterLab:

```bash
.venv/bin/jupyter lab
```

No VS Code, selecione `.venv/bin/python` como interpretador. Os arquivos com `# %%` executam como células.
