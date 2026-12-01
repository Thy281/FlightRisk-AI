# FlightRisk-AI

Ambiente local de Machine Learning com Python 3.11, PySpark, MLflow, bibliotecas de NLP e Jupyter.

Crie o ambiente com Python 3.11 e instale as dependências:

```bash
/opt/homebrew/bin/python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Para abrir o JupyterLab:

```bash
.venv/bin/jupyter lab
```

No VS Code, selecione `.venv/bin/python` como interpretador e kernel dos notebooks. Para usar o PySpark localmente, selecione Java 21 se a máquina tiver várias versões do Java:

```bash
export JAVA_HOME=$(/usr/libexec/java_home -v 21)
```

Os modelos de idioma do spaCy e os recursos do NLTK devem ser baixados conforme a necessidade da análise.
