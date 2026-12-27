# Buscador de Información con Haystack (NFCorpus y BeIR)

Proyecto en Python construido con **Haystack** que separa la recuperación de información en tres pipelines independientes: **Preprocesamiento**, **Indexación** y **Recuperación y evaluación**. Usa **NFCorpus** (`BeIR/nfcorpus`) como corpus base y permite cambiar a otro dataset BeIR (por ejemplo `configs/scifact.json`) usando archivos JSON de configuración, con ejecución local por consola, scripts y notebook.

## Pipelines, modelos y métricas

1. **Preprocesamiento (`src/pipelines/preprocessing.py`)**: tokenización alfanumérica en inglés, eliminación de stopwords y stemming opcional con Porter (`--stem` / `--no-stem`).
2. **Indexación (`src/pipelines/indexing.py`)**: construye el índice invertido (`InvertedIndexArtifact`) y guarda los documentos en `InMemoryDocumentStore`.
3. **Recuperación y evaluación (`src/pipelines/retrieval.py`)**: ejecuta consultas con tres modelos y calcula métricas sobre los `qrels`:
   - **Modelos**: `jaccard` (Binaria de Jaccard), `tfidf` (Vectorial con similitud coseno) y `bm25` (Probabilístico con `k1=1.5`, `b=0.75`).
   - **Métricas**: `P@10`, `R@10` y `NDCG@10`.

## Instalación rápida

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Ejecución por CLI (`src.cli`) y scripts (`scripts/`)

### 1. Ejecutar cada pipeline por separado

```bash
python -m src.cli preprocess --config configs/nfcorpus.json
python -m src.cli index --config configs/nfcorpus.json
python -m src.cli retrieve --config configs/nfcorpus.json --model bm25
```

También se pueden usar los scripts individuales:

```bash
python scripts/run_preprocessing.py --config configs/nfcorpus.json
python scripts/run_indexing.py --config configs/nfcorpus.json
python scripts/run_retrieval.py --config configs/nfcorpus.json --model all
```

### 2. Ejecutar todo de extremo a extremo

```bash
python -m src.cli run-all --config configs/nfcorpus.json --model all
# o con script:
python scripts/run_all.py --config configs/nfcorpus.json --model all
```

### 3. Consulta puntual y cambio de corpus BeIR

```bash
# Consulta individual con top 5
python -m src.cli retrieve --config configs/nfcorpus.json --model bm25 --top-k 5 --query "statins and breast cancer"

# Cambiar de corpus a SciFact sin tocar el código de los pipelines
python -m src.cli run-all --config configs/scifact.json --model all
```

Los resultados se guardan en `.pipeline_artifacts/` (`preprocessed_docs.json`, `document_store.json`, `index_artifact.json`, `results_<modelo>.json` y `results.json`).

## Notebook y pruebas automatizadas

- **Notebook**: abre y ejecuta `examen_haystack.ipynb` para ver paso a paso los tres pipelines, la comparación de los tres modelos en NFCorpus y el cambio de corpus a SciFact.
- **Pruebas**: ejecuta toda la suite con `pytest`:

```bash
pytest -q
```

## Estructura del proyecto

```text
configs/
  nfcorpus.json               # configuración por defecto (NFCorpus)
  scifact.json                # segundo corpus BeIR (SciFact)
src/
  config.py                   # dataclasses de configuración JSON
  data.py                     # carga de datasets BeIR (HF o local_dir)
  artifacts.py                # lectura/escritura de artefactos y resultados
  cli.py                      # interfaz de línea de comandos
  components/                 # componentes Haystack (preprocesador, índice, modelos, evaluador)
  pipelines/                  # los 3 pipelines independientes en Haystack
scripts/                      # runners directos para cada pipeline y flujo completo
tests/                        # pruebas unitarias y de integración con pytest
examen_haystack.ipynb         # notebook ejecutable de demostración
```
