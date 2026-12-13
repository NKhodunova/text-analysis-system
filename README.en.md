# Text Analysis System

[Русский](README.md) | **English**

A bilingual research system for classifying Russian and English text messages. Class 1 denotes the corpus category of presuicidal signals; class 0 denotes all other messages. A model output is a statistical classification of text, not a diagnosis or an assessment of a person.

Repository: [NKhodunova/text-analysis-system](https://github.com/NKhodunova/text-analysis-system).

## 1. System architecture

```mermaid
flowchart TD
  D["RU and EN datasets"] --> E["Cleaning and ETL"]
  E --> P[("PostgreSQL: raw, cleaned, features")]
  E --> T["RU and EN training"]
  T --> M["Saved model artifacts"]
  U["Browser interface"] --> A["FastAPI"]
  M --> A
  A --> R[("Redis: predictions and features")]
  A --> F["Feature Store"]
  P --> F
  F --> R
  A --> K[("Kafka: prediction-events-ru/en")]
  K --> C["Python consumer"]
  C --> P
```

Docker Compose starts **three containers**: PostgreSQL, Redis and Kafka. FastAPI and the Kafka consumer run as separate host processes. Redis caches completed predictions and online features; the offline feature store resides in PostgreSQL. Prediction events are sent through Kafka and persisted asynchronously in PostgreSQL. See [feature store](docs/feature_store.md) and [Kafka pipeline](docs/kafka_pipeline.md).

## 2. Data and preparation

| Corpus | Source | Original records | Cleaned records | Train | Validation | Test |
|---|---|---:|---:|---:|---:|---:|
| RU | [Dataset for Presuicidal Signal Detection](https://huggingface.co/datasets/astromis/presuicidal_signals), Igor Buyanov | 32,554 | 32,215 | 18,006 | 4,502 | 9,707 |
| EN | [Mental Health Text Classification Dataset](https://huggingface.co/datasets/ourafla/Mental-Health_Text-Classification_Dataset), ourafla | 50,604 | 49,430 | 38,750 | 9,688 | 992 |

The RU source supplies binary labels. The EN source has four labels: Normal, Anxiety, Depression and Suicidal. Suicidal is mapped to class 1; the other three are mapped to class 0. The corpora have different annotation schemes, so scores and quality estimates must be interpreted separately.

Preparation checks missing and empty texts, normalizes whitespace and annotated emojis, removes duplicates and conflicting annotations, checks overlap between splits, creates binary labels and extracts numerical features. The fixed train, validation and test splits have no exact normalized-text overlap within each language. Data preparation and experimental splits are documented in the notebooks.

The RU dataset also has a [Mendeley record](https://data.mendeley.com/datasets/86v3z38dc7/1) and a [research publication](https://astromis.github.io/assets/pdf/buyanoviplussochenkovi046.pdf). The Hugging Face card declares MIT, while Mendeley states CC BY 4.0; consult the original terms before redistributing data. The derived EN dataset card declares CC BY 4.0, and the licenses of its underlying sources require separate review.

**Large files:** datasets and saved model artifacts are excluded from Git and the submission archive. The copies used in this project are in the [project Google Drive folder](https://drive.google.com/drive/folders/1knU_zeaRerTrOn41_27dCa9PkgEHPon6?usp=sharing). Download `data/` and `models/` into the repository root, preserving names and directory structure.

## 3. Storage, ETL and feature store

PostgreSQL 16 holds `raw.messages` (83,158 records), `cleaned.messages` (81,645) and `features.text_features` (81,645). `src/data/etl.py` loads CSV/Parquet inputs with PostgreSQL COPY, preserves split assignments, validates integrity and can be rerun without duplicating or overwriting existing records.

The eight numerical features are `text_length`, `word_count`, `avg_word_length`, `exclamation_count`, `question_count`, `digit_count`, `uppercase_count` and `emoji_count`. The offline feature store holds versioned features in PostgreSQL. For an online request, the application checks Redis, then PostgreSQL, then computes and stores missing features. A separate Redis key caches the completed model response. The API reports the feature source and version.

## 4. Models, thresholds and evaluation

The initial comparison trained Logistic Regression, Linear SVM, GRU and XLM-RoBERTa for each language. Additional RU experiments evaluated TF-IDF and numerical features, Conversational RuBERT and a weighted SVM + Conversational RuBERT ensemble. An additional EN study in [`notebooks/17_en_all_4_models_feature_engineered.ipynb`](notebooks/17_en_all_4_models_feature_engineered.ipynb) repeated the four-model comparison using `mental_heath_feature_engineered.csv` and a stratified 70/15/15 Train/Validation/Test split (`random_state=42`). This is a separate dataset experiment, not a replacement for the deployed EN model.

**Models used by the application:** RU uses Linear SVM (word and character TF-IDF plus eight numerical features) and Conversational RuBERT with weights 0.45/0.55. EN uses XLM-RoBERTa. These deployed configurations differ from some of the earlier models listed in the comparative notebooks.

The evaluation reports accuracy, precision, recall, F1, ROC-AUC, FPR, confusion matrices and inference latency. The project targets recall ≥ 85%, FPR < 15% and under 300 ms per message. Threshold candidates are evaluated on **Validation** using the ROC curve. Among candidates with FPR < 15%, the threshold maximizing recall is selected and fixed before the final test assessment. FPR is `FP / (FP + TN)`; recall is `TP / (TP + FN)`.

| Deployed configuration, Validation | Threshold | Recall | FPR | Precision | F1 |
|---|---:|---:|---:|---:|---:|
| RU: SVM + Conversational RuBERT | 0.426221 | 79.38% | 14.96% | 48.51% | 60.22% |
| EN: XLM-RoBERTa | 0.120335 | 94.02% | 14.96% | 64.73% | 76.67% |

On the additional feature-engineered EN dataset, XLM-RoBERTa achieved Validation ROC-AUC **0.9597**, Recall **95.42%**, FPR **14.96%**, and threshold **0.244003**; on Test, ROC-AUC **0.9554**, Recall **94.58%**, FPR **15.90%**. The Test FPR requirement was not met, so the existing EN deployment remains unchanged. Results from the two EN datasets must not be directly compared.

The RU threshold applies to an ensemble **score**, not a probability. The EN threshold applies to the XLM-RoBERTa probability. Their numerical values are not comparable. The recall target is met on EN Validation, but not RU Validation.

Earlier single-model **Test** results are retained in the executed notebooks and `results/`. Do not mix those Test results with the deployed configurations' Validation figures above. Transformer latency measured on a Tesla T4 excludes the full HTTP request cycle; the first local request also loads model weights and is slower.

RU error analysis found false positives in some neutral messages containing forms of “устал” (“tired”). On Validation, 9 of 13 class-0 messages with that word form were classified as class 1. Five authored neutral “устал” examples were also classified as class 1 by the ensemble. These small slices demonstrate a specific error pattern, not its general population rate. Reweighting was tested; limited context augmentation is documented as a diagnostic experiment. Neither changes the deployed model.

## 5. API and interface

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Browser interface |
| GET | `/health` | API status |
| POST | `/predict` | RU or EN prediction |
| GET | `/model-metrics/{language}` | Deployed model's Validation metrics |

The interface selects a language, accepts text and displays the score, threshold, predicted class, feature source, processing time and Validation metrics. The API performs real model inference when the local artifacts are present. Repeated identical requests can be served by the Redis prediction cache. A Kafka consumer records prediction events in PostgreSQL.

## 6. Run locally

Requirements: Python 3.12, Docker and Docker Compose. Place the downloaded `data/` and `models/` folders at the repository root. Supply the PostgreSQL password in the local `.env` file; never commit that file.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
docker compose config -q
docker compose up -d postgres redis kafka
docker compose ps
```

The SQL scripts initialize a **new** PostgreSQL volume. Create Kafka topics as described in [docs/kafka_pipeline.md](docs/kafka_pipeline.md). Run the consumer and the API in separate terminals with the virtual environment active:

```bash
python -m streaming.consumer
```

```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open the [interface](http://127.0.0.1:8000) or [interactive API docs](http://127.0.0.1:8000/docs). To rebuild the processed data, run `01_data_preparation.ipynb` and `02_baseline_model.ipynb`, then `python src/data/etl.py`. Training and diagnostic experiments are in `notebooks/`; evaluation artifacts are in `results/`.

## 7. Automated tests and reproducibility

The `pytest` suite covers FastAPI routes, both predictors, the prediction cache, the Feature Store, Kafka producer/consumer logic, boundary cases and the training pipeline `src/train.py`. The last verified local run completed **80 tests successfully, with 0 failures and 0 skips**, including the optional real EN-model smoke test. Statement coverage for `src/`, `api/` and `streaming/` was **89% (360 of 406 executable lines)** as measured by `coverage.py`.

The EN-model smoke test requires locally installed model artifacts and is enabled using `RUN_MODEL_SMOKE=1`:

```bash
RUN_MODEL_SMOKE=1 python -m coverage run --source=src,api,streaming -m pytest tests -q
python -m coverage report -m
```

Without the downloaded EN weights, the optional smoke test is skipped. Further architecture and research notes are available in [`docs/project_explanatory_note.md`](docs/project_explanatory_note.md).

## 8. Submission and limitations

The training corpora and model weights are distributed through the [project Drive folder](https://drive.google.com/drive/folders/1knU_zeaRerTrOn41_27dCa9PkgEHPon6?usp=sharing). Keep `data/`, `models/`, `.venv/`, `__pycache__/`, `.git/`, local `.env` and temporary files out of the source archive; the learning platform has a **50 MB** upload limit. Upload the presentation separately.

This system classifies text statistically. Dataset labels are not clinical diagnoses. Individual predictions can be wrong and must not be used alone to diagnose a person or decide on an intervention. Quality depends on language, source data, annotation and similarity to training messages.
