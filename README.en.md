# Text Analysis System

[Русский](README.md) | **English**

A bilingual text analysis system for Russian and English messages based on machine learning and natural language processing (NLP).

The system identifies textual patterns associated with mental health, including presuicidal signals.

## 1. Features

- Russian and English text processing.
- Binary text classification.
- Text normalization and preprocessing.
- Numerical text feature extraction.
- Machine learning model training and comparative evaluation.
- Classification threshold selection based on target quality metrics.
- Storage of raw data, cleaned data and engineered features.
- Browser-based user interface.
- REST API for integration with external applications.

## 2. System Architecture

```mermaid
flowchart TD
    A["Raw datasets RU / EN"] --> B["Data preparation"]
    A --> C["ETL"]
    B --> C
    C --> D[("PostgreSQL: Raw")]
    C --> E[("PostgreSQL: Cleaned")]
    C --> F[("PostgreSQL: Features")]
    B --> G["Model training and evaluation"]
    G --> H["Model artifacts"]
    H -.-> I["FastAPI"]
    I <--> J["Web interface"]
```

The dashed connection represents the ongoing integration of trained models with the API.

### Main Components

| Component | Technologies |
|---|---|
| Data processing | Python, Pandas, NumPy |
| Data storage | PostgreSQL |
| ETL | Python, Psycopg |
| Offline Feature Store | PostgreSQL |
| Machine learning | Scikit-learn |
| Deep learning | PyTorch |
| Language models | Transformers, XLM-RoBERTa |
| Backend | FastAPI |
| Frontend | HTML, CSS, JavaScript |
| Containerization | Docker, Docker Compose |

## 3. Datasets and Data Provenance

Two publicly available datasets are used for model training and evaluation.

### 3.1. Russian Dataset

**Dataset for Presuicidal Signal Detection**

Author: Igor Buyanov.

Sources:

- [Hugging Face — astromis/presuicidal_signals](https://huggingface.co/datasets/astromis/presuicidal_signals)
- [Mendeley Data](https://data.mendeley.com/datasets/86v3z38dc7/1)
- [Research publication](https://astromis.github.io/assets/pdf/buyanoviplussochenkovi046.pdf)

The dataset contains Russian-language social media messages with binary annotations of presuicidal signals.

| Split | Records |
|---|---:|
| Train | 22,787 |
| Test | 9,767 |
| Total | 32,554 |

Files used:

- `train.parquet`
- `test.parquet`

**Licensing:** the Hugging Face dataset card declares MIT, while the Mendeley Data record specifies CC BY 4.0. The conditions of the original publication should be considered when using and redistributing the data.

### 3.2. English Dataset

**Mental Health Text Classification Dataset (4-Class)**

Publisher: ourafla.

Source:

- [Hugging Face — Mental Health Text Classification Dataset](https://huggingface.co/datasets/ourafla/Mental-Health_Text-Classification_Dataset)

The original dataset contains four categories:

- Normal;
- Anxiety;
- Depression;
- Suicidal.

The Suicidal category is mapped to the target class (1), while all other categories are mapped to class 0.

| Split | Records |
|---|---:|
| Train | 49,612 |
| Test | 992 |
| Total | 50,604 |

Files used:

- `mental_heath_unbanlanced.csv`
- `mental_health_combined_test.csv`

The dataset is derived from the following public sources:

- [Suicide and Depression Detection — Nikhileswar Komati](https://www.kaggle.com/datasets/nikhileswarkomati/suicide-watch)
- [Sentiment Analysis for Mental Health — Suchintika Sarkar](https://www.kaggle.com/datasets/suchintikasarkar/sentiment-analysis-for-mental-health)
- [Mental Health Detection — Murarka et al.](https://github.com/amurark/mental-health-detection)

**Licensing:** the derived dataset card declares CC BY 4.0. The licensing conditions of the original source datasets must be considered separately.

The complete datasets are not included in the Git repository. They are available through the links provided above.

## 4. Data Preparation

Data preprocessing includes:

- Exploratory data analysis.
- Missing value checks.
- Empty text removal.
- Whitespace normalization.
- Conversion of annotated emojis.
- Duplicate removal.
- Removal of conflicting annotations.
- Removal of overlapping training and test texts.
- Binary label preparation.
- Stratified training data splitting.
- Additional text feature extraction.

### Data Processing Results

| Dataset | Raw records | Cleaned records |
|---|---:|---:|
| RU | 32,554 | 32,215 |
| EN | 50,604 | 49,430 |
| **Total** | **83,158** | **81,645** |

### Machine Learning Splits

| Language | Train | Validation | Test |
|---|---:|---:|---:|
| RU | 18,006 | 4,502 | 9,707 |
| EN | 38,750 | 9,688 | 992 |
| **Total** | **56,756** | **14,190** | **10,699** |

The training, validation and test splits were checked for exact normalized text overlap within each language.

## 5. Data Storage and ETL

Data storage is implemented using PostgreSQL 16.

Three logical schemas are used.

| Schema | Table | Purpose |
|---|---|---|
| raw | messages | Original source records |
| cleaned | messages | Cleaned and labeled texts |
| features | text_features | Engineered text features |

The ETL pipeline is implemented in `src/data/etl.py`.

Key characteristics:

- CSV and Parquet data ingestion.
- Bulk loading using PostgreSQL COPY.
- Raw-to-cleaned record reconciliation.
- Preservation of experimental split assignments.
- Data integrity validation.
- Transactional loading.
- Idempotent repeated execution.

### Database Loading Results

| Table | Records |
|---|---:|
| raw.messages | 83,158 |
| cleaned.messages | 81,645 |
| features.text_features | 81,645 |
| **Total** | **246,448** |

Repeated ETL execution confirms that existing records are preserved without duplication.

## 6. Feature Store

Eight numerical features are extracted from text messages.

| Feature | Description |
|---|---|
| text_length | Number of characters |
| word_count | Number of words |
| avg_word_length | Average word length |
| exclamation_count | Number of exclamation marks |
| question_count | Number of question marks |
| digit_count | Number of digits |
| uppercase_count | Number of uppercase characters |
| emoji_count | Number of converted annotated emojis |

Features are stored in the `features.text_features` table with feature version information.

The current feature storage layer provides access to engineered features for analytics and further experiments.

## 7. Machine Learning Models

Four model families have been trained and evaluated for each language.

| Model | Approach |
|---|---|
| Logistic Regression | TF-IDF-based classification |
| Linear SVM | TF-IDF-based support vector classification |
| GRU | Recurrent neural network |
| XLM-RoBERTa | Pretrained transformer model |

A total of eight model training and evaluation experiments have been completed.

### Evaluation Metrics

- Accuracy.
- Precision.
- Recall.
- F1-score.
- ROC-AUC.
- False Positive Rate (FPR).
- Confusion Matrix.
- Inference latency.

Target performance requirements:

- Recall ≥ 0.85;
- FPR < 0.15;
- single-message processing time < 300 ms.

Classification thresholds are selected using validation data and fixed before test evaluation.

## 8. Experimental Results

### Russian Dataset

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | FPR |
|---|---:|---:|---:|---:|---:|---:|
| LR | 0.8233 | 0.4574 | 0.7051 | 0.5549 | 0.8604 | 0.1548 |
| SVM | 0.8251 | 0.4608 | 0.7051 | 0.5574 | 0.8624 | 0.1527 |
| GRU | 0.8019 | 0.4013 | 0.5455 | 0.4624 | 0.7790 | 0.1507 |
| XLM-RoBERTa | 0.8205 | 0.4487 | 0.6524 | 0.5317 | 0.8326 | 0.1483 |

### English Dataset

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | FPR |
|---|---:|---:|---:|---:|---:|---:|
| LR | 0.8589 | 0.6824 | 0.8145 | 0.7426 | 0.9086 | 0.1263 |
| SVM | 0.8538 | 0.6700 | 0.8185 | 0.7368 | 0.9091 | 0.1344 |
| GRU | 0.8407 | 0.6471 | 0.7984 | 0.7148 | 0.9008 | 0.1452 |
| **XLM-RoBERTa** | **0.9627** | **0.8981** | **0.9597** | **0.9279** | **0.9950** | **0.0363** |

XLM-RoBERTa meets both target quality requirements on the English dataset.

Logistic Regression and Linear SVM achieve the highest Recall on the Russian dataset. None of the evaluated Russian models currently satisfies both target quality requirements simultaneously.

Results should be interpreted in the context of differences between the datasets and their annotation principles.

### XLM-RoBERTa Inference Performance

Measurements were performed on an NVIDIA Tesla T4 GPU using 500 messages per language.

| Metric | RU | EN |
|---|---:|---:|
| Mean, ms | 11.46 | 12.00 |
| Median, ms | 10.65 | 11.15 |
| P95, ms | 16.75 | 16.40 |
| Maximum, ms | 23.24 | 49.83 |
| Messages processed within 300 ms | 100% | 100% |

Measurements include tokenization and model inference but exclude the complete HTTP request processing cycle.

Identical predicted classes were confirmed for both transformer models after saving and restoring their weights.

## 9. API and User Interface

The backend is implemented using FastAPI.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | User interface |
| GET | `/health` | API health status |
| POST | `/predict` | Message classification |
| POST | `/demo-result` | Demonstration response |

The browser-based interface supports language selection and arbitrary text input.

The API and user interface have been implemented. Integration of trained models for live inference is currently in progress.

## 10. Project Structure

```text
.
├── api/             # Backend
├── data/            # Datasets (local)
├── deployment/      # Containerization
├── docs/            # Documentation
├── gui/             # User interface
├── models/          # Model artifacts (local)
├── notebooks/       # Experiments
├── results/         # Model evaluation results
├── sql/             # SQL scripts
├── src/
│   ├── data/
│   │   └── etl.py
│   └── train.py
├── .dockerignore
├── .env.example
├── .gitignore
├── docker-compose.yml
├── requirements.txt
├── README.md
└── README.en.md
```

## 11. Installation and Usage

### Prerequisites

- Python 3.12.
- Docker.
- Docker Compose.

### Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install fastapi uvicorn "psycopg[binary]" python-dotenv
```

### PostgreSQL Configuration

```bash
cp .env.example .env
```

Set the PostgreSQL password in the local `.env` file.

### Start PostgreSQL

```bash
docker compose up -d postgres
docker compose ps
```

SQL scripts in the `sql/` directory are executed automatically when a new PostgreSQL volume is initialized.

### Prepare Datasets

Place the downloaded datasets in the following directories:

```text
data/raw/
├── ru_astromis/
│   ├── train.parquet
│   └── test.parquet
└── en_mental_health/
    ├── mental_heath_unbanlanced.csv
    └── mental_health_combined_test.csv
```

Run `01_data_preparation.ipynb` and `02_baseline_model.ipynb` to generate cleaned data, engineered features and fixed machine learning splits in the `data/processed/` directory.

### Run ETL

```bash
python src/data/etl.py
```

### Start the Application

```bash
python -m uvicorn api.main:app
```

User interface:

http://127.0.0.1:8000

Interactive API documentation:

http://127.0.0.1:8000/docs

The application operates in demonstration mode until live model integration is completed.

## 12. Reproducibility

The `notebooks/` directory documents data preparation, model training, parameter selection and evaluation.

Experimental results are available in executed notebooks and files in the `results/` directory.

Datasets, trained model weights, configuration secrets and local runtime artifacts are excluded from version control.

## 13. Limitations

The system performs statistical classification of text messages.

Dataset annotations are not clinical diagnoses. Classification results must not be used as the sole basis for determining an individual's mental state, establishing a medical diagnosis or making intervention decisions.

Classification quality depends on language, training data characteristics, annotation principles and the similarity between input texts and the training corpus.