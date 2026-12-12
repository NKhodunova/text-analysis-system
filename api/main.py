import csv
from pathlib import Path
from time import perf_counter
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.models.prediction_cache import cache_prediction, get_cached_prediction
from src.models.feature_store import FEATURE_VERSION, get_features
from src.models.predictor_en import EN_DIR, load_english_model, predict_english
from src.models.predictor_ru import ENSEMBLE_DIR, load_russian_models, predict_russian
from streaming.producer import publish_prediction_event


PROJECT_DIR = Path(__file__).resolve().parent.parent
GUI_DIR = PROJECT_DIR / "gui"

app = FastAPI(
    title="Text Risk Analyzer",
    description="Исследовательская система анализа текстовых сообщений",
    version="0.4.0",
)

app.mount("/static", StaticFiles(directory=GUI_DIR), name="static")


class PredictionRequest(BaseModel):
    language: Literal["ru", "en"]
    text: str = Field(min_length=1, max_length=10000)


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(GUI_DIR / "index.html")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "available_languages": ["ru", "en"],
        "models_loaded": (
            load_english_model.cache_info().currsize > 0
            and load_russian_models.cache_info().currsize > 0
        ),
        "message": "Модели загружаются при первом запросе на соответствующем языке.",
    }


@app.get("/model-metrics/{language}")
def model_metrics(language: Literal["ru", "en"]):
    """Return the validation metrics saved for the deployed model."""
    if language == "ru":
        path = ENSEMBLE_DIR / "svm_rubert_validation_metrics.csv"
        model_name = "SVM_RuBERT_ensemble"
    else:
        path = EN_DIR / "xlm_roberta_en_validation_metrics.csv"
        model_name = "XLM-RoBERTa EN"

    if not path.is_file():
        raise HTTPException(status_code=503, detail=f"Файл метрик не найден: {path.name}")

    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))

    if language == "ru":
        row = next((item for item in rows if item["model"] == model_name), None)
    else:
        row = rows[0] if len(rows) == 1 else None
    if row is None:
        raise HTTPException(status_code=503, detail="Строка метрик модели не найдена.")

    # Английский CSV использует заглавные имена столбцов, русский — строчные.
    columns = (
        {"recall": "recall", "fpr": "fpr", "precision": "precision", "f1": "f1"}
        if language == "ru"
        else {"recall": "Recall", "fpr": "FPR", "precision": "Precision", "f1": "F1"}
    )
    return {
        "language": language,
        "model": model_name,
        "split": "Validation",
        "recall": float(row[columns["recall"]]),
        "fpr": float(row[columns["fpr"]]),
        "precision": float(row[columns["precision"]]),
        "f1": float(row[columns["f1"]]),
        "source": path.name,
    }


@app.post("/predict")
def predict(request: PredictionRequest):
    text = request.text.strip()
    if not text:
        raise HTTPException(
            status_code=422,
            detail="Текст сообщения не может быть пустым.",
        )

    start = perf_counter()
    model_dir = ENSEMBLE_DIR if request.language == "ru" else EN_DIR
    model_version = f"{model_dir.name}:features-{FEATURE_VERSION}"
    cached = get_cached_prediction(request.language, model_version, text)
    cache_hit = cached is not None

    if cache_hit:
        prediction = cached["prediction"]
        features = cached["features"]
        feature_source = "prediction_cache"
    else:
        features, feature_source = get_features(request.language, text)
        if request.language == "ru":
            prediction = predict_russian(text, features=features)
        else:
            prediction = predict_english(text)
        cache_prediction(request.language, model_version, text, prediction, features)

    processing_ms = (perf_counter() - start) * 1000

    response = {
        "status": "ok",
        "language": request.language,
        "characters": len(text),
        "model": prediction["model"],
        "score": prediction["score"],
        "threshold": prediction["threshold"],
        "predicted_class": prediction["predicted_class"],
        "processing_ms": processing_ms,
        "cache_hit": cache_hit,
        "feature_source": feature_source,
        "features": features,
        "class_label": (
            "Категория «пресуицидальные сигналы» (класс 1)"
            if prediction["predicted_class"] == 1
            else "Не отнесено к категории «пресуицидальные сигналы» (класс 0)"
        ),
        "message": f"Классификация выполнена моделью {prediction['model']}.",
    }
    publish_prediction_event(response)
    return response
