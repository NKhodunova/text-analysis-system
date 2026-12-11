from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field


PROJECT_DIR = Path(__file__).resolve().parent.parent
GUI_DIR = PROJECT_DIR / "gui"

app = FastAPI(
    title="Text Risk Analyzer",
    description="Исследовательская система анализа текстовых сообщений",
    version="0.2.0"
)

app.mount(
    "/static",
    StaticFiles(directory=GUI_DIR),
    name="static"
)


class PredictionRequest(BaseModel):
    language: Literal["ru", "en"]
    text: str = Field(min_length=1, max_length=10000)


class DemoRequest(BaseModel):
    language: Literal["ru", "en"]


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(GUI_DIR / "index.html")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "models_loaded": False,
        "message": "API is running. Models are not connected yet."
    }


@app.post("/predict")
def predict(request: PredictionRequest):
    text = request.text.strip()

    if not text:
        raise HTTPException(
            status_code=422,
            detail="Текст сообщения не может быть пустым."
        )

    return {
        "status": "not_ready",
        "language": request.language,
        "characters": len(text),
        "message": "Модель пока не подключена. Классификация не выполнялась."
    }


@app.post("/demo-result")
def demo_result(request: DemoRequest):

    if request.language == "ru":
        return {
            "mode": "demo",
            "language": "ru",
            "probability": 0.72,
            "threshold": 0.593845,
            "predicted_class": 1,
            "class_label": "Целевой класс (1)",
            "message": "Условный пример превышения порога классификации."
        }

    return {
        "mode": "demo",
        "language": "en",
        "probability": None,
        "threshold": None,
        "predicted_class": None,
        "class_label": "Не определён",
        "message": "Для английской модели порог ещё не установлен."
    }