"""Inference for the saved Russian SVM + Conversational RuBERT ensemble."""

import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix, hstack
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from src.models.text_features import numeric_features, prepare_text


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUBERT_DIR = PROJECT_ROOT / "models/rubert/ru_20261211_135126"
ENSEMBLE_DIR = (
    PROJECT_ROOT
    / "models/svm_rubert_ensemble/ru_20261211_142957_315047"
)


@lru_cache(maxsize=1)
def load_russian_models():
    """Restore the SVM, RuBERT and their saved ensemble parameters once."""
    svm = joblib.load(PROJECT_ROOT / "models/svm_ru_extended.joblib")
    ensemble = joblib.load(ENSEMBLE_DIR / "ensemble_ru_svm_rubert.joblib")
    experiment = json.loads(
        (RUBERT_DIR / "rubert_ru_experiment_config.json").read_text(
            encoding="utf-8"
        )
    )
    tokenizer = AutoTokenizer.from_pretrained(RUBERT_DIR, local_files_only=True)
    config = AutoConfig.from_pretrained(RUBERT_DIR, local_files_only=True)
    model = AutoModelForSequenceClassification.from_config(config)
    state = torch.load(RUBERT_DIR / "rubert_ru.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    del state
    model.eval()

    assert ensemble["score_order"] == ["svm_decision_function", "rubert_logits"]
    return svm, ensemble, tokenizer, model, int(experiment["max_length"])


def predict_russian(text: str, features: dict | None = None) -> dict:
    """Classify one text with the validation-selected ensemble and threshold."""
    normalized_text = prepare_text(text)
    if not normalized_text:
        raise ValueError("Текст сообщения не может быть пустым.")

    svm, ensemble, tokenizer, model, max_length = load_russian_models()
    columns = svm["feature_columns"]
    text_matrix = svm["vectorizer"].transform([normalized_text])
    feature_frame = pd.DataFrame(
        [features if features is not None else numeric_features(normalized_text)],
        columns=columns,
    )
    numeric_matrix = svm["numeric_scaler"].transform(feature_frame)
    combined_matrix = hstack(
        [text_matrix, csr_matrix(numeric_matrix * svm["numeric_weight"])],
        format="csr",
    )
    svm_score = float(svm["model"].decision_function(combined_matrix)[0])

    encoded = tokenizer(
        normalized_text, max_length=max_length, truncation=True, return_tensors="pt"
    )
    with torch.inference_mode():
        rubert_logit = float(model(**encoded).logits.squeeze().item())

    component_scores = np.array([[svm_score, rubert_logit]])
    scaled_scores = ensemble["scaler"].transform(component_scores)
    score = float((scaled_scores @ np.asarray(ensemble["weights"]))[0])
    threshold = float(ensemble["threshold"])

    return {
        "language": "ru",
        "model": "SVM + Conversational RuBERT",
        "score": score,
        "threshold": threshold,
        "predicted_class": int(score >= threshold),
    }
