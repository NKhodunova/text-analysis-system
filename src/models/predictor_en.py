"""Inference for the saved English XLM-RoBERTa experiment."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from src.models.text_features import prepare_text


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EN_DIR = PROJECT_ROOT / "models/xlm_roberta/en_20261210_195325"
MAX_LENGTH = 512  # Same value as in 06_xlm_roberta_en_ru_final.ipynb.


@lru_cache(maxsize=1)
def load_english_model():
    """Restore the tokenizer, trained weights and fixed validation threshold."""
    tokenizer = AutoTokenizer.from_pretrained(EN_DIR, local_files_only=True)
    config = AutoConfig.from_pretrained(EN_DIR, local_files_only=True)
    model = AutoModelForSequenceClassification.from_config(config)
    state = torch.load(
        EN_DIR / "xlm_roberta_en.pt", map_location="cpu", weights_only=True
    )
    model.load_state_dict(state, strict=True)
    del state
    model.eval()

    threshold = float(np.load(EN_DIR / "xlm_roberta_en_threshold.npy").item())
    return tokenizer, model, threshold


def predict_english(text: str) -> dict:
    """Classify one text using the original tokenization and fixed threshold."""
    normalized_text = prepare_text(text)
    if not normalized_text:
        raise ValueError("Текст сообщения не может быть пустым.")

    tokenizer, model, threshold = load_english_model()
    encoded = tokenizer(
        normalized_text,
        max_length=MAX_LENGTH,
        truncation=True,
        return_tensors="pt",
    )
    with torch.inference_mode():
        logit = model(**encoded).logits.squeeze()
        score = float(torch.sigmoid(logit).item())

    return {
        "language": "en",
        "model": "XLM-RoBERTa EN",
        "score": score,
        "threshold": threshold,
        "predicted_class": int(score >= threshold),
    }
