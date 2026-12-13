"""Regression tests for EN/RU prediction paths without loading large model weights.

Optional real-checkpoint smoke test: RUN_MODEL_SMOKE=1 python -m pytest ...
"""

import os
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import torch

from src.models import predictor_en, predictor_ru


class FakeTransformer:
    def __init__(self, logit):
        self.logit = float(logit)
        self.calls = []

    def __call__(self, **encoded):
        self.calls.append(encoded)
        return SimpleNamespace(logits=torch.tensor([[self.logit]], dtype=torch.float32))


@pytest.mark.parametrize("text", ["", "   ", "\n\t  "])
def test_en_rejects_empty_text_before_loading_model(monkeypatch, text):
    loader = Mock(side_effect=AssertionError("model must not be loaded"))
    monkeypatch.setattr(predictor_en, "load_english_model", loader)
    with pytest.raises(ValueError, match="пустым"):
        predictor_en.predict_english(text)
    loader.assert_not_called()


def test_en_uses_saved_threshold_and_normalizes_whitespace(monkeypatch):
    seen = {}

    def tokenizer(text, **kwargs):
        seen["text"] = text
        seen["kwargs"] = kwargs
        return {"input_ids": torch.tensor([[1, 2]])}

    model = FakeTransformer(logit=0.0)  # sigmoid(0) = 0.5
    monkeypatch.setattr(predictor_en, "load_english_model", lambda: (tokenizer, model, 0.6))
    result = predictor_en.predict_english("  A  message\n here  ")
    assert seen["text"] == "A message here"
    assert seen["kwargs"]["max_length"] == 512
    assert seen["kwargs"]["truncation"] is True
    assert seen["kwargs"]["return_tensors"] == "pt"
    assert result["language"] == "en"
    assert result["model"] == "XLM-RoBERTa EN"
    assert result["score"] == pytest.approx(0.5)
    assert result["threshold"] == 0.6
    assert result["predicted_class"] == 0


def test_en_threshold_boundary_is_inclusive(monkeypatch):
    model = FakeTransformer(logit=0.0)
    tokenizer = lambda text, **kwargs: {"input_ids": torch.tensor([[1]])}
    monkeypatch.setattr(predictor_en, "load_english_model", lambda: (tokenizer, model, 0.5))
    assert predictor_en.predict_english("Test")["predicted_class"] == 1


def test_en_loader_checks_strict_state_and_eval(monkeypatch, tmp_path):
    class FakeModel:
        def __init__(self):
            self.strict = None
            self.is_eval = False

        def load_state_dict(self, state, strict):
            assert state == {"weights": 7}
            self.strict = strict

        def eval(self):
            self.is_eval = True

    fake = FakeModel()
    model_file = tmp_path / "xlm_roberta_en_threshold.npy"
    np.save(model_file, np.array(0.244, dtype=np.float64))
    monkeypatch.setattr(predictor_en, "EN_DIR", tmp_path)
    monkeypatch.setattr(predictor_en.AutoTokenizer, "from_pretrained", lambda *a, **k: "tokenizer")
    monkeypatch.setattr(predictor_en.AutoConfig, "from_pretrained", lambda *a, **k: "config")
    monkeypatch.setattr(predictor_en.AutoModelForSequenceClassification, "from_config", lambda _: fake)
    monkeypatch.setattr(predictor_en.torch, "load", lambda *a, **k: {"weights": 7})
    predictor_en.load_english_model.cache_clear()
    try:
        tokenizer, model, threshold = predictor_en.load_english_model()
        assert tokenizer == "tokenizer"
        assert model is fake
        assert model.strict is True
        assert model.is_eval is True
        assert threshold == pytest.approx(0.244)
    finally:
        predictor_en.load_english_model.cache_clear()


@pytest.mark.parametrize("text", ["", "  ", "\n "])
def test_ru_rejects_empty_text_before_loading_model(monkeypatch, text):
    loader = Mock(side_effect=AssertionError("model must not be loaded"))
    monkeypatch.setattr(predictor_ru, "load_russian_models", loader)
    with pytest.raises(ValueError, match="пустым"):
        predictor_ru.predict_russian(text)
    loader.assert_not_called()


def test_ru_ensemble_applies_scaler_weights_and_saved_threshold(monkeypatch):
    from scipy.sparse import csr_matrix

    seen = {}

    class Vectorizer:
        def transform(self, texts):
            seen["texts"] = texts
            return csr_matrix([[2.0]])

    class NumericScaler:
        def transform(self, frame):
            seen["frame"] = frame.copy()
            return np.array([[3.0]])

    class SVMModel:
        def decision_function(self, matrix):
            seen["svm_input"] = matrix.toarray().tolist()
            return np.array([0.4])

    class EnsembleScaler:
        def transform(self, array):
            seen["scores"] = array.tolist()
            return array  # identity transform for predictable calculation

    svm = {
        "feature_columns": ["text_length"],
        "vectorizer": Vectorizer(),
        "numeric_scaler": NumericScaler(),
        "numeric_weight": 2.0,
        "model": SVMModel(),
    }
    ensemble = {"scaler": EnsembleScaler(), "weights": [0.5, 0.5], "threshold": 0.3}
    tokenizer = lambda text, **kwargs: {"input_ids": torch.tensor([[1]])}
    rubert = FakeTransformer(logit=0.6)
    monkeypatch.setattr(
        predictor_ru, "load_russian_models", lambda: (svm, ensemble, tokenizer, rubert, 128)
    )
    result = predictor_ru.predict_russian("  привет   мир ", features={"text_length": 10})
    assert seen["texts"] == ["привет мир"]
    assert seen["frame"].iloc[0].to_dict() == {"text_length": 10}
    assert seen["svm_input"] == [[2.0, 6.0]]
    assert seen["scores"] == [[0.4, pytest.approx(0.6)]]
    assert result["score"] == pytest.approx(0.5)
    assert result["threshold"] == 0.3
    assert result["predicted_class"] == 1
    assert result["model"] == "SVM + Conversational RuBERT"


def test_ru_computes_features_when_not_provided(monkeypatch):
    from scipy.sparse import csr_matrix

    seen = {}

    class NumericScaler:
        def transform(self, frame):
            seen["feature"] = frame.iloc[0]["text_length"]
            return np.array([[0.]])

    svm = {
        "feature_columns": ["text_length"],
        "vectorizer": SimpleNamespace(transform=lambda texts: csr_matrix([[1.]])),
        "numeric_scaler": NumericScaler(),
        "numeric_weight": 1.,
        "model": SimpleNamespace(decision_function=lambda x: np.array([0.])),
    }
    ensemble = {
        "scaler": SimpleNamespace(transform=lambda x: x),
        "weights": [0., 1.],
        "threshold": 0.5,
    }
    tokenizer = lambda text, **kwargs: {"input_ids": torch.tensor([[1]])}
    monkeypatch.setattr(predictor_ru, "load_russian_models", lambda: (svm, ensemble, tokenizer, FakeTransformer(0.), 128))
    result = predictor_ru.predict_russian("  один   два  ")
    assert seen["feature"] == len("один два")
    assert result["predicted_class"] == 0


@pytest.mark.skipif(os.getenv("RUN_MODEL_SMOKE") != "1", reason="Optional: uses real 1GB checkpoint")
def test_real_deployed_en_model_smoke():
    # This intentionally uses the deployed December 10 EN version, not the experimental Dec 13 one.
    predictor_en.load_english_model.cache_clear()
    try:
        result = predictor_en.predict_english("I do not want to live.")
        assert 0.0 <= result["score"] <= 1.0
        assert 0.0 < result["threshold"] < 1.0
        assert result["predicted_class"] == int(result["score"] >= result["threshold"])
    finally:
        predictor_en.load_english_model.cache_clear()
