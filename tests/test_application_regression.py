"""Regression tests for the local VКR API, Redis prediction cache and Kafka producer.

No Docker services, trained checkpoints or network access are required.
Put this file into the project's tests/ directory.
"""

import json
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from pydantic import ValidationError
from redis.exceptions import ConnectionError as RedisConnectionError

from api import main as api
from src.models import prediction_cache as cache
from streaming import producer


@pytest.fixture
def example_prediction():
    return {
        "language": "en",
        "model": "XLM-RoBERTa EN",
        "score": 0.8,
        "threshold": 0.12,
        "predicted_class": 1,
    }


def test_cache_key_does_not_contain_plain_text():
    secret = "private message 123"
    key = cache._key("en", "model-1", secret)
    assert secret not in key
    assert key != cache._key("ru", "model-1", secret)
    assert key != cache._key("en", "model-2", secret)
    assert key == cache._key("en", "model-1", secret)


def test_redis_cache_hit(monkeypatch, example_prediction):
    value = json.dumps({"prediction": example_prediction, "features": {"word_count": 3}})
    monkeypatch.setattr(cache._client, "get", lambda key: value)
    result = cache.get_cached_prediction("en", "version", "text")
    assert result["prediction"] == example_prediction
    assert result["features"]["word_count"] == 3


def test_redis_cache_rejects_malformed_result(monkeypatch):
    monkeypatch.setattr(cache._client, "get", lambda key: '{"prediction": {}, "features": {}}')
    assert cache.get_cached_prediction("en", "v", "text") is None


def test_redis_cache_unavailable_does_not_break_inference(monkeypatch):
    def fail(_):
        raise RedisConnectionError("offline")
    monkeypatch.setattr(cache._client, "get", fail)
    assert cache.get_cached_prediction("en", "v", "text") is None


def test_redis_write_uses_ttl_without_plain_text(monkeypatch, example_prediction):
    captured = {}
    def fake_set(key, value, ex):
        captured.update(key=key, payload=json.loads(value), ttl=ex)
    monkeypatch.setattr(cache._client, "set", fake_set)
    cache.cache_prediction("en", "v1", "private text", example_prediction, {"word_count": 2})
    assert captured["ttl"] == cache.CACHE_TTL_SECONDS == 3600
    assert "private text" not in captured["key"]
    assert "private text" not in json.dumps(captured["payload"])


def test_redis_write_failure_is_nonfatal(monkeypatch, example_prediction):
    def fail(*args, **kwargs):
        raise RedisConnectionError("offline")
    monkeypatch.setattr(cache._client, "set", fail)
    cache.cache_prediction("en", "v", "text", example_prediction, {})


def test_api_rejects_empty_whitespace():
    with pytest.raises(HTTPException) as exc:
        api.predict(api.PredictionRequest(language="en", text="  \n "))
    assert exc.value.status_code == 422


def test_request_rejects_unsupported_language_and_oversized_text():
    with pytest.raises(ValidationError):
        api.PredictionRequest(language="de", text="Hello")
    with pytest.raises(ValidationError):
        api.PredictionRequest(language="en", text="X" * 10001)


def test_api_uncached_en_prediction_and_event(monkeypatch, example_prediction):
    events = []
    saved = []
    monkeypatch.setattr(api, "get_cached_prediction", lambda *args: None)
    monkeypatch.setattr(api, "get_features", lambda language, text: ({"word_count": 2}, "feature_store"))
    monkeypatch.setattr(api, "predict_english", lambda text: example_prediction)
    monkeypatch.setattr(api, "predict_russian", lambda *args, **kwargs: pytest.fail("RU model called"))
    monkeypatch.setattr(api, "cache_prediction", lambda *args: saved.append(args))
    monkeypatch.setattr(api, "publish_prediction_event", lambda response: events.append(response.copy()))
    response = api.predict(api.PredictionRequest(language="en", text="  Hello world  "))
    assert response["cache_hit"] is False
    assert response["characters"] == len("Hello world")
    assert response["predicted_class"] == 1
    assert response["feature_source"] == "feature_store"
    assert saved and events and events[0] == response


def test_api_cache_hit_skips_inference_but_publishes_event(monkeypatch, example_prediction):
    events = []
    monkeypatch.setattr(api, "get_cached_prediction", lambda *args: {
        "prediction": example_prediction, "features": {"word_count": 2}
    })
    monkeypatch.setattr(api, "get_features", lambda *args: pytest.fail("Feature Store called"))
    monkeypatch.setattr(api, "predict_english", lambda *args: pytest.fail("Model called"))
    monkeypatch.setattr(api, "cache_prediction", lambda *args: pytest.fail("Re-cached"))
    monkeypatch.setattr(api, "publish_prediction_event", lambda response: events.append(response))
    response = api.predict(api.PredictionRequest(language="en", text="Hello world"))
    assert response["cache_hit"] is True
    assert response["feature_source"] == "prediction_cache"
    assert len(events) == 1


def test_api_routes_ru_request(monkeypatch):
    predicted = {"language": "ru", "model": "SVM + Conversational RuBERT", "score": 1.0,
                 "threshold": 0.2, "predicted_class": 1}
    passed = []
    monkeypatch.setattr(api, "get_cached_prediction", lambda *args: None)
    monkeypatch.setattr(api, "get_features", lambda *args: ({"word_count": 1}, "calculated"))
    monkeypatch.setattr(api, "predict_russian", lambda text, features: (passed.append((text, features)) or predicted))
    monkeypatch.setattr(api, "predict_english", lambda *args: pytest.fail("EN model called"))
    monkeypatch.setattr(api, "cache_prediction", lambda *args: None)
    monkeypatch.setattr(api, "publish_prediction_event", lambda response: True)
    result = api.predict(api.PredictionRequest(language="ru", text="Привет"))
    assert passed == [("Привет", {"word_count": 1})]
    assert result["model"] == predicted["model"]


def test_kafka_event_excludes_original_text(monkeypatch, example_prediction):
    observed = {}
    class FakeProducer:
        def produce(self, topic, key, value, on_delivery):
            observed.update(topic=topic, key=key, event=json.loads(value))
    monkeypatch.setattr(producer, "_get_producer", lambda: FakeProducer())
    response = {**example_prediction, "processing_ms": 10.0, "cache_hit": False,
                "text": "private submitted text", "features": {"word_count": 3}}
    assert producer.publish_prediction_event(response) is True
    assert observed["topic"] == "prediction-events-en"
    assert observed["key"] == observed["event"]["event_id"]
    assert "text" not in observed["event"]
    assert "features" not in observed["event"]
    assert observed["event"]["model"] == "XLM-RoBERTa EN"


def test_kafka_produce_buffer_error_is_nonfatal(monkeypatch, example_prediction):
    class FakeProducer:
        def produce(self, *args, **kwargs):
            raise BufferError("queue full")
    monkeypatch.setattr(producer, "_get_producer", lambda: FakeProducer())
    response = {**example_prediction, "processing_ms": 1.0, "cache_hit": False}
    assert producer.publish_prediction_event(response) is False
