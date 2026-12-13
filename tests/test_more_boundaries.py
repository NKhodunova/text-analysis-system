"""Additional isolated regression tests for the final-project API and event pipeline.

Uses temporary files and monkeypatching: no model weights, Docker, Redis server,
Kafka broker or PostgreSQL instance required. No production files are modified.
"""

import csv
import json
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import HTTPException

from api import main as api
from streaming import consumer, producer


@pytest.mark.parametrize("language", ["ru", "en"])
def test_metrics_missing_file_returns_503(monkeypatch, tmp_path, language):
    monkeypatch.setattr(api, "ENSEMBLE_DIR", tmp_path / "not_ru")
    monkeypatch.setattr(api, "EN_DIR", tmp_path / "not_en")
    with pytest.raises(HTTPException) as exc:
        api.model_metrics(language)
    assert exc.value.status_code == 503
    assert "не найден" in exc.value.detail


@pytest.mark.parametrize("language", ["ru", "en"])
def test_metrics_missing_model_row_returns_503(monkeypatch, tmp_path, language):
    if language == "ru":
        monkeypatch.setattr(api, "ENSEMBLE_DIR", tmp_path)
        filename = "svm_rubert_validation_metrics.csv"
        header = ["model", "recall", "fpr", "precision", "f1"]
        data = [["other", "0.8", "0.1", "0.7", "0.75"]]
    else:
        monkeypatch.setattr(api, "EN_DIR", tmp_path)
        filename = "xlm_roberta_en_validation_metrics.csv"
        header = ["model", "Recall", "FPR", "Precision", "F1"]
        data = [["XLM", "0.8", "0.1", "0.7", "0.75"], ["other", "0.7", "0.1", "0.6", "0.65"]]
    with (tmp_path / filename).open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(data)
    with pytest.raises(HTTPException) as exc:
        api.model_metrics(language)
    assert exc.value.status_code == 503


@pytest.mark.parametrize("language", ["ru", "en"])
def test_metrics_reads_validation_csv(monkeypatch, tmp_path, language):
    if language == "ru":
        monkeypatch.setattr(api, "ENSEMBLE_DIR", tmp_path)
        filename = "svm_rubert_validation_metrics.csv"
        header = ["model", "recall", "fpr", "precision", "f1"]
        model_name = "SVM_RuBERT_ensemble"
    else:
        monkeypatch.setattr(api, "EN_DIR", tmp_path)
        filename = "xlm_roberta_en_validation_metrics.csv"
        header = ["model", "Recall", "FPR", "Precision", "F1"]
        model_name = "XLM-RoBERTa EN"
    with (tmp_path / filename).open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerow([model_name, "0.854", "0.145", "0.61", "0.712"])
    result = api.model_metrics(language)
    assert result["language"] == language
    assert result["model"] == model_name
    assert result["split"] == "Validation"
    assert result["recall"] == pytest.approx(0.854)
    assert result["fpr"] == pytest.approx(0.145)
    assert result["precision"] == pytest.approx(0.61)
    assert result["f1"] == pytest.approx(0.712)
    assert result["source"] == filename


@pytest.mark.parametrize("loaded_en,loaded_ru,expected", [
    (0, 0, False), (1, 0, False), (0, 1, False), (1, 1, True)
])
def test_health_reports_whether_both_models_loaded(monkeypatch, loaded_en, loaded_ru, expected):
    monkeypatch.setattr(
        api, "load_english_model",
        SimpleNamespace(cache_info=lambda: SimpleNamespace(currsize=loaded_en)),
    )
    monkeypatch.setattr(
        api, "load_russian_models",
        SimpleNamespace(cache_info=lambda: SimpleNamespace(currsize=loaded_ru)),
    )
    result = api.health()
    assert result["status"] == "ok"
    assert result["available_languages"] == ["ru", "en"]
    assert result["models_loaded"] is expected


def test_api_returns_class_zero_from_cache_and_sends_event(monkeypatch):
    prediction = {
        "language": "en", "model": "XLM-RoBERTa EN", "score": 0.02,
        "threshold": 0.12, "predicted_class": 0,
    }
    events = []
    monkeypatch.setattr(api, "get_cached_prediction", lambda *a: {
        "prediction": prediction, "features": {"word_count": 2},
    })
    monkeypatch.setattr(api, "get_features", lambda *a: pytest.fail("cached: no Feature Store"))
    monkeypatch.setattr(api, "predict_english", lambda *a: pytest.fail("cached: no inference"))
    monkeypatch.setattr(api, "publish_prediction_event", lambda response: events.append(response))
    result = api.predict(api.PredictionRequest(language="en", text="  All good  "))
    assert result["characters"] == len("All good")
    assert result["cache_hit"] is True
    assert result["predicted_class"] == 0
    assert "класс 0" in result["class_label"]
    assert result["processing_ms"] >= 0
    assert events == [result]


def test_api_still_returns_prediction_if_event_not_queued(monkeypatch):
    prediction = {
        "language": "en", "model": "XLM-RoBERTa EN", "score": 0.9,
        "threshold": 0.12, "predicted_class": 1,
    }
    monkeypatch.setattr(api, "get_cached_prediction", lambda *a: None)
    monkeypatch.setattr(api, "get_features", lambda *a: ({"word_count": 2}, "computed"))
    monkeypatch.setattr(api, "predict_english", lambda *a: prediction)
    monkeypatch.setattr(api, "cache_prediction", lambda *a: None)
    monkeypatch.setattr(api, "publish_prediction_event", lambda *a: False)
    result = api.predict(api.PredictionRequest(language="en", text="Hello world"))
    assert result["status"] == "ok"
    assert result["predicted_class"] == 1
    assert "класс 1" in result["class_label"]
    assert result["cache_hit"] is False


def test_consumer_database_config_reads_env_overrides(monkeypatch):
    monkeypatch.setattr(consumer, "dotenv_values", lambda _: {
        "POSTGRES_DB": "from_file", "POSTGRES_USER": "file_user",
        "POSTGRES_PASSWORD": "file_password", "POSTGRES_PORT": "5433",
    })
    for key in ("POSTGRES_DB", "POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_HOST", "POSTGRES_PORT"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("POSTGRES_DB", "from_environment")
    result = consumer.database_config()
    assert result == {
        "host": "127.0.0.1", "port": 5433, "dbname": "from_environment",
        "user": "file_user", "password": "file_password",
    }


@pytest.mark.parametrize("bad", [
    {"language": "ru"},
    {"language": "fr", "event_id": "x", "occurred_at": "now", "model": "x",
     "predicted_class": 0, "score": 0.1, "threshold": 0.2,
     "processing_ms": 1.0, "cache_hit": False},
])
def test_consumer_rejects_bad_event_without_db_write(monkeypatch, bad):
    connect = Mock(side_effect=AssertionError("invalid events must not touch database"))
    monkeypatch.setattr(consumer.psycopg, "connect", connect)
    with pytest.raises(ValueError, match="Некорректный"):
        consumer.store_event(bad)
    connect.assert_not_called()


def test_consumer_sql_uses_unique_event_id_and_parameter_binding(monkeypatch):
    event = {
        "event_id": "event-123", "occurred_at": "2026-12-13T19:00:00+00:00",
        "language": "en", "model": "XLM-RoBERTa EN", "predicted_class": 1,
        "score": 0.93, "threshold": 0.12, "processing_ms": 11.0, "cache_hit": False,
        "text": "private user message",  # must not be stored in this table
    }
    calls = []

    class Connection:
        def __enter__(self):
            return self
        def __exit__(self, *exc):
            return False
        def execute(self, sql, args):
            calls.append((sql, args))

    monkeypatch.setattr(consumer, "database_config", lambda: {"dbname": "test"})
    monkeypatch.setattr(consumer.psycopg, "connect", lambda **kwargs: Connection())
    consumer.store_event(event)
    assert len(calls) == 1
    sql, args = calls[0]
    assert "ON CONFLICT (event_id) DO NOTHING" in sql
    assert sql.count("%s") == 9
    assert len(args) == 9
    assert args[0] == "event-123"
    assert "private user message" not in str(args)


def test_producer_delivery_callback_logs_failure(monkeypatch):
    logged = []
    monkeypatch.setattr(producer.LOGGER, "error", lambda *args: logged.append(args))
    producer._delivery_report(None, None)
    assert logged == []
    producer._delivery_report("broker unavailable", None)
    assert len(logged) == 1
    assert "broker unavailable" in str(logged[0])


@pytest.mark.parametrize("remaining", [0, 2])
def test_producer_close_flushes_and_warns_only_for_pending(monkeypatch, remaining):
    events = []
    class FakeProducer:
        def flush(self, timeout):
            events.append(timeout)
            return remaining
    monkeypatch.setattr(producer, "_producer", FakeProducer())
    fake_stop = SimpleNamespace(set=lambda: events.append("stopped"))
    monkeypatch.setattr(producer, "_poll_stop", fake_stop)
    warning = []
    monkeypatch.setattr(producer.LOGGER, "warning", lambda *a: warning.append(a))
    producer._close_producer()
    assert events == ["stopped", 2.0]
    assert len(warning) == (1 if remaining else 0)


def test_producer_close_without_initialized_instance_does_nothing(monkeypatch):
    monkeypatch.setattr(producer, "_producer", None)
    stop = Mock()
    monkeypatch.setattr(producer, "_poll_stop", SimpleNamespace(set=stop))
    producer._close_producer()
    stop.assert_not_called()


def test_kafka_producer_uses_language_specific_topic_and_unique_ids(monkeypatch):
    emitted = []
    class FakeProducer:
        def produce(self, topic, key, value, on_delivery):
            emitted.append((topic, key, json.loads(value)))
    monkeypatch.setattr(producer, "_get_producer", lambda: FakeProducer())
    base = {"model": "fake", "predicted_class": 1, "score": 0.8,
            "threshold": 0.4, "processing_ms": 2.0, "cache_hit": False}
    for language in ("en", "ru"):
        assert producer.publish_prediction_event({**base, "language": language}) is True
    assert [row[0] for row in emitted] == ["prediction-events-en", "prediction-events-ru"]
    assert emitted[0][1] != emitted[1][1]
    for topic, key, event in emitted:
        assert key == event["event_id"]
        assert datetime.fromisoformat(event["occurred_at"]).tzinfo is not None
        assert set(event) == {
            "event_id", "occurred_at", "language", "model", "predicted_class",
            "score", "threshold", "processing_ms", "cache_hit",
        }


def test_producer_unknown_language_returns_false(monkeypatch):
    class FakeProducer:
        def produce(self, *args, **kwargs):
            pytest.fail("invalid topic must not reach producer")
    monkeypatch.setattr(producer, "_get_producer", lambda: FakeProducer())
    event = {"language": "de", "model": "fake", "predicted_class": 1, "score": 0.5,
             "threshold": 0.4, "processing_ms": 1.0, "cache_hit": False}
    assert producer.publish_prediction_event(event) is False
