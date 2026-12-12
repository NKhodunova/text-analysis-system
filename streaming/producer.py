"""Send prediction metadata to Kafka without storing submitted text."""

import atexit
import json
import logging
import os
import threading
from datetime import datetime, timezone
from uuid import uuid4

from confluent_kafka import KafkaException, Producer


LOGGER = logging.getLogger(__name__)
KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "127.0.0.1:19092")
TOPICS = {"ru": "prediction-events-ru", "en": "prediction-events-en"}

_producer = None
_producer_lock = threading.Lock()
_poll_stop = threading.Event()


def _delivery_report(error, message):
    if error is not None:
        LOGGER.error("Kafka: событие не доставлено: %s", error)


def _poll_delivery_reports():
    while not _poll_stop.is_set():
        _producer.poll(0.2)


def _close_producer():
    if _producer is not None:
        _poll_stop.set()
        remaining = _producer.flush(2.0)
        if remaining:
            LOGGER.warning("Kafka: при остановке осталось %s недоставленных событий", remaining)


def _get_producer():
    global _producer
    if _producer is None:
        with _producer_lock:
            if _producer is None:
                client = Producer({
                    "bootstrap.servers": KAFKA_BOOTSTRAP,
                    "client.id": "vkr-api",
                    "enable.idempotence": True,
                    "acks": "all",
                    "retries": 3,
                    "retry.backoff.ms": 250,
                    "delivery.timeout.ms": 15000,
                })
                _producer = client
                threading.Thread(target=_poll_delivery_reports, daemon=True).start()
                atexit.register(_close_producer)
    return _producer


def publish_prediction_event(response: dict) -> bool:
    """Queue an event; classification succeeds even when Kafka is unavailable.

    True means queued locally, not confirmed by Kafka; delivery errors are logged.
    """
    language = response["language"]
    event = {
        "event_id": str(uuid4()),
        "occurred_at": datetime.now(timezone.utc).isoformat(),
        "language": language,
        "model": response["model"],
        "predicted_class": response["predicted_class"],
        "score": response["score"],
        "threshold": response["threshold"],
        "processing_ms": response["processing_ms"],
        "cache_hit": response["cache_hit"],
    }
    try:
        _get_producer().produce(
            TOPICS[language],
            key=event["event_id"],
            value=json.dumps(event, ensure_ascii=False).encode("utf-8"),
            on_delivery=_delivery_report,
        )
        return True
    except (KafkaException, BufferError, ValueError, KeyError) as error:
        LOGGER.warning("Kafka: событие не поставлено в очередь: %s", error)
        return False
