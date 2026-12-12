"""Consume prediction events and commit offsets after PostgreSQL commits."""

import json
import os
from pathlib import Path

import psycopg
from confluent_kafka import Consumer, KafkaException
from dotenv import dotenv_values


PROJECT_ROOT = Path(__file__).resolve().parents[1]
KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "127.0.0.1:19092")
TOPICS = ["prediction-events-ru", "prediction-events-en"]


def database_config() -> dict:
    """Read the same database credentials as the project's existing ETL."""
    config = {**dotenv_values(PROJECT_ROOT / ".env"), **os.environ}
    return {
        "host": config.get("POSTGRES_HOST", "127.0.0.1"),
        "port": int(config.get("POSTGRES_PORT", "5433")),
        "dbname": config["POSTGRES_DB"],
        "user": config["POSTGRES_USER"],
        "password": config["POSTGRES_PASSWORD"],
    }


def store_event(event: dict) -> None:
    """Commit one event to PostgreSQL; event_id prevents duplicate rows."""
    columns = (
        "event_id", "occurred_at", "language", "model", "predicted_class",
        "score", "threshold", "processing_ms", "cache_hit",
    )
    if not set(columns) <= event.keys() or event["language"] not in ("ru", "en"):
        raise ValueError("Некорректный формат события классификации")
    with psycopg.connect(**database_config()) as connection:
        connection.execute(
            """INSERT INTO analytics.prediction_events
               (event_id, occurred_at, language, model, predicted_class,
                score, threshold, processing_ms, cache_hit)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
               ON CONFLICT (event_id) DO NOTHING""",
            tuple(event[name] for name in columns),
        )


def run() -> None:
    consumer = Consumer({
        "bootstrap.servers": KAFKA_BOOTSTRAP,
        "group.id": "vkr-prediction-events-v1",
        "auto.offset.reset": "earliest",
        "enable.auto.commit": False,
        "enable.auto.offset.store": False,
    })
    consumer.subscribe(TOPICS)
    print("Ожидание событий:", ", ".join(TOPICS), flush=True)
    try:
        while True:
            message = consumer.poll(1.0)
            if message is None:
                continue
            if message.error():
                raise KafkaException(message.error())
            event = json.loads(message.value())
            if TOPICS[0 if event["language"] == "ru" else 1] != message.topic():
                raise ValueError("Язык события не соответствует теме")
            store_event(event)
            # После успешной транзакции БД фиксируем смещение Kafka.
            commits = consumer.commit(message=message, asynchronous=False)
            if any(part.error for part in commits):
                raise KafkaException("Не удалось подтвердить обработку события")
            print(
                f"Сохранено: {event['event_id']} | {event['language']} | "
                f"класс {event['predicted_class']}",
                flush=True,
            )
    except KeyboardInterrupt:
        print("Потребитель остановлен.", flush=True)
    finally:
        consumer.close()


if __name__ == "__main__":
    run()
