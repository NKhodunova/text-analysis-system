"""Versioned online access to the eight offline text features."""

import hashlib
import json
import os
from pathlib import Path

import psycopg
import redis
from dotenv import dotenv_values

from src.models.text_features import numeric_features, prepare_text


ROOT = Path(__file__).resolve().parents[2]
FEATURE_VERSION = "1.0.0"  # Same version as src/data/etl.py.
FEATURE_COLUMNS = (
    "text_length", "word_count", "avg_word_length", "exclamation_count",
    "question_count", "digit_count", "uppercase_count", "emoji_count",
)
FEATURE_TTL_SECONDS = 3600
_redis = redis.Redis.from_url(
    os.getenv("REDIS_URL", "redis://127.0.0.1:6381/0"),
    decode_responses=True,
    socket_connect_timeout=0.2,
    socket_timeout=0.2,
)


def _text_hash(normalized_text: str) -> str:
    return hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()


def _redis_key(language: str, normalized_text: str) -> str:
    return f"vkr:features:{FEATURE_VERSION}:{language}:{_text_hash(normalized_text)}"


def _offline_features(language: str, normalized_text: str) -> dict | None:
    """Look up already computed training/validation features by language and hash."""
    config = {**dotenv_values(ROOT / ".env"), **os.environ}
    if not all(config.get(key) for key in ("POSTGRES_DB", "POSTGRES_USER", "POSTGRES_PASSWORD")):
        return None
    try:
        with psycopg.connect(
            host=config.get("POSTGRES_HOST", "127.0.0.1"),
            port=int(config.get("POSTGRES_PORT", "5433")),
            dbname=config["POSTGRES_DB"],
            user=config["POSTGRES_USER"],
            password=config["POSTGRES_PASSWORD"],
            connect_timeout=1,
        ) as connection:
            row = connection.execute(
                """SELECT f.text_length, f.word_count, f.avg_word_length,
                          f.exclamation_count, f.question_count, f.digit_count,
                          f.uppercase_count, f.emoji_count
                   FROM cleaned.messages AS c
                   JOIN features.text_features AS f ON f.message_id = c.id
                   WHERE c.language = %s AND c.text_hash = %s
                     AND f.feature_version = %s""",
                (language, _text_hash(normalized_text), FEATURE_VERSION),
            ).fetchone()
    except (psycopg.Error, ValueError):
        return None
    return dict(zip(FEATURE_COLUMNS, row)) if row is not None else None


def get_features(language: str, text: str) -> tuple[dict, str]:
    """Return (features, source): redis, postgres, or computed."""
    if language not in ("ru", "en"):
        raise ValueError("Язык должен быть ru или en")
    normalized_text = prepare_text(text)
    if not normalized_text:
        raise ValueError("Текст сообщения не может быть пустым")
    key = _redis_key(language, normalized_text)
    try:
        cached = _redis.get(key)
        if cached is not None:
            payload = json.loads(cached)
            if (
                isinstance(payload, dict)
                and payload.get("feature_version") == FEATURE_VERSION
                and all(name in payload for name in FEATURE_COLUMNS)
            ):
                return {name: payload[name] for name in FEATURE_COLUMNS}, "redis"
    except (redis.RedisError, ValueError, TypeError):
        pass

    features = _offline_features(language, normalized_text)
    source = "postgres" if features is not None else "computed"
    if features is None:
        features = numeric_features(normalized_text)
    try:
        _redis.set(
            key,
            json.dumps({"feature_version": FEATURE_VERSION, **features}),
            ex=FEATURE_TTL_SECONDS,
        )
    except redis.RedisError:
        pass
    return features, source
