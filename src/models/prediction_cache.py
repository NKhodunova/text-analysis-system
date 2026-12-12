"""Short-lived cache for model predictions; Redis stores no submitted text."""

import hashlib
import json
import os

import redis


REDIS_URL = os.getenv("REDIS_URL", "redis://127.0.0.1:6381/0")
CACHE_TTL_SECONDS = 3600
CACHE_FORMAT_VERSION = "v1"

_client = redis.Redis.from_url(
    REDIS_URL,
    decode_responses=True,
    socket_connect_timeout=0.2,
    socket_timeout=0.2,
)


def _key(language: str, model_version: str, text: str) -> str:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return f"vkr:prediction:{CACHE_FORMAT_VERSION}:{language}:{model_version}:{digest}"


def get_cached_prediction(language: str, model_version: str, text: str) -> dict | None:
    """Return a cached prediction, or None when absent or Redis is unavailable."""
    try:
        value = _client.get(_key(language, model_version, text))
        if value is None:
            return None
        result = json.loads(value)
        if not isinstance(result, dict) or set(result) != {"prediction", "features"}:
            return None
        prediction = result["prediction"]
        if (
            not isinstance(prediction, dict)
            or not {"model", "score", "threshold", "predicted_class"} <= prediction.keys()
            or not isinstance(result["features"], dict)
        ):
            return None
        return result
    except (redis.RedisError, ValueError, TypeError):
        return None


def cache_prediction(
    language: str, model_version: str, text: str, prediction: dict, features: dict
) -> None:
    """Cache only output fields for one hour; Redis failure leaves inference working."""
    payload = json.dumps(
        {"prediction": prediction, "features": features}, ensure_ascii=False
    )
    try:
        _client.set(
            _key(language, model_version, text), payload, ex=CACHE_TTL_SECONDS
        )
    except redis.RedisError:
        pass
