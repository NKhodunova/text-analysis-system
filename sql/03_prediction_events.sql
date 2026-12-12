-- Метаданные классификации поступают через Kafka без текста сообщения.
CREATE SCHEMA IF NOT EXISTS analytics;

CREATE TABLE IF NOT EXISTS analytics.prediction_events (
    event_id UUID PRIMARY KEY,
    occurred_at TIMESTAMPTZ NOT NULL,
    language TEXT NOT NULL CHECK (language IN ('ru', 'en')),
    model TEXT NOT NULL,
    predicted_class SMALLINT NOT NULL CHECK (predicted_class IN (0, 1)),
    score DOUBLE PRECISION NOT NULL,
    threshold DOUBLE PRECISION NOT NULL,
    processing_ms DOUBLE PRECISION NOT NULL CHECK (processing_ms >= 0),
    cache_hit BOOLEAN NOT NULL,
    stored_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS prediction_events_language_time_idx
ON analytics.prediction_events (language, occurred_at DESC);
