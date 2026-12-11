-- Создание таблиц для хранения исходных,
-- очищенных данных и вычисленных признаков

BEGIN;

CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS cleaned;
CREATE SCHEMA IF NOT EXISTS features;


-- Исходные данные

CREATE TABLE IF NOT EXISTS raw.messages (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    source TEXT NOT NULL,

    language VARCHAR(2) NOT NULL
        CHECK (language IN ('ru', 'en')),

    source_split TEXT NOT NULL
        CHECK (source_split IN ('train', 'test')),

    source_file TEXT NOT NULL,

    source_row BIGINT NOT NULL
        CHECK (source_row >= 0),

    external_id TEXT,
    text TEXT,
    original_status TEXT,

    original_label SMALLINT
        CHECK (original_label IN (0, 1)),

    loaded_at TIMESTAMPTZ NOT NULL
        DEFAULT CURRENT_TIMESTAMP,

    UNIQUE (source, source_file, source_row)
);


-- Очищенные данные

CREATE TABLE IF NOT EXISTS cleaned.messages (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    raw_id BIGINT NOT NULL UNIQUE
        REFERENCES raw.messages(id),

    language VARCHAR(2) NOT NULL
        CHECK (language IN ('ru', 'en')),

    source_split TEXT NOT NULL
        CHECK (source_split IN ('train', 'test')),

    ml_split TEXT NOT NULL
        CHECK (
            ml_split IN (
                'train', 'validation', 'test'
            )
        ),

    text TEXT NOT NULL
        CHECK (length(btrim(text)) > 0),

    original_status TEXT,

    label SMALLINT NOT NULL
        CHECK (label IN (0, 1)),

    text_hash VARCHAR(64) NOT NULL,

    cleaned_at TIMESTAMPTZ NOT NULL
        DEFAULT CURRENT_TIMESTAMP,

    UNIQUE (language, text_hash),

    CHECK (
        (
            source_split = 'train'
            AND ml_split IN ('train', 'validation')
        )
        OR
        (
            source_split = 'test'
            AND ml_split = 'test'
        )
    )
);


-- Вычисленные признаки

CREATE TABLE IF NOT EXISTS features.text_features (

    message_id BIGINT NOT NULL
        REFERENCES cleaned.messages(id),

    text_length INTEGER NOT NULL
        CHECK (text_length >= 0),

    word_count INTEGER NOT NULL
        CHECK (word_count >= 0),

    avg_word_length DOUBLE PRECISION NOT NULL
        CHECK (avg_word_length >= 0),

    exclamation_count INTEGER NOT NULL
        CHECK (exclamation_count >= 0),

    question_count INTEGER NOT NULL
        CHECK (question_count >= 0),

    digit_count INTEGER NOT NULL
        CHECK (digit_count >= 0),

    uppercase_count INTEGER NOT NULL
        CHECK (uppercase_count >= 0),

    emoji_count INTEGER NOT NULL
        CHECK (emoji_count >= 0),

    feature_version TEXT NOT NULL DEFAULT '1.0.0',

    loaded_at TIMESTAMPTZ NOT NULL
        DEFAULT CURRENT_TIMESTAMP,

    PRIMARY KEY (message_id, feature_version)
);


-- Индексы для выборок и аналитических запросов

CREATE INDEX IF NOT EXISTS idx_raw_source_split
    ON raw.messages (source, source_split);

CREATE INDEX IF NOT EXISTS idx_cleaned_language_split
    ON cleaned.messages (language, ml_split);

CREATE INDEX IF NOT EXISTS idx_cleaned_language_label
    ON cleaned.messages (language, label);

COMMIT;