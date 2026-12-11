
# Загрузка исходных, очищенных данных и признаков в PostgreSQL

import re
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg
from dotenv import dotenv_values


# Конфигурация проекта

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"

FEATURE_VERSION = "1.0.0"

FEATURE_COLUMNS = [
    "text_length",
    "word_count",
    "avg_word_length",
    "exclamation_count",
    "question_count",
    "digit_count",
    "uppercase_count",
    "emoji_count"
]

SOURCES = [
    ("ru", "train", "ru_astromis/train.parquet"),
    ("ru", "test", "ru_astromis/test.parquet"),
    (
        "en", "train",
        "en_mental_health/mental_heath_unbanlanced.csv"
    ),
    (
        "en", "test",
        "en_mental_health/mental_health_combined_test.csv"
    )
]


# Нормализация текста

def normalize_text(text):
    text = re.sub(
        r"<emoji>(.*?)</emoji>",
        lambda m: " emoji_" + (
            "_".join(m.group(1).split()) or "unknown"
        ) + " ",
        text
    )

    return re.sub(r"\s+", " ", text).strip()


def text_hash(text):
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


# Чтение файлов

def read_raw(filename):
    path = DATA_DIR / "raw" / filename

    if path.suffix == ".parquet":
        return pd.read_parquet(path)

    return pd.read_csv(
        path,
        keep_default_na=False,
        dtype={"Unique_ID": str}
    )


def read_processed(language, name):
    return pd.read_csv(
        DATA_DIR / "processed" /
        f"{language}_{name}.csv",
        keep_default_na=False
    )


# Формирование ключа сопоставления

def record_key(row, language):

    if language == "en":
        return (
            row["text"],
            row["status"],
            int(row["label"])
        )

    return (
        row["text"],
        int(row["label"])
    )


# Пакетная загрузка через временную таблицу

def load_rows(cur, table, columns, rows):

    column_list = ", ".join(columns)

    cur.execute(f"""
        CREATE TEMP TABLE etl_stage
        ON COMMIT DROP AS
        SELECT {column_list}
        FROM {table}
        WITH NO DATA
    """)

    with cur.copy(
        f"COPY etl_stage ({column_list}) FROM STDIN"
    ) as copy:

        for row in rows:
            copy.write_row(row)

    cur.execute(f"""
        INSERT INTO {table} ({column_list})
        SELECT {column_list}
        FROM etl_stage
        ON CONFLICT DO NOTHING
    """)

    inserted = cur.rowcount

    # Проверка полного соответствия содержимого

    cur.execute(f"""
        SELECT COUNT(*)
        FROM (
            (
                SELECT {column_list} FROM etl_stage
                EXCEPT ALL
                SELECT {column_list} FROM {table}
            )
            UNION ALL
            (
                SELECT {column_list} FROM {table}
                EXCEPT ALL
                SELECT {column_list} FROM etl_stage
            )
        ) AS differences
    """)

    differences = cur.fetchone()[0]

    if differences:
        raise ValueError(
            f"{table}: обнаружено расхождений "
            f"между источником и БД: {differences}"
        )

    cur.execute("DROP TABLE etl_stage")

    print(
        f"{table}: записей {len(rows)}, "
        f"добавлено {inserted}"
    )


# Подготовка исходных данных

def prepare_raw():

    rows = []
    lookup = {}

    for language, split, filename in SOURCES:

        df = read_raw(filename)

        source = filename.split("/")[0]

        for source_row, row in enumerate(
            df.to_dict("records")
        ):

            text = row["text"]

            if language == "en":
                status = row["status"]
                label = int(status == "Suicidal")

                external_id = (
                    row.get("Unique_ID") or None
                )

                original_label = None

            else:
                status = None
                label = int(row["label"])
                external_id = None
                original_label = label

            rows.append((
                source,
                language,
                split,
                filename,
                source_row,
                external_id,
                text,
                status,
                original_label
            ))

            normalized = normalize_text(text)

            key = (
                language,
                split,
                normalized,
                status,
                label
            )

            # При дубликатах сохраняем ссылку
            # на первую исходную запись

            lookup.setdefault(
                key,
                (source, filename, source_row)
            )

    return rows, lookup


# Подготовка очищенных данных и ML-выборок

def prepare_cleaned(raw_lookup, raw_ids):

    rows = []

    for language in ["ru", "en"]:

        train_ml = read_processed(
            language, "train_ml"
        )

        val_ml = read_processed(
            language, "val_ml"
        )

        train_keys = {
            record_key(row, language)
            for row in train_ml.to_dict("records")
        }

        val_keys = {
            record_key(row, language)
            for row in val_ml.to_dict("records")
        }

        assert not train_keys & val_keys

        for source_split in ["train", "test"]:

            clean = read_processed(
                language,
                f"{source_split}_clean"
            )

            for row in clean.to_dict("records"):

                text = row["text"]
                label = int(row["label"])
                status = row.get("status")

                key = record_key(row, language)

                if source_split == "test":
                    ml_split = "test"

                elif key in train_keys:
                    ml_split = "train"

                elif key in val_keys:
                    ml_split = "validation"

                else:
                    raise ValueError(
                        "Не определена ML-выборка"
                    )

                raw_key = (
                    language,
                    source_split,
                    text,
                    status,
                    label
                )

                raw_ref = raw_lookup[raw_key]
                raw_id = raw_ids[raw_ref]

                rows.append((
                    raw_id,
                    language,
                    source_split,
                    ml_split,
                    text,
                    status,
                    label,
                    text_hash(text)
                ))

    return rows


# Подготовка вычисленных признаков

def prepare_features(cleaned_ids):

    rows = []

    for language in ["ru", "en"]:

        for split in ["train", "test"]:

            features = read_processed(
                language,
                f"{split}_features"
            )

            clean = read_processed(
                language,
                f"{split}_clean"
            )

            feature_keys = [
                record_key(row, language)
                for row in features.to_dict("records")
            ]

            clean_keys = [
                record_key(row, language)
                for row in clean.to_dict("records")
            ]

            assert len(feature_keys) == len(clean_keys)
            assert len(set(feature_keys)) == len(feature_keys)
            assert set(feature_keys) == set(clean_keys)

            for row in features.to_dict("records"):

                message_id = cleaned_ids[(
                    language,
                    text_hash(row["text"])
                )]

                values = []

                for column in FEATURE_COLUMNS:

                    value = float(row[column])

                    assert np.isfinite(value)
                    assert value >= 0

                    if column == "avg_word_length":
                        values.append(value)
                    else:
                        assert value.is_integer()
                        values.append(int(value))

                rows.append((
                    message_id,
                    *values,
                    FEATURE_VERSION
                ))

    return rows


# Основной процесс ETL

def main():

    config = dotenv_values(ROOT / ".env")

    if config.get("POSTGRES_DB") != "mental_health":
        raise RuntimeError(
            "Недопустимая целевая база данных"
        )

    if config.get("POSTGRES_USER") != "vkr_user":
        raise RuntimeError(
            "Недопустимый пользователь БД"
        )

    print("Подготовка исходных данных...")

    raw_rows, raw_lookup = prepare_raw()

    assert len(raw_rows) == 83158

    with psycopg.connect(
        host="127.0.0.1",
        port=5433,
        dbname=config["POSTGRES_DB"],
        user=config["POSTGRES_USER"],
        password=config["POSTGRES_PASSWORD"]
    ) as conn:

        with conn.cursor() as cur:

            cur.execute("SELECT current_database()")

            assert cur.fetchone()[0] == "mental_health"

            print("Подключение к PostgreSQL успешно.")

            # Загрузка Raw

            load_rows(
                cur,
                "raw.messages",
                [
                    "source",
                    "language",
                    "source_split",
                    "source_file",
                    "source_row",
                    "external_id",
                    "text",
                    "original_status",
                    "original_label"
                ],
                raw_rows
            )

            cur.execute("""
                SELECT source, source_file, source_row, id
                FROM raw.messages
            """)

            raw_ids = {
                (source, filename, row): record_id
                for source, filename, row, record_id
                in cur.fetchall()
            }

            # Загрузка Cleaned

            cleaned_rows = prepare_cleaned(
                raw_lookup,
                raw_ids
            )

            assert len(cleaned_rows) == 81645

            load_rows(
                cur,
                "cleaned.messages",
                [
                    "raw_id",
                    "language",
                    "source_split",
                    "ml_split",
                    "text",
                    "original_status",
                    "label",
                    "text_hash"
                ],
                cleaned_rows
            )

            cur.execute("""
                SELECT language, text_hash, id
                FROM cleaned.messages
            """)

            cleaned_ids = {
                (language, hash_value): message_id
                for language, hash_value, message_id
                in cur.fetchall()
            }

            # Загрузка Features

            feature_rows = prepare_features(
                cleaned_ids
            )

            assert len(feature_rows) == 81645

            load_rows(
                cur,
                "features.text_features",
                [
                    "message_id",
                    *FEATURE_COLUMNS,
                    "feature_version"
                ],
                feature_rows
            )

            # Контроль количества записей

            print("\nКонтроль количества записей:")

            for table, expected in [
                ("raw.messages", 83158),
                ("cleaned.messages", 81645),
                ("features.text_features", 81645)
            ]:

                cur.execute(
                    f"SELECT COUNT(*) FROM {table}"
                )

                actual = cur.fetchone()[0]

                assert actual == expected

                print(f"{table}: {actual}")

            # Контроль распределения по ML-выборкам

            cur.execute("""
                SELECT language, ml_split, COUNT(*)
                FROM cleaned.messages
                GROUP BY language, ml_split
                ORDER BY language, ml_split
            """)

            actual_splits = {
                (language, split): count
                for language, split, count
                in cur.fetchall()
            }

            expected_splits = {
                ("ru", "train"): 18006,
                ("ru", "validation"): 4502,
                ("ru", "test"): 9707,
                ("en", "train"): 38750,
                ("en", "validation"): 9688,
                ("en", "test"): 992
            }

            assert actual_splits == expected_splits

            print("\nРаспределение по выборкам:")

            for (language, split), count in sorted(
                actual_splits.items()
            ):
                print(language, split, count)

    print("\nETL успешно завершён.")
    print("Транзакция подтверждена.")


if __name__ == "__main__":
    main()
