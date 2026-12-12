# Поток событий классификации

## Зачем здесь Kafka

`POST /predict` возвращает результат модели независимо от записи статистики.
После расчёта API ставит событие с техническими данными в Kafka. Отдельный
потребитель сохраняет его в PostgreSQL. Это даёт историю работы приложения
для мониторинга и не передаёт в Kafka текст сообщения.

```text
POST /predict → модель или Redis → ответ пользователю
                              ↘ Kafka: prediction-events-ru/en
                                  → consumer → analytics.prediction_events
```

Событие содержит UUID, время, язык, модель, класс, оценку, порог,
время обработки и признак попадания в кэш. В событии нет текста,
идентификатора пользователя и хеша текста.

## Запуск из корня проекта

1. Скопировать `docker-compose.yml`, `sql/03_prediction_events.sql`,
   `streaming/producer.py`, `streaming/consumer.py`, обновлённый `api/main.py`,
   `tests/test_streaming.py`, `notebooks/13_kafka_pipeline_check.ipynb` и
   `requirements-kafka.txt` в одноимённые пути проекта. Существующий
   том PostgreSQL сохраняется; `docker compose down -v` не применять.
2. Установить клиент: `python -m pip install -r requirements-kafka.txt`.
   Добавить строку `confluent-kafka>=2.6,<3` в основной `requirements.txt`.
3. Проверить конфигурацию и запустить брокер:

   ```bash
   docker compose config -q
   docker compose up -d kafka
   docker compose ps kafka
   ```

   Дождаться `healthy`. Порт брокера для локального Python — `127.0.0.1:19092`.
4. Создать две темы (по языкам):

   ```bash
   docker compose exec -T kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server broker:29092 --create --if-not-exists --topic prediction-events-ru --partitions 1 --replication-factor 1
   docker compose exec -T kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server broker:29092 --create --if-not-exists --topic prediction-events-en --partitions 1 --replication-factor 1
   docker compose exec -T kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server broker:29092 --list
   ```

5. Создать таблицу **в уже существующей БД**. SQL-файлы в `/docker-entrypoint-initdb.d`
   автоматически исполняются только при первоначальном создании тома:

   ```bash
   docker compose exec -T postgres sh -c 'PGPASSWORD="$POSTGRES_PASSWORD" psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB"' < sql/03_prediction_events.sql
   ```

6. Выполнить модульные проверки: `python -m unittest discover -s tests -p test_streaming.py`.
7. В одном терминале запустить `python -m streaming.consumer`, в другом —
   `python -m uvicorn api.main:app --host 127.0.0.1 --port 8000`.
   Отправить один запрос в `/docs` → `POST /predict`. Потребитель должен
   вывести `Сохранено: ...`. Повторить тот же запрос: `cache_hit: true`.
8. Проверить две строки в БД:

   ```bash
   docker compose exec -T postgres sh -c 'PGPASSWORD="$POSTGRES_PASSWORD" psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "SELECT language, model, predicted_class, cache_hit, round(processing_ms::numeric, 1) AS processing_ms FROM analytics.prediction_events ORDER BY stored_at DESC LIMIT 5"'
   ```
9. Запустить `notebooks/13_kafka_pipeline_check.ipynb` при работающих
   брокере, потребителе и API. Ноутбук отправляет три запроса (RU дважды и EN),
   сверяет события в БД и сохраняет `results/kafka_pipeline_verification.json`.
   Повторный русский запрос покажет `cache_hit: true`, если доступен Redis.

## Гарантии и границы

- Отправка API асинхронна: `produce` ставит событие в локальную очередь.
  Успех HTTP-запроса **не означает**, что брокер подтвердил доставку.
  Клиент Kafka делает повторы, а ошибку доставки пишет в лог. При отказе Kafka
  классификация продолжает работать; отдельное событие может потеряться.
- Потребитель использует группу `vkr-prediction-events-v1`; автоматическая
  фиксация смещений отключена. После успешного коммита транзакции PostgreSQL
  он синхронно фиксирует смещение Kafka. Если запись в БД не удалась,
  смещение не фиксируется и процесс завершается; после перезапуска событие
  обрабатывается повторно.
- `event_id` — первичный ключ. Повторная доставка после успешной записи в БД
  не создаёт дубликат (`ON CONFLICT DO NOTHING`).
- Это статистика работы приложения, а не переобучение модели и не хранение
  самих сообщений.
- Запись событий Kafka сама по себе не подтверждает наличие **online Feature Store**:
  кэш предсказаний Redis и хранилище признаков оцениваются отдельно.
