"""Unit checks for Kafka routing, data minimization, and commit order."""

import json
import unittest
from unittest.mock import patch

from streaming import consumer, producer


class ProducerTests(unittest.TestCase):
    def test_routes_without_message_text(self):
        sent = []

        class FakeProducer:
            def produce(self, topic, key, value, on_delivery):
                sent.append((topic, key, json.loads(value)))

        response = {
            "language": "ru", "model": "model", "predicted_class": 0,
            "score": 0.1, "threshold": 0.2, "processing_ms": 30.0,
            "cache_hit": False, "text": "Личный текст не должен попасть в Kafka",
        }
        with patch.object(producer, "_get_producer", return_value=FakeProducer()):
            self.assertTrue(producer.publish_prediction_event(response))

        topic, key, event = sent[0]
        self.assertEqual(topic, "prediction-events-ru")
        self.assertEqual(key, event["event_id"])
        self.assertNotIn("text", event)
        self.assertNotIn("Личный текст", json.dumps(event, ensure_ascii=False))


class ConsumerTests(unittest.TestCase):
    def test_commits_offset_after_database_write(self):
        actions = []

        class FakeMessage:
            def error(self): return None
            def topic(self): return "prediction-events-en"
            def value(self):
                return json.dumps({
                    "language": "en", "event_id": "id", "predicted_class": 0
                }).encode()

        class FakeConsumer:
            def __init__(self, config):
                self.assert_config = config
                self.count = 0
            def subscribe(self, topics):
                self.topics = topics
            def poll(self, timeout):
                self.count += 1
                if self.count > 1:
                    raise KeyboardInterrupt
                return FakeMessage()
            def commit(self, message, asynchronous):
                actions.append("kafka_commit")
                return []
            def close(self): pass

        def fake_store(event):
            actions.append("database_commit")

        with patch.object(consumer, "Consumer", FakeConsumer), patch.object(
            consumer, "store_event", side_effect=fake_store
        ):
            consumer.run()

        self.assertEqual(actions, ["database_commit", "kafka_commit"])

    def test_database_failure_does_not_commit_offset(self):
        commits = []

        class FakeMessage:
            def error(self): return None
            def topic(self): return "prediction-events-ru"
            def value(self): return b'{"language":"ru","event_id":"id"}'

        class FakeConsumer:
            def __init__(self, config): pass
            def subscribe(self, topics): pass
            def poll(self, timeout): return FakeMessage()
            def commit(self, **kwargs): commits.append(True)
            def close(self): pass

        with patch.object(consumer, "Consumer", FakeConsumer), patch.object(
            consumer, "store_event", side_effect=RuntimeError("БД недоступна")
        ):
            with self.assertRaises(RuntimeError):
                consumer.run()

        self.assertEqual(commits, [])


if __name__ == "__main__":
    unittest.main()
