"""Check versioned feature caching and the actual Russian inference path."""

import ast
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from src.models import feature_store


class FeatureStoreTests(unittest.TestCase):
    def test_russian_predictor_accepts_shared_features(self):
        path = Path(__file__).resolve().parents[1] / "src/models/predictor_ru.py"
        module = ast.parse(path.read_text(encoding="utf-8"))
        function = next(
            node for node in module.body
            if isinstance(node, ast.FunctionDef) and node.name == "predict_russian"
        )
        self.assertIn("features", [argument.arg for argument in function.args.args])

    def test_offline_features_are_cached_without_message_text(self):
        values = {name: 0.0 if name == "avg_word_length" else 0 for name in feature_store.FEATURE_COLUMNS}
        saved = {}

        class FakeRedis:
            def get(self, key):
                return saved.get(key)

            def set(self, key, value, ex):
                saved[key] = value
                self.assert_ex = ex

        with patch.object(feature_store, "_redis", FakeRedis()), patch.object(
            feature_store, "_offline_features", return_value=values
        ) as offline:
            first, first_source = feature_store.get_features("ru", "  пример   текста  ")
            second, second_source = feature_store.get_features("ru", "пример текста")

        self.assertEqual((first_source, second_source), ("postgres", "redis"))
        self.assertEqual(first, second)
        offline.assert_called_once_with("ru", "пример текста")
        key, value = next(iter(saved.items()))
        self.assertNotIn("пример текста", key + value)
        self.assertEqual(json.loads(value)["feature_version"], feature_store.FEATURE_VERSION)

    def test_new_text_is_computed_with_shared_rules(self):
        with patch.object(feature_store, "_offline_features", return_value=None), patch.object(
            feature_store, "_redis"
        ) as cache:
            cache.get.return_value = None
            features, source = feature_store.get_features("ru", "  Я  дома! ")

        self.assertEqual(source, "computed")
        self.assertEqual(features["text_length"], len("Я дома!"))
        self.assertEqual(features["word_count"], 2)
        self.assertEqual(features["exclamation_count"], 1)

    def test_api_passes_online_features_into_russian_svm(self):
        from api.main import PredictionRequest, predict

        features = {name: 0.0 if name == "avg_word_length" else 0 for name in feature_store.FEATURE_COLUMNS}
        prediction = {"model": "test", "score": 0.2, "threshold": 0.3, "predicted_class": 0}
        with patch("api.main.get_cached_prediction", return_value=None) as lookup, patch(
            "api.main.get_features", return_value=(features, "redis")
        ), patch("api.main.predict_russian", return_value=prediction) as model, patch(
            "api.main.cache_prediction"
        ), patch("api.main.publish_prediction_event"):
            response = predict(PredictionRequest(language="ru", text="  Я дома!  "))

        model.assert_called_once_with("Я дома!", features=features)
        self.assertIn(feature_store.FEATURE_VERSION, lookup.call_args.args[1])
        self.assertEqual(response["features"], features)
        self.assertEqual(response["feature_source"], "redis")

    def test_api_prediction_cache_does_not_read_feature_store_again(self):
        from api.main import PredictionRequest, predict

        features = {name: 0.0 if name == "avg_word_length" else 0 for name in feature_store.FEATURE_COLUMNS}
        prediction = {"model": "test", "score": 0.2, "threshold": 0.3, "predicted_class": 0}
        with patch("api.main.get_cached_prediction", return_value={
            "prediction": prediction, "features": features
        }), patch("api.main.get_features") as store, patch(
            "api.main.predict_russian"
        ) as model, patch("api.main.publish_prediction_event"):
            response = predict(PredictionRequest(language="ru", text="Я дома!"))

        store.assert_not_called()
        model.assert_not_called()
        self.assertTrue(response["cache_hit"])
        self.assertEqual(response["feature_source"], "prediction_cache")


if __name__ == "__main__":
    unittest.main()
