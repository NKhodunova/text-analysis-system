"""Регрессионные тесты для src/train.py.

Тесты работают на искусственных данных и в tmp_path. Реальные корпуса,
GPU и сохранённые рабочие модели не затрагиваются.
"""

import json
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src import train as training


class StaticProbabilities:
    """Лёгкая модель: получает оценки по текстовому идентификатору."""

    def __init__(self, scores):
        self.scores = scores
        self.calls = []

    def predict_proba(self, texts):
        texts = list(texts)
        self.calls.append(texts)
        p = np.array([self.scores[text] for text in texts], dtype=float)
        return np.column_stack((1 - p, p))


class FakeFittedModel:
    """Сериализуемая подставная модель для проверки артефактов."""

    def __init__(self):
        self.fitted = False

    def fit(self, x, y):
        self.fitted = True
        assert len(x) == 16
        return self


def frame(labels, probabilities, prefix="sample"):
    texts = [f"{prefix}{i}" for i in range(len(labels))]
    return pd.DataFrame({"text": texts, "label": labels}), StaticProbabilities(dict(zip(texts, probabilities)))


def test_create_model_has_documented_tfidf_and_lr_parameters():
    model = training.create_model()
    assert isinstance(model, Pipeline)
    assert list(model.named_steps) == ["tfidf", "classifier"]
    vectorizer = model.named_steps["tfidf"]
    assert vectorizer.analyzer == "char"
    assert vectorizer.ngram_range == (3, 5)
    assert vectorizer.max_features == 50000
    assert vectorizer.min_df == 2
    assert vectorizer.sublinear_tf is True
    classifier = model.named_steps["classifier"]
    assert classifier.C == 1.0
    assert classifier.max_iter == 1000
    assert classifier.class_weight == "balanced"
    assert classifier.random_state == 42


def test_validate_data_accepts_separate_balanced_sets():
    tr = pd.DataFrame({"text": ["alpha", "beta"], "label": [0, 1]})
    te = pd.DataFrame({"text": ["gamma", "delta"], "label": [0, 1]})
    training.validate_data(tr, te)


@pytest.mark.parametrize("bad_texts", [
    [None, "hello"],
    ["", "hello"],
    ["  ", "hello"],
    ["same", "same"],
])
def test_validate_data_rejects_missing_blank_or_duplicate_text(bad_texts):
    tr = pd.DataFrame({"text": bad_texts, "label": [0, 1]})
    te = pd.DataFrame({"text": ["other0", "other1"], "label": [0, 1]})
    with pytest.raises(AssertionError):
        training.validate_data(tr, te)


@pytest.mark.parametrize("bad_labels", [[0, 0], [1, 1], [0, 2], [0, None]])
def test_validate_data_rejects_invalid_class_set(bad_labels):
    tr = pd.DataFrame({"text": ["a", "b"], "label": bad_labels})
    te = pd.DataFrame({"text": ["c", "d"], "label": [0, 1]})
    with pytest.raises(AssertionError):
        training.validate_data(tr, te)


def test_validate_data_rejects_train_test_overlap():
    tr = pd.DataFrame({"text": ["shared", "train1"], "label": [0, 1]})
    te = pd.DataFrame({"text": ["shared", "test1"], "label": [0, 1]})
    with pytest.raises(AssertionError):
        training.validate_data(tr, te)


def test_threshold_picks_recall_optimum_subject_to_strict_fpr():
    df, model = frame([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1],
                      [0.1] * 9 + [0.6, 0.9, 0.7])
    threshold = training.select_threshold(model, df)
    assert threshold == pytest.approx(0.7)
    assert threshold > 0.6


def test_threshold_keeps_fpr_strictly_below_limit(monkeypatch):
    df, model = frame([0, 0, 1], [0.5, 0.1, 0.8])
    # При точном равенстве FPR лимиту эта рабочая точка недопустима.
    monkeypatch.setattr(training, "TARGET_FPR", 0.5)
    result = training.select_threshold(model, df)
    assert result == pytest.approx(0.8)


def test_evaluate_model_confusion_matrix_and_metrics():
    df, model = frame([0, 0, 1, 1], [0.1, 0.7, 0.8, 0.2])
    metrics = training.evaluate_model(model, df, 0.5)
    assert [metrics[k] for k in ("TN", "FP", "FN", "TP")] == [1, 1, 1, 1]
    for key in ("Accuracy", "Precision", "Recall", "F1", "FPR"):
        assert metrics[key] == pytest.approx(0.5)
    assert metrics["ROC-AUC"] == pytest.approx(0.75)
    assert metrics["Requirements_met"] is False


def test_evaluate_model_requirements_both_satisfied():
    df, model = frame([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    metrics = training.evaluate_model(model, df, 0.5)
    assert metrics["FPR"] == 0
    assert metrics["Recall"] == 1
    assert metrics["Requirements_met"] is True


def test_evaluate_model_recall_below_goal_blocks_success():
    df, model = frame([0, 0, 1, 1], [0.1, 0.2, 0.9, 0.3])
    metrics = training.evaluate_model(model, df, 0.5)
    assert metrics["FPR"] == 0
    assert metrics["Recall"] == 0.5
    assert metrics["Requirements_met"] is False


def test_evaluate_model_fpr_exact_limit_blocks_success(monkeypatch):
    monkeypatch.setattr(training, "TARGET_FPR", 0.5)
    df, model = frame([0, 0, 1, 1], [0.9, 0.1, 0.9, 0.8])
    metrics = training.evaluate_model(model, df, 0.5)
    assert metrics["Recall"] == 1
    assert metrics["FPR"] == 0.5
    assert metrics["Requirements_met"] is False


def test_evaluate_model_zero_positive_predictions_is_finite():
    df, model = frame([0, 1], [0.2, 0.3])
    metrics = training.evaluate_model(model, df, 0.9)
    assert metrics["Precision"] == 0
    assert metrics["F1"] == 0
    assert metrics["FN"] == 1
    assert metrics["TP"] == 0


def test_latency_small_dataset_warms_up_and_measures_each_sample(monkeypatch):
    df, model = frame([0, 1, 0], [0.1, 0.8, 0.2])
    ticks = iter([0.000, 0.010, 0.020, 0.040, 0.050, 0.080])
    monkeypatch.setattr(training.time, "perf_counter", lambda: next(ticks))
    metrics = training.measure_latency(model, df, threshold=0.5)
    assert metrics["Messages"] == 3
    assert metrics["Mean_ms"] == pytest.approx(20)
    assert metrics["Median_ms"] == pytest.approx(20)
    assert metrics["P95_ms"] == pytest.approx(29)
    assert metrics["Max_ms"] == pytest.approx(30)
    assert metrics["Within_300ms_pct"] == 100
    assert len(model.calls) == 4  # прогрев + три измерения


def test_latency_reports_300ms_as_outside_requirement(monkeypatch):
    df, model = frame([0], [0.8])
    ticks = iter([0, 0.300])
    monkeypatch.setattr(training.time, "perf_counter", lambda: next(ticks))
    metrics = training.measure_latency(model, df, threshold=0.5)
    assert metrics["Messages"] == 1
    assert metrics["Within_300ms_pct"] == 0


def test_train_language_saves_artifacts_and_metrics_without_real_training(tmp_path, monkeypatch):
    data_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    data_dir.mkdir()
    # Достаточно записей в каждом классе, чтобы stratified split 20% был допустим.
    train = pd.DataFrame({"text": [f"train-{i}" for i in range(20)],
                          "label": [0, 1] * 10})
    test = pd.DataFrame({"text": ["test-0", "test-1"], "label": [0, 1]})
    train.to_csv(data_dir / "en_train_clean.csv", index=False)
    test.to_csv(data_dir / "en_test_clean.csv", index=False)

    model = FakeFittedModel()
    monkeypatch.setattr(training, "create_model", lambda: model)
    seen = []
    def fake_threshold(actual, val):
        assert actual is model and model.fitted
        assert len(val) == 4
        return 0.42
    def fake_evaluation(actual, df, threshold):
        assert actual is model and threshold == 0.42
        seen.append(len(df))
        return {"Recall": 0.8, "FPR": 0.1}
    monkeypatch.setattr(training, "select_threshold", fake_threshold)
    monkeypatch.setattr(training, "evaluate_model", fake_evaluation)
    monkeypatch.setattr(training, "measure_latency", lambda actual, df, threshold: {"Messages": len(df)})
    training.train_language("en", data_dir, output_dir)

    saved = training.joblib.load(output_dir / "models/lr_en.joblib")
    metrics = json.loads((output_dir / "results/lr_en_metrics.json").read_text(encoding="utf-8"))
    assert saved["threshold"] == 0.42
    assert saved["language"] == "en"
    assert saved["algorithm"] == "LogisticRegression"
    assert saved["hyperparameters"]["ngram_range"] == (3, 5)
    assert metrics["Random_state"] == 42
    assert (metrics["Train_size"], metrics["Validation_size"], metrics["Test_size"]) == (16, 4, 2)
    assert metrics["Validation"]["FPR"] == 0.1
    assert metrics["Latency"]["Messages"] == 2
    assert seen == [4, 2]


@pytest.mark.parametrize("language,expected", [
    ("ru", ["ru"]),
    ("en", ["en"]),
    ("both", ["ru", "en"]),
])
def test_cli_routes_selected_languages(tmp_path, monkeypatch, language, expected):
    calls = []
    monkeypatch.setattr(training, "train_language", lambda lang, data, out: calls.append((lang, data, out)))
    monkeypatch.setattr(sys, "argv", ["train.py", "--language", language, "--data-dir", str(tmp_path), "--output-dir", str(tmp_path / "out")])
    training.main()
    assert [call[0] for call in calls] == expected
    assert all(call[1] == tmp_path and call[2] == tmp_path / "out" for call in calls)


def test_cli_rejects_unrecognised_language(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train.py", "--language", "fr"])
    with pytest.raises(SystemExit) as exc:
        training.main()
    assert exc.value.code == 2
