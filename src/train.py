
# Обучение и оценка моделей логистической регрессии

from pathlib import Path
import argparse
import time
import json

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve
)


RANDOM_STATE = 42
TARGET_RECALL = 0.85
TARGET_FPR = 0.15


# Формирование модели с выбранными гиперпараметрами

def create_model():
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer="char",
            ngram_range=(3, 5),
            max_features=50000,
            min_df=2,
            sublinear_tf=True
        )),
        ("classifier", LogisticRegression(
            C=1.0,
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ))
    ])


# Проверка качества входных данных

def validate_data(train, test):

    for df in [train, test]:
        assert df[["text", "label"]].notna().all().all()
        assert not df["text"].str.strip().eq("").any()
        assert not df["text"].duplicated().any()
        assert set(df["label"].unique()) == {0, 1}

    assert not (set(train["text"]) & set(test["text"]))


# Подбор порога на валидационной выборке

def select_threshold(model, val):

    probabilities = model.predict_proba(val["text"])[:, 1]

    fpr, tpr, thresholds = roc_curve(
        val["label"],
        probabilities,
        drop_intermediate=False
    )

    valid = np.where(fpr < TARGET_FPR)[0]
    best = valid[np.argmax(tpr[valid])]

    return float(thresholds[best])


# Расчёт метрик качества

def evaluate_model(model, df, threshold):

    y_true = df["label"]
    y_proba = model.predict_proba(df["text"])[:, 1]
    y_pred = (y_proba >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    recall = recall_score(y_true, y_pred)
    fpr = fp / (fp + tn)

    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(
            y_true, y_pred, zero_division=0
        )),
        "Recall": float(recall),
        "F1": float(f1_score(
            y_true, y_pred, zero_division=0
        )),
        "ROC-AUC": float(roc_auc_score(y_true, y_proba)),
        "FPR": float(fpr),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "Requirements_met": bool(
            recall >= TARGET_RECALL
            and fpr < TARGET_FPR
        )
    }


# Измерение времени инференса

def measure_latency(model, test, threshold):

    sample = test["text"].sample(
        n=min(500, len(test)),
        random_state=RANDOM_STATE
    )

    model.predict_proba([sample.iloc[0]])

    timings = []

    for text in sample:
        start = time.perf_counter()

        probability = model.predict_proba([text])[0, 1]
        prediction = int(probability >= threshold)

        timings.append(
            (time.perf_counter() - start) * 1000
        )

    return {
        "Messages": len(timings),
        "Mean_ms": float(np.mean(timings)),
        "Median_ms": float(np.median(timings)),
        "P95_ms": float(np.percentile(timings, 95)),
        "Max_ms": float(np.max(timings)),
        "Within_300ms_pct": float(
            np.mean(np.array(timings) < 300) * 100
        )
    }


# Обучение модели на выбранном языковом корпусе

def train_language(language, data_path, output_path):

    print(f"\nDataset: {language.upper()}")

    train = pd.read_csv(
        data_path / f"{language}_train_clean.csv",
        keep_default_na=False
    )

    test = pd.read_csv(
        data_path / f"{language}_test_clean.csv",
        keep_default_na=False
    )

    validate_data(train, test)

    train_ml, val_ml = train_test_split(
        train,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=train["label"]
    )

    print("Train:", len(train_ml))
    print("Validation:", len(val_ml))
    print("Test:", len(test))

    model = create_model()

    start = time.perf_counter()
    model.fit(train_ml["text"], train_ml["label"])
    train_time = time.perf_counter() - start

    threshold = select_threshold(model, val_ml)

    val_metrics = evaluate_model(model, val_ml, threshold)
    test_metrics = evaluate_model(model, test, threshold)
    latency = measure_latency(model, test, threshold)

    models_path = output_path / "models"
    results_path = output_path / "results"

    models_path.mkdir(parents=True, exist_ok=True)
    results_path.mkdir(parents=True, exist_ok=True)

    artifact = {
        "model": model,
        "threshold": threshold,
        "language": language,
        "algorithm": "LogisticRegression",
        "hyperparameters": {
            "analyzer": "char",
            "ngram_range": (3, 5),
            "C": 1.0,
            "class_weight": "balanced",
            "max_features": 50000
        }
    }

    joblib.dump(
        artifact,
        models_path / f"lr_{language}.joblib"
    )

    results = {
        "Dataset": language.upper(),
        "Threshold": threshold,
        "Random_state": RANDOM_STATE,
        "Train_time_s": train_time,
        "Train_size": len(train_ml),
        "Validation_size": len(val_ml),
        "Test_size": len(test),
        "Validation": val_metrics,
        "Test": test_metrics,
        "Latency": latency
    }

    with open(
        results_path / f"lr_{language}_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            results, file,
            ensure_ascii=False,
            indent=4
        )

    print(json.dumps(results, indent=4))
    print("Model and metrics saved.")


# Обработка параметров запуска

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--language",
        choices=["ru", "en", "both"],
        default="both"
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/processed")
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("trainer_output")
    )

    args = parser.parse_args()

    languages = (
        ["ru", "en"]
        if args.language == "both"
        else [args.language]
    )

    for language in languages:
        train_language(
            language,
            args.data_dir,
            args.output_dir
        )


if __name__ == "__main__":
    main()
