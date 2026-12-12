# Подготовка текста и числовых признаков для нового сообщения.
# Правила соответствуют подготовке данных 01_data_preparation.ipynb
import re

import numpy as np


def prepare_text(text: str) -> str:
    text = re.sub(
        r"<emoji>(.*?)</emoji>",
        lambda match: " emoji_" + (
            "_".join(match.group(1).split()) or "unknown"
        ) + " ",
        text,
    )
    return re.sub(r"\s+", " ", text).strip()


def numeric_features(text: str) -> dict:
    words = text.split()

    return {
        "text_length": len(text),
        "word_count": len(words),
        "avg_word_length": (
            float(np.mean([len(word) for word in words]))
            if words else 0.0
        ),
        "exclamation_count": text.count("!"),
        "question_count": text.count("?"),
        "digit_count": len(re.findall(r"\d", text)),
        "uppercase_count": sum(char.isupper() for char in text),
        "emoji_count": len(re.findall(r"\bemoji_\w+", text)),
    }