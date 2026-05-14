from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

from security_classifier.data import records_to_frame
from security_classifier.model import SecurityClassifier


@lru_cache(maxsize=4)
def load_classifier(model_path: str) -> SecurityClassifier:
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Артефакт модели не найден: {path}")
    return SecurityClassifier.load(str(path))


def predict_records(records: list[dict], classifier: SecurityClassifier) -> pd.DataFrame:
    frame = records_to_frame(records)
    return classifier.predict_with_names(frame)
