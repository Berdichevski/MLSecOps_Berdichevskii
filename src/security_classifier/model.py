from __future__ import annotations

from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from security_classifier.features import dataframe_to_text
from security_classifier.labeling import ID_TO_LABEL, LABEL_TO_ID


def make_pipeline(max_features: int = 120_000, max_iter: int = 1_000, model_verbose: int = 0) -> Pipeline:
    return Pipeline(
        steps=[
            ("text", FunctionTransformer(dataframe_to_text, validate=False)),
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=2,
                    max_features=max_features,
                    lowercase=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=max_iter,
                    solver="saga",
                    random_state=42,
                    verbose=model_verbose,
                ),
            ),
        ]
    )


def choose_attack_threshold(y_true: np.ndarray, attack_proba: np.ndarray, min_recall: float = 0.98) -> tuple[float, dict]:
    best: tuple[float, float, float, float] | None = None
    fallback: tuple[float, float, float, float] | None = None

    for threshold in np.linspace(0.05, 0.95, 91):
        y_pred = (attack_proba >= threshold).astype(int)
        precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
        candidate = (float(threshold), float(precision), float(recall), float(f1))
        if recall >= min_recall and (best is None or (precision, threshold) > (best[1], best[0])):
            best = candidate
        if fallback is None or f1 > fallback[3]:
            fallback = candidate

    selected = best or fallback or (0.5, 0.0, 0.0, 0.0)
    return selected[0], {
        "threshold": selected[0],
        "precision": selected[1],
        "recall": selected[2],
        "f1": selected[3],
        "target_min_recall": min_recall,
    }


@dataclass
class SecurityClassifier:
    binary_model: BaseEstimator
    attack_model: BaseEstimator | None
    attack_threshold: float
    label_to_id: dict[str, int]
    id_to_label: dict[int, str]
    metrics: dict

    def predict_dataframe(self, frame: pd.DataFrame) -> list[int]:
        attack_proba = self.binary_model.predict_proba(frame)[:, 1]
        is_attack = attack_proba >= self.attack_threshold
        predictions = np.zeros(len(frame), dtype=int)

        if self.attack_model is not None and is_attack.any():
            attack_labels = self.attack_model.predict(frame.loc[is_attack])
            predictions[is_attack] = [self.label_to_id[str(label)] for label in attack_labels]

        return predictions.tolist()

    def predict_with_names(self, frame: pd.DataFrame) -> pd.DataFrame:
        label_pred = self.predict_dataframe(frame)
        return pd.DataFrame(
            {
                "event_id": frame["EVENT_ID"].astype(str).tolist(),
                "label_pred": label_pred,
                "label_name_pred": [self.id_to_label[int(label)] for label in label_pred],
            }
        )

    def save(self, path: str) -> None:
        joblib.dump(
            {
                "binary_model": self.binary_model,
                "attack_model": self.attack_model,
                "attack_threshold": self.attack_threshold,
                "label_to_id": self.label_to_id,
                "id_to_label": self.id_to_label,
                "metrics": self.metrics,
            },
            path,
        )

    @classmethod
    def load(cls, path: str) -> "SecurityClassifier":
        payload = joblib.load(path)
        return cls(
            binary_model=payload["binary_model"],
            attack_model=payload.get("attack_model"),
            attack_threshold=float(payload["attack_threshold"]),
            label_to_id=payload.get("label_to_id", LABEL_TO_ID),
            id_to_label={int(key): value for key, value in payload.get("id_to_label", ID_TO_LABEL).items()},
            metrics=payload.get("metrics", {}),
        )
