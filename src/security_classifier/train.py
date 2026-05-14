from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from security_classifier.data import drop_duplicate_events, read_events_csv
from security_classifier.labeling import LABEL_TO_ID, add_weak_labels
from security_classifier.model import SecurityClassifier, choose_attack_threshold, make_pipeline


@dataclass
class ProgressBar:
    total: int
    enabled: bool = True
    width: int = 28
    current: int = 0

    def __post_init__(self) -> None:
        self.started_at = time.perf_counter()

    def step(self, message: str) -> None:
        if not self.enabled:
            return
        self.current += 1
        done = min(self.current, self.total)
        filled = round(self.width * done / self.total)
        bar = "#" * filled + "." * (self.width - filled)
        percent = round(100 * done / self.total)
        elapsed = time.perf_counter() - self.started_at
        print(f"[{done:02d}/{self.total:02d}] [{bar}] {percent:3d}% {message} ({elapsed:.1f} сек)", flush=True)


def _json_default(value):
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Объект типа {type(value).__name__} не удалось сохранить в JSON")


def train(
    data_path: str,
    model_path: str,
    reports_dir: str = "reports",
    test_size: float = 0.2,
    min_recall: float = 0.98,
    random_state: int = 42,
    show_progress: bool = True,
    model_verbose: bool = False,
    max_iter: int = 1_000,
) -> dict:
    progress = ProgressBar(total=10, enabled=show_progress)

    progress.step("читаем CSV и проверяем битые строки")
    df_raw, load_report = read_events_csv(data_path)

    progress.step("убираем полные дубли признаков")
    df = drop_duplicate_events(df_raw)

    progress.step("строим слабую разметку по сигнатурам атак")
    labeled = add_weak_labels(df)

    progress.step("делим данные на train и validation")
    train_df, valid_df = train_test_split(
        labeled,
        test_size=test_size,
        random_state=random_state,
        stratify=labeled["label_name"],
    )

    progress.step("обучаем бинарную модель attack / benign")
    binary_model = make_pipeline(max_iter=max_iter, model_verbose=int(model_verbose))
    binary_model.fit(train_df, train_df["is_attack"])

    progress.step("подбираем порог под высокий recall атак")
    attack_proba = binary_model.predict_proba(valid_df)[:, 1]
    threshold, threshold_metrics = choose_attack_threshold(valid_df["is_attack"].to_numpy(), attack_proba, min_recall=min_recall)
    binary_pred = (attack_proba >= threshold).astype(int)

    progress.step("обучаем модель семейства атаки")
    attack_train = train_df[train_df["is_attack"] == 1]
    attack_valid = valid_df[valid_df["is_attack"] == 1]
    attack_model = None
    attack_report: dict = {}
    if not attack_train.empty and attack_train["label_name"].nunique() > 1:
        attack_model = make_pipeline(max_features=80_000, max_iter=max_iter, model_verbose=int(model_verbose))
        attack_model.fit(attack_train, attack_train["label_name"])
        attack_pred = attack_model.predict(attack_valid)
        attack_report = classification_report(attack_valid["label_name"], attack_pred, zero_division=0, output_dict=True)

    progress.step("считаем метрики")
    metrics = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "data_path": data_path,
        "load_report": load_report.__dict__,
        "rows_after_dedup": int(len(labeled)),
        "duplicate_rows_removed": int(len(df_raw) - len(labeled)),
        "label_to_id": LABEL_TO_ID,
        "label_distribution": labeled["label_name"].value_counts().to_dict(),
        "binary_threshold": threshold_metrics,
        "max_iter": max_iter,
        "model_verbose": model_verbose,
        "binary_classification_report": classification_report(valid_df["is_attack"], binary_pred, zero_division=0, output_dict=True),
        "binary_confusion_matrix": confusion_matrix(valid_df["is_attack"], binary_pred).tolist(),
        "attack_classification_report": attack_report,
    }

    model = SecurityClassifier(
        binary_model=binary_model,
        attack_model=attack_model,
        attack_threshold=threshold,
        label_to_id=LABEL_TO_ID,
        id_to_label={value: key for key, value in LABEL_TO_ID.items()},
        metrics=metrics,
    )

    progress.step("сохраняем модель")
    model_path_obj = Path(model_path)
    model_path_obj.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(model_path_obj))

    progress.step("сохраняем отчеты")
    reports_path = Path(reports_dir)
    reports_path.mkdir(parents=True, exist_ok=True)
    (reports_path / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")
    (
        labeled["label_name"]
        .value_counts()
        .rename_axis("label_name")
        .reset_index(name="count")
        .to_csv(reports_path / "label_distribution.csv", index=False)
    )

    preview = labeled[["EVENT_ID", "MATCHED_VARIABLE_SRC", "MATCHED_VARIABLE_NAME", "MATCHED_VARIABLE_VALUE", "label_name", "label_id"]].head(200)
    preview.to_csv(reports_path / "weak_labels_preview.csv", index=False)
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Обучить классификатор HTTP-запросов для СЗИ.", add_help=False)
    parser._optionals.title = "параметры"
    parser.add_argument("-h", "--help", action="help", help="Показать справку и выйти.")
    parser.add_argument("--data", default="data/raw/http.csv", help="Путь к исходному CSV.")
    parser.add_argument("--model", default="models/security_classifier.joblib", help="Куда сохранить модель.")
    parser.add_argument("--reports-dir", default="reports", help="Куда положить метрики и отчеты по разметке.")
    parser.add_argument("--min-recall", type=float, default=0.98, help="Минимальный recall по атакам при подборе порога.")
    parser.add_argument("--max-iter", type=int, default=1_000, help="Максимальное число итераций solver'а для каждой модели.")
    parser.add_argument("--model-verbose", action="store_true", help="Показывать внутренние итерации sklearn-модели.")
    parser.add_argument("--quiet", action="store_true", help="Не показывать шкалу прогресса по этапам обучения.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = train(
        data_path=args.data,
        model_path=args.model,
        reports_dir=args.reports_dir,
        min_recall=args.min_recall,
        show_progress=not args.quiet,
        model_verbose=args.model_verbose,
        max_iter=args.max_iter,
    )
    print(json.dumps(metrics["binary_threshold"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
