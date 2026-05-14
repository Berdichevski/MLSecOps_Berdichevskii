from __future__ import annotations

import argparse
from pathlib import Path

import httpx
import pandas as pd

from security_classifier.data import read_events_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Отправить события из CSV в API и сохранить ответы модели.", add_help=False)
    parser._optionals.title = "параметры"
    parser.add_argument("-h", "--help", action="help", help="Показать справку и выйти.")
    parser.add_argument("--input", required=True, help="CSV с теми же колонками, что и в выданном датасете.")
    parser.add_argument("--output", default="predictions.csv", help="Путь для CSV с предсказаниями.")
    parser.add_argument("--url", default="http://localhost:8000/predict", help="Адрес метода /predict.")
    parser.add_argument("--batch-size", type=int, default=256, help="Размер пачки для одного POST-запроса.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame, report = read_events_csv(args.input)
    predictions = []

    with httpx.Client(timeout=60) as client:
        for start in range(0, len(frame), args.batch_size):
            batch = frame.iloc[start : start + args.batch_size].to_dict(orient="records")
            response = client.post(args.url, json={"samples": batch})
            response.raise_for_status()
            predictions.extend(response.json())

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(predictions).to_csv(output, index=False)
    print(f"загружено={report.rows_loaded} битых_строк={report.malformed_rows} сохранено={output}")


if __name__ == "__main__":
    main()
