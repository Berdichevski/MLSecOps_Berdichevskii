from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

EXPECTED_COLUMNS = [
    "CLIENT_IP",
    "CLIENT_USERAGENT",
    "REQUEST_SIZE",
    "RESPONSE_CODE",
    "MATCHED_VARIABLE_SRC",
    "MATCHED_VARIABLE_NAME",
    "MATCHED_VARIABLE_VALUE",
    "EVENT_ID",
]

FEATURE_COLUMNS = [
    "CLIENT_IP",
    "CLIENT_USERAGENT",
    "REQUEST_SIZE",
    "RESPONSE_CODE",
    "MATCHED_VARIABLE_SRC",
    "MATCHED_VARIABLE_NAME",
    "MATCHED_VARIABLE_VALUE",
]


@dataclass(frozen=True)
class LoadReport:
    path: str
    rows_read: int
    rows_loaded: int
    malformed_rows: int


def _clean_record(row: dict[str, str | None]) -> dict[str, str]:
    return {column: (row.get(column) or "") for column in EXPECTED_COLUMNS}


def records_to_frame(records: Iterable[dict]) -> pd.DataFrame:
    """Приводит записи из API или CSV к единому виду для модели."""
    normalized = []
    for idx, record in enumerate(records):
        item = {column: str(record.get(column, record.get(column.lower(), "")) or "") for column in EXPECTED_COLUMNS}
        if not item["EVENT_ID"]:
            item["EVENT_ID"] = str(record.get("event_id", record.get("id", idx)) or idx)
        normalized.append(item)

    return enrich_frame(pd.DataFrame.from_records(normalized, columns=EXPECTED_COLUMNS))


def enrich_frame(df: pd.DataFrame) -> pd.DataFrame:
    for column in EXPECTED_COLUMNS:
        if column not in df.columns:
            df[column] = ""
    df = df[EXPECTED_COLUMNS].copy()
    for column in EXPECTED_COLUMNS:
        df[column] = df[column].fillna("").astype(str)

    df["REQUEST_SIZE_NUM"] = pd.to_numeric(df["REQUEST_SIZE"], errors="coerce").fillna(0).clip(lower=0)
    df["RESPONSE_CODE_NUM"] = pd.to_numeric(df["RESPONSE_CODE"], errors="coerce").fillna(0).clip(lower=0)
    return df


def read_events_csv(path: str | Path, limit: int | None = None) -> tuple[pd.DataFrame, LoadReport]:
    """Читает исходный CSV и отдельно считает строки, которые нельзя разобрать просто.

    В датасете есть несколько записей с сырыми payload-фрагментами: они ломают
    обычные границы CSV-строк. Такие строки попадают
    в счетчик `malformed_rows`.
    """
    path = Path(path)
    records: list[dict[str, str]] = []
    malformed = 0
    rows_read = 0

    with path.open(newline="", encoding="utf-8", errors="replace") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != EXPECTED_COLUMNS:
            raise ValueError(f"Неожиданный заголовок CSV: {reader.fieldnames}")

        for row in reader:
            rows_read += 1
            if None in row or len(row) != len(EXPECTED_COLUMNS) or not row.get("EVENT_ID"):
                malformed += 1
                continue
            records.append(_clean_record(row))
            if limit is not None and len(records) >= limit:
                break

    frame = enrich_frame(pd.DataFrame.from_records(records, columns=EXPECTED_COLUMNS))
    report = LoadReport(
        path=str(path),
        rows_read=rows_read,
        rows_loaded=len(frame),
        malformed_rows=malformed,
    )
    return frame, report


def drop_duplicate_events(df: pd.DataFrame) -> pd.DataFrame:
    """Убирает полные дубли признаков и оставляет первый `EVENT_ID`."""
    return df.drop_duplicates(subset=FEATURE_COLUMNS, keep="first").reset_index(drop=True)
