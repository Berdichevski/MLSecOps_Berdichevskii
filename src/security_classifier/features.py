from __future__ import annotations

import re

import pandas as pd

from security_classifier.data import EXPECTED_COLUMNS
from security_classifier.labeling import normalize_text

SPACE_RE = re.compile(r"\s+")


def _bucket_response_code(value: object) -> str:
    try:
        code = int(float(value))
    except (TypeError, ValueError):
        return "code_unknown"
    if code <= 0:
        return "code_unknown"
    return f"code_{code // 100}xx"


def _bucket_request_size(value: object) -> str:
    try:
        size = float(value)
    except (TypeError, ValueError):
        return "size_unknown"
    if size < 500:
        return "size_tiny"
    if size < 2_000:
        return "size_small"
    if size < 10_000:
        return "size_medium"
    return "size_large"


def row_to_text(row: pd.Series | dict) -> str:
    pieces = [
        f"ip={row.get('CLIENT_IP', '')}",
        f"ua={row.get('CLIENT_USERAGENT', '')}",
        f"src={row.get('MATCHED_VARIABLE_SRC', '')}",
        f"name={row.get('MATCHED_VARIABLE_NAME', '')}",
        f"value={row.get('MATCHED_VARIABLE_VALUE', '')}",
        _bucket_response_code(row.get("RESPONSE_CODE", "")),
        _bucket_request_size(row.get("REQUEST_SIZE", "")),
    ]
    normalized = [SPACE_RE.sub(" ", normalize_text(piece)).strip() for piece in pieces]
    return " ".join(piece for piece in normalized if piece)


def dataframe_to_text(frame: pd.DataFrame) -> list[str]:
    if not isinstance(frame, pd.DataFrame):
        frame = pd.DataFrame(frame, columns=EXPECTED_COLUMNS)
    for column in EXPECTED_COLUMNS:
        if column not in frame.columns:
            frame[column] = ""
    return [row_to_text(row) for _, row in frame[EXPECTED_COLUMNS].fillna("").iterrows()]
