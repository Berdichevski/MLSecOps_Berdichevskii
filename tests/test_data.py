from pathlib import Path

from security_classifier.data import read_events_csv, records_to_frame


def test_read_events_csv_skips_malformed_rows(tmp_path: Path):
    csv_path = tmp_path / "events.csv"
    csv_path.write_text(
        "CLIENT_IP,CLIENT_USERAGENT,REQUEST_SIZE,RESPONSE_CODE,MATCHED_VARIABLE_SRC,MATCHED_VARIABLE_NAME,MATCHED_VARIABLE_VALUE,EVENT_ID\n"
        "127.0.0.1,Mozilla,10,200,REQUEST_GET_ARGS,q,hello,e1\n"
        "broken,row\n"
        "127.0.0.2,Mozilla,11,404,REQUEST_URI,,/missing-page,e2\n",
        encoding="utf-8",
    )

    frame, report = read_events_csv(csv_path)

    assert len(frame) == 2
    assert report.malformed_rows == 1


def test_records_to_frame_accepts_lowercase_event_id():
    frame = records_to_frame([{"event_id": "abc", "matched_variable_value": "hello"}])

    assert frame.loc[0, "EVENT_ID"] == "abc"


def test_records_to_frame_fills_missing_columns_and_numeric_features():
    frame = records_to_frame([{"EVENT_ID": "abc", "REQUEST_SIZE": "-10", "RESPONSE_CODE": "not-a-code"}])

    assert frame.loc[0, "CLIENT_IP"] == ""
    assert frame.loc[0, "REQUEST_SIZE_NUM"] == 0
    assert frame.loc[0, "RESPONSE_CODE_NUM"] == 0


def test_read_events_csv_rejects_unexpected_header(tmp_path: Path):
    csv_path = tmp_path / "events.csv"
    csv_path.write_text("wrong,header\n1,2\n", encoding="utf-8")

    try:
        read_events_csv(csv_path)
    except ValueError as exc:
        assert "CSV" in str(exc)
    else:
        raise AssertionError("read_events_csv should reject unexpected headers")
