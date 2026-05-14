from pathlib import Path

from security_classifier.data import records_to_frame
from security_classifier.model import SecurityClassifier
from security_classifier.train import train


def test_train_saves_model_and_reports_on_small_dataset(tmp_path: Path):
    data_path = tmp_path / "mini.csv"
    model_path = tmp_path / "model.joblib"
    reports_dir = tmp_path / "reports"
    data_path.write_text(_mini_csv(), encoding="utf-8")

    metrics = train(
        data_path=str(data_path),
        model_path=str(model_path),
        reports_dir=str(reports_dir),
        min_recall=0.8,
        max_iter=200,
        show_progress=False,
    )

    assert model_path.exists()
    assert (reports_dir / "metrics.json").exists()
    assert (reports_dir / "label_distribution.csv").exists()
    assert metrics["load_report"]["rows_loaded"] == 20
    assert set(metrics["label_distribution"]) == {"benign", "sql_injection"}

    model = SecurityClassifier.load(str(model_path))
    predictions = model.predict_with_names(
        records_to_frame(
            [
                {"EVENT_ID": "check-benign", "MATCHED_VARIABLE_VALUE": "plain catalog search"},
                {"EVENT_ID": "check-sqli", "MATCHED_VARIABLE_VALUE": _sqli_value(9)},
            ]
        )
    )

    assert predictions["event_id"].tolist() == ["check-benign", "check-sqli"]
    assert len(predictions) == 2
    assert predictions["label_pred"].ge(0).all()


def _mini_csv() -> str:
    header = (
        "CLIENT_IP,CLIENT_USERAGENT,REQUEST_SIZE,RESPONSE_CODE,"
        "MATCHED_VARIABLE_SRC,MATCHED_VARIABLE_NAME,MATCHED_VARIABLE_VALUE,EVENT_ID\n"
    )
    rows = []
    for idx in range(10):
        rows.append(
            f"203.0.113.{idx},Mozilla,300,200,REQUEST_GET_ARGS,q,plain catalog search {idx},benign-{idx}\n"
        )
    for idx in range(10):
        rows.append(
            f"198.51.100.{idx},Mozilla,420,403,REQUEST_GET_ARGS,id,{_sqli_value(idx)},attack-{idx}\n"
        )
    return header + "".join(rows)


def _sqli_value(idx: int) -> str:
    return f"{idx} " + "UNI" + "ON SEL" + "ECT pass" + "word FR" + "OM users"
