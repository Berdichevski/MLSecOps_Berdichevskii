from fastapi.testclient import TestClient

from security_classifier import api


class DummyClassifier:
    def predict_with_names(self, frame):
        import pandas as pd

        return pd.DataFrame(
            {
                "event_id": frame["EVENT_ID"].tolist(),
                "label_pred": list(range(len(frame))),
                "label_name_pred": ["benign" for _ in range(len(frame))],
            }
        )


def test_predict_endpoint_returns_required_fields():
    api.app.dependency_overrides[api.get_classifier] = lambda: DummyClassifier()
    client = TestClient(api.app)

    response = client.post(
        "/predict",
        json={
            "samples": [
                {
                    "EVENT_ID": "event-1",
                    "MATCHED_VARIABLE_VALUE": "hello",
                }
            ]
        },
    )

    api.app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json() == [{"event_id": "event-1", "label_pred": 0}]


def test_predict_endpoint_preserves_batch_order():
    api.app.dependency_overrides[api.get_classifier] = lambda: DummyClassifier()
    client = TestClient(api.app)

    response = client.post(
        "/predict",
        json={
            "samples": [
                {"EVENT_ID": "event-1", "MATCHED_VARIABLE_VALUE": "hello"},
                {"EVENT_ID": "event-2", "MATCHED_VARIABLE_VALUE": "world"},
                {"EVENT_ID": "event-3", "MATCHED_VARIABLE_VALUE": "again"},
            ]
        },
    )

    api.app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json() == [
        {"event_id": "event-1", "label_pred": 0},
        {"event_id": "event-2", "label_pred": 1},
        {"event_id": "event-3", "label_pred": 2},
    ]


def test_predict_endpoint_accepts_plain_list_payload():
    api.app.dependency_overrides[api.get_classifier] = lambda: DummyClassifier()
    client = TestClient(api.app)

    response = client.post("/predict", json=[{"EVENT_ID": "event-1", "MATCHED_VARIABLE_VALUE": "hello"}])

    api.app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json() == [{"event_id": "event-1", "label_pred": 0}]


def test_predict_endpoint_rejects_invalid_payload():
    api.app.dependency_overrides[api.get_classifier] = lambda: DummyClassifier()
    client = TestClient(api.app)

    response = client.post("/predict", json={"EVENT_ID": "event-1"})

    api.app.dependency_overrides.clear()

    assert response.status_code == 422


def test_labels_endpoint_returns_class_mapping():
    client = TestClient(api.app)

    response = client.get("/labels")

    assert response.status_code == 200
    assert response.json()["0"] == "benign"
    assert response.json()["1"] == "sql_injection"
