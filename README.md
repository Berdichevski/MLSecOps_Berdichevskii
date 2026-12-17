# Классификация HTTP-событий

Модель на Python классифицирует HTTP-события по слабой разметке. Сервис на FastAPI принимает события и возвращает предсказанные классы.

Ход эксперимента описан в [отчёте](reports/experiment_summary.md). Численные результаты лежат в [metrics.json](reports/metrics.json), примеры предсказаний в [sample_predictions.csv](reports/sample_predictions.csv).

## Быстрый старт

```bash
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Обучить модель заново:

```bash
.\.venv\Scripts\python.exe -m security_classifier.train --data data/raw/http.csv --model models/security_classifier.joblib --reports-dir reports
```

Во время обучения показывается шкала прогресса по шагам процесса. Если хочется увидеть еще и внутренние итерации `LogisticRegression`, можно добавить:

```bash
.\.venv\Scripts\python.exe -m security_classifier.train --data data/raw/http.csv --model models/security_classifier.joblib --reports-dir reports --model-verbose
```

Если нужен тихий режим для CI или логов:

```bash
.\.venv\Scripts\python.exe -m security_classifier.train --data data/raw/http.csv --model models/security_classifier.joblib --reports-dir reports --quiet
```

Запустить API:

```bash
.\.venv\Scripts\uvicorn.exe security_classifier.api:app --host 0.0.0.0 --port 8000
```

Проверить сервис:

```bash
curl -X POST http://localhost:8000/predict ^
  -H "Content-Type: application/json" ^
  -d "{\"samples\":[{\"EVENT_ID\":\"demo-1\",\"MATCHED_VARIABLE_SRC\":\"REQUEST_GET_ARGS\",\"MATCHED_VARIABLE_NAME\":\"id\",\"MATCHED_VARIABLE_VALUE\":\"1 UNION ALL SELECT password FROM users\"}]}"
```

Ответ содержит то, что требуется в постановке:

```json
[{"event_id": "demo-1", "label_pred": 1}]
```

## Пример отправки CSV

```bash
.\.venv\Scripts\python.exe scripts/predict_csv.py --input data/raw/http.csv --output reports/predictions.csv --url http://localhost:8000/predict
```

Для быстрой проверки без полного датасета есть маленький пример:

```bash
.\.venv\Scripts\python.exe scripts/predict_csv.py --input data/sample/http_sample.csv --output reports/sample_predictions.csv --url http://localhost:8000/predict
```

## Docker

```bash
docker build -t security-request-classifier .
docker run --rm -p 8000:8000 security-request-classifier
```

## Текущая модель

На текущем разбиении по слабой разметке бинарная часть дает:

- recall по атакам: `0.981`
- precision по атакам: `0.938`
- F1 по атакам: `0.959`
