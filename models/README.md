# Артефакты модели

Первую версию модели можно обучить одной командой:

```bash
python -m security_classifier.train --data data/raw/http.csv --model models/security_classifier.joblib
```

API для предсказаний по умолчанию берет `models/security_classifier.joblib`.
Другой путь можно передать через переменную окружения `MODEL_PATH`.
