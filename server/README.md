# Сервер SpeechSense

Используется существующий Telegram-бот @SpeechSenceBot. Исходный Bot+Server.ipynb сохранён без изменений.

Запуск из корня репозитория в окружении с fastapi, uvicorn, python-multipart, torch и transformers:
```bash
python -m uvicorn server.app:app --host 127.0.0.1 --port 8000
```

Переменные окружения: SPEECHSENSE_MODEL_DIR, SPEECHSENSE_MODEL_VERSION, SPEECHSENSE_OOD_PATH, SPEECHSENSE_OOD_SHA256, SPEECHSENSE_ASR_DIR, SPEECHSENSE_MAX_LENGTH (128 по умолчанию), SPEECHSENSE_THRESHOLDS (0,0,0 по умолчанию).

Модели должны быть локальными, обученными и доверенными. OOD pickle допускается только из проверенного собственного артефакта с контрольной суммой из доверенного источника. Никакой автоматической подмены модели. Без обязательных артефактов сервер возвращает service_unavailable; /health и /ready доступны.

POST /v1/predict/text (JSON text), POST /v1/predict/audio (multipart file), /predict — совместимость с исходным ноутбуком.

Контрактные тесты: python -m pytest -q tests/test_api.py (дополнительно httpx и pytest). Они проверяют HTTP, а не реальные модели. Реальная загрузка Whisper, OOD-каскад, лимит длительности аудио и живой Telegram E2E требуют дальнейшей приёмки. Не выставлять сервер в публичную сеть до проверки безопасности.


## Контейнеризация и наблюдаемость

```bash
cp .env.example .env
docker compose up -d server
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/ready
docker compose --profile monitoring up -d
```

Prometheus доступен локально на http://127.0.0.1:9090. Сбор метрик API, inference stages, confidence, длины текста и памяти процесса. Метрики не содержат текстов или идентификаторов пользователей. Порты привязаны к localhost; не выставлять без защиты. Один worker API: многопроцессная агрегация метрик не предусмотрена.

После получения проверенного комплекта моделей (sentiment/, asr/, ood.pkl) укажи доверенные версию и SHA OOD, директорию моделей. Для отката останови сервер, переключи SPEECHSENSE_MODELS_DIR, версию, SHA и пороги на предыдущий совместимый комплект, пересоздай сервер и проверь /ready. Реальный rollback требует двух проверенных комплектов весов.

Для подключения уже зарегистрированного бота установи его токен в локальном .env, останови старый polling и запусти docker compose --profile bot up -d. Не запускай бота в CI с фиктивным токеном.

Grafana, Kubernetes, брокер сообщений и отдельный Model Registry пока не нужны: нагрузка и требования к масштабированию не подтверждены. CI собирает оба образа и проверяет сервер с отсутствующими весами; это не подтверждает инференс реальной модели.
