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
