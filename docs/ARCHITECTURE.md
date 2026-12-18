# Архитектура SpeechSense

Telegram (aiogram) → HTTP API (FastAPI) → Whisper ASR (для аудио) → предобработка → OOD → классификатор тональности → JSON → Telegram. Бот и сервер разделены. OOD не является нейтральным классом. Низкая уверенность и ошибка ASR обрабатываются отдельно.

## Структура
- data/ — исходные данные вне Git, схема, контрольные суммы и инструкция загрузки.
- notebooks/01_EDA.ipynb
- notebooks/02_classical_models.ipynb
- notebooks/03_neural_networks.ipynb
- [Kaggle V5](https://www.kaggle.com/code/samderden/speechsense-transformers-v2-v4) / [GitHub Notebook](../notebooks/Kaggle_Transformers_V2.ipynb) — активная исследовательская серия трансформеров V2; `notebooks/04_transformers.ipynb` сохраняет прежний учебный маршрут.
- notebooks/05_model_optimization.ipynb — только межсемейные ансамбли и сравнение; Optuna LogReg и fastText supervised в 02, все эксперименты с трансформерами в 04, FastText embeddings в 03.
- notebooks/06_ASR_TTS.ipynb
- notebooks/07_OOD_detection.ipynb
- notebooks/08_final_comparison.ipynb
- notebooks/09_final_homework.ipynb — объединённый воспроизводимый блокнот
- notebooks/originals/ — неизменённые исходные исследования, если доступны; архивы вне Git при превышении лимитов.
- src/ — dataset, preprocessing, metrics, sentiment, asr, ood, pipeline.
- models/ — manifest, конфигурации, label mapping, ссылки и контрольные суммы весов.
- reports/ — EDA, результаты по семействам, анализ ошибок, итоговое сравнение, реестр экспериментов.
- server/ — FastAPI, схемы и endpoints.
- telegram_bot/ — aiogram, handlers, config.
- tests/ — модульные и сквозные тесты.
- docs/ — архитектура, требования, политика переноса.
- requirements.txt, .env.example, .gitignore, Dockerfile.

## Протокол
Единый train/validation/test; выбор модели и гиперпараметров только на validation; test для итоговой оценки. Macro-F1 основная метрика, accuracy дополнительная; weighted-F1, per-class precision/recall/F1, PR-AUC OvR, confusion matrix, скорость и размер. Исторические метрики отдельно. Маппинг 0 neutral, 1 positive, 2 negative. 

## Разделение Research и Production

Production-контракт предусматривает ровно три активные модели: один финальный дообученный sentiment-трансформер, один OOD-классификатор и Whisper Small INT8 (ASR). Текстовый ввод минует ASR; OOD — отдельный статус. Telegram-бот обращается к одному FastAPI и не загружает модели самостоятельно.

Все остальные классические, нейросетевые, трансформерные эксперименты, ансамбли, stacking и дистилляция остаются исследовательскими: Colab/Kaggle, GitHub, приватные артефакты. Реестр конфигураций и подтверждённые результаты хранятся отдельно; запись в реестре не означает завершённое обучение. Общий научный лидер и лидер среди одиночных трансформеров могут отличаться; production выбирается только среди одиночных дообученных трансформеров по полному V2 Validation Macro-F1 (при равенстве — стабильный порядок идентификаторов). Дистиллированный student-трансформер или трансформер с кастомной головой допустим, если это один checkpoint и он победил по Validation. Пороговые эксперименты и ансамбли не развёртываются отдельными моделями. Test оценивает зафиксированный production-кандидат после допуска GATE B. Никакого подбора по Test. В production Railway допускаются только три утверждённых комплекта, без исследовательских checkpoint, FastText/Navec и teacher-моделей. Это требование к релизу, не заявление об активных весах. Перед релизом — проверка качества, совместимости, памяти и E2E; при несоответствии релиз блокируется, автоматической замены кандидата по Test нет.

Полный прогон только трансформеров: `TRANSFORMERS_BASELINE` или `TRANSFORMERS_ADVANCED` с `--authorize-full` и подтверждённым GATE A. Оба режима используют весь V2 Train/Validation и не запускают классические/нейросетевые серии. Повторный запуск в том же каталоге проверяет ранее завершённые checkpoint. Без явного допуска эти режимы остаются Smoke. Зафиксированное итоговое решение для всего исследования создаёт FULL после завершения всех семейств; отдельный прогон трансформеров формирует таблицу Validation без доступа к Test для оценки.

## OOD продукта
Осмысленный русский текст (в том числе диалог, короткая фраза, деловое сообщение) является ID. Не отзыв сам по себе не означает OOD; Neutral — отдельный класс sentiment. Пустое после очистки — invalid_input, ошибка ASR — asr_error. Путь серверной загрузки OOD по умолчанию legacy-pickle; новый portable-v1 — явная числовая JSON-сериализация, SHA до parsing, class order [0,1], проверка размерности/finite и запрет research artifact в production. В production должен быть один OOD, не ансамбль исследовательских вариантов. Счётчик speechsense_ood_rejections_total содержит только фиксированные причины. Исследовательские кандидаты 17.12.2026 пока не активированы; [приёмка и ограничения](../reports/ood_completion/README.md).
