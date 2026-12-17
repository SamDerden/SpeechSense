# SpeechSense

Сервис классификации тональности русскоязычных голосовых и текстовых сообщений в Telegram. Классы: 0 Neutral, 1 Positive, 2 Negative. OOD — отдельный статус.

[Telegram-бот](https://t.me/SpeechSenceBot) · [Итоговый ноутбук](https://colab.research.google.com/github/SamDerden/SpeechSense/blob/main/notebooks/09_final_homework.ipynb) · [Управляющий ноутбук](notebooks/00_Kaggle_runner.ipynb) · [Data Protocol V2](docs/DATA_PROTOCOL_V2.md)

[Архитектура](docs/ARCHITECTURE.md) · [Требования](docs/REQUIREMENTS.md) · [Политика сохранения экспериментов](docs/EXPERIMENT_MIGRATION.md) · [Сценарий защиты](docs/ACADEMIC_DEFENSE.md)

Исходный архив сохранён. V2: 223 998 записей, Train/Validation/Test 167 999/33 599/22 400, подтверждены нулевые пересечения проверяемых ключей. Исторический V1 сохранён. Полноценная научная оценка V2 требует GATE A/B; smoke не заменяет Full. Подтверждённая конфигурация Railway использует ревизию `cbfd666cb7d5f9e87659cf1bbdc113a668b62969`; новые исследовательские веса пока не развёрнуты.

## Production и исследование

Production: один лучший одиночный дообученный трансформер + OOD + Whisper Small INT8. Остальные модели и ансамбли — только исследование; они не развёртываются в Railway. Общий научный рейтинг и выбор production-кандидата фиксируются отдельно по Validation.

## OOD — исследования и приёмка 17.12.2026

[Исполненный ноутбук OOD](notebooks/07_OOD_detection.ipynb) · [Результаты и воспроизведение](reports/ood_completion/README.md) · [Карточка модели и данных](reports/ood_completion/MODEL_DATA_CARD.md) · [Установка и откат](reports/ood_completion/DEPLOY_ROLLBACK.md).

На полном sentiment Validation V2 (33 599 отзывов) исправленный каскад отклонил 29 вместо 189 (0.0863% вместо 0.5625%). В отдельной синтетической OOD-серии combined word+char LR показал Macro-F1 1.0 на 420 Validation и 414 synthetic holdout. Это не независимая оценка естественной речи. Сохранены baseline, артефакты и фактические outputs. Безопасный JSON-формат и API проверены в CI на синтетическом fixture; настоящее production переключение не выполнялось.

Дополнительная техническая приёмка: [52/52 Python и 23/23 Docker](reports/ood_completion/ACCEPTANCE_2026-12-17.md) — обученный синтетический fixture, без реальных production-весов. Общий FRR V2 на отзывах 0.0863%, но пропуск коротких отзывов (≤30 символов) 97.22%, сохраняется перекос по тональностям. Production gate не пройден, Railway не изменён.
