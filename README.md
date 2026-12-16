# SpeechSense

Сервис классификации тональности русскоязычных голосовых и текстовых отзывов в Telegram. Классы: 0 Neutral, 1 Positive, 2 Negative. OOD — отдельный статус.

[Telegram-бот](https://t.me/SpeechSenceBot) · [Итоговый ноутбук](https://colab.research.google.com/github/SamDerden/SpeechSense/blob/main/notebooks/09_final_homework.ipynb) · [Управляющий ноутбук](notebooks/00_Kaggle_runner.ipynb) · [Data Protocol V2](docs/DATA_PROTOCOL_V2.md)

[Архитектура](docs/ARCHITECTURE.md) · [Требования](docs/REQUIREMENTS.md) · [Политика сохранения экспериментов](docs/EXPERIMENT_MIGRATION.md) · [Сценарий защиты](docs/ACADEMIC_DEFENSE.md)

Исходный архив сохранён. V2: 223 998 записей, Train/Validation/Test 167 999/33 599/22 400, подтверждены нулевые пересечения проверяемых ключей. Исторический V1 сохранён. Полноценная научная оценка V2 требует GATE A/B; smoke не заменяет Full. Подтверждённая конфигурация Railway использует ревизию `cbfd666cb7d5f9e87659cf1bbdc113a668b62969`; новые исследовательские веса пока не развёрнуты.

## Production и исследование

Production: один лучший одиночный дообученный трансформер + OOD + Whisper Small INT8. Остальные модели и ансамбли — только исследование; они не развёртываются в Railway. Общий научный рейтинг и выбор production-кандидата фиксируются отдельно по Validation.
