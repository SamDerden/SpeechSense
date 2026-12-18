# SpeechSense

SpeechSense анализирует тональность русскоязычных текстовых и голосовых сообщений в Telegram. Для текста бот вызывает API напрямую. Для голоса сервер сначала выполняет транскрипцию Whisper, затем отправляет полученный текст в тот же конвейер. OOD-фильтр отделяет сообщения вне домена от Neutral; для OOD или ошибки сервис не возвращает выдуманную тональность.

[Бот @SpeechSenceBot](https://t.me/SpeechSenceBot) · [Публичный ноутбук Kaggle: трансформеры V2](https://www.kaggle.com/code/samderden/speechsense-transformers-v2-v4) · [Результаты и выборки](docs/RESEARCH_RESULTS.md) · [Воспроизведение](docs/REPRODUCIBILITY.md)

## Конвейер и контракт

- **Telegram + FastAPI.** Бот использует `POST /v1/predict/text` и `POST /v1/predict/audio`; обе ветки возвращают единый формат результата. Голосовой ответ содержит транскрипцию.
- **Три класса.** `0 Neutral`, `1 Positive`, `2 Negative`. OOD, ошибки ввода/ASR и недоступность модели — отдельные статусы.
- **Разделение исследования и поставки.** Релизный контракт предусматривает один дообученный sentiment-трансформер, отдельный OOD и Whisper Small INT8. Сервер проверяет локальные артефакты и контрольные суммы. Исследовательские ансамбли не являются компонентами этого контракта. Полный продакшен-комплект и его сквозная приёмка здесь не заявлены.

Подробности: [архитектура](docs/ARCHITECTURE.md), [API](docs/API_CONTRACT.md), [сервер](server/README.md), [бот](telegram_bot/README.md).

## Данные и измерения

В исходном архиве **224 264** строки. После фиксации V2 остаётся **223 998**: Train **167 999**, Validation **33 599**, Test **22 400**. Выбор модели идёт по Macro-F1 на Validation. Test не используется для подбора и не открывается до Gate B. [Протокол и контрольные суммы](docs/DATA_PROTOCOL_V2.md).

| Опыт | Выборка | Подтверждённое измерение |
|---|---|---|
| TF‑IDF + Logistic Regression | Историческая Validation | Macro-F1 **0,7482**; accuracy **0,7599** |
| BiLSTM + Navec, CrossEntropy | Историческая Validation | Macro-F1 **0,7650**; accuracy **0,7789** |
| RuBERT, эпоха 2 | Историческая Validation, не V2 | Macro-F1 **0,8013**; accuracy **0,8101** |
| RuBERT-tiny2, без настройки порогов | Validation V2, **33 599** | Macro-F1 **0,7810** |
| Whisper Small INT8 | 15 лицензированных коротких записей, целевой Docker | WER **13,43%** (9/67 слов), 0 пустых расшифровок |

[Все сохранённые значения и ограничения сравнения](docs/RESEARCH_RESULTS.md). Реестр трансформеров содержит **5 базовых моделей и 32 дополнительные конфигурации**, а не 37 завершённых обучений. Weighted Top‑3 — отдельный трансформерный эксперимент; результат на полном Validation V2 не подтверждён.

## Ноутбуки

| Раздел | Вход |
|---|---|
| Данные и EDA | [01 EDA](notebooks/01_EDA.ipynb) |
| Классические модели | [02 Classical](notebooks/02_classical_models.ipynb) |
| Нейросети | [03 Neural](notebooks/03_neural_networks.ipynb) |
| Трансформеры V2 | [Kaggle](https://www.kaggle.com/code/samderden/speechsense-transformers-v2-v4), [файл ноутбука](notebooks/Kaggle_Transformers_V2.ipynb), [Python-запуск](notebooks/Kaggle_Transformers_V2.py) |
| ASR/TTS и OOD | [06 ASR/TTS](notebooks/06_ASR_TTS.ipynb), [07 OOD](notebooks/07_OOD_detection.ipynb) |
| Бот и сервер | [Исходный Bot+Server](Bot%2BServer.ipynb) |
| Итоговые учебные материалы | [08 Сравнение](notebooks/08_final_comparison.ipynb), [09 Итоговый ноутбук](notebooks/09_final_homework.ipynb) |

Доступ на просмотр ноутбука открыт. Входные данные и чекпоинты не публикуются. Версия в репозитории сохраняет структуру экспериментов, а отдельный скрипт закрепляет ревизию V5. Исходные учебные материалы и исторические результаты сохраняются отдельно от действующей серии. [Карта источников и архивных файлов](docs/REPRODUCIBILITY.md).
