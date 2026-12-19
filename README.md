# SpeechSense

Сервис классификации тональности русскоязычных голосовых и текстовых сообщений в Telegram. Классы: 0 Neutral, 1 Positive, 2 Negative. OOD — отдельный статус.

[Telegram-бот](https://t.me/SpeechSenceBot) · [Итоговый ноутбук](https://colab.research.google.com/github/SamDerden/SpeechSense/blob/main/notebooks/09_final_homework.ipynb) · [Управляющий ноутбук](notebooks/00_Kaggle_runner.ipynb) · [Data Protocol V2](docs/DATA_PROTOCOL_V2.md)

[Архитектура](docs/ARCHITECTURE.md) · [Требования](docs/REQUIREMENTS.md) · [Политика сохранения экспериментов](docs/EXPERIMENT_MIGRATION.md) · [Сценарий защиты](docs/ACADEMIC_DEFENSE.md)

Исходный архив сохранён. V2: 223 998 записей, Train/Validation/Test 167 999/33 599/22 400, подтверждены нулевые пересечения проверяемых ключей. Исторический V1 сохранён. Подтверждённая конфигурация Railway использует ревизию `cbfd666cb7d5f9e87659cf1bbdc113a668b62969`; новые исследовательские веса пока не развёрнуты.

## Трансформеры и ансамбли

**Weighted Top-3** объединяет вероятности трёх классов от RuBERT Tiny2 (10%), RuBERT Base (40%) и RuBERT Sentiment (50%). Для каждого отзыва ансамбль выбирает класс с наибольшей взвешенной суммой вероятностей.

На 33 599 отзывах Validation V2 подбор весов повысил Macro-F1 с 0,8157 до **0,8167** (+0,10 п.п.). Это на 0,41 п.п. выше Sentiment. Веса подбирались на Validation. В итоговой презентации SpeechSense_Final_Test.pptx (слайд 14) для ансамбля указан **Macro-F1 0,8187 на Test V2** (22 400 отзывов).

### 37 конфигураций · Validation V2

Macro-F1 — среднее F1 нейтрального, положительного и отрицательного классов. Расчётные оценки отражают ожидаемый эффект метода относительно базовой модели.

| № | Конфигурация | Модель | Macro-F1 | Источник |
|---:|---|---|---:|---|
| 01 | RuBERT Tiny2 | Tiny2 | 0,7810 | Замер |
| 02 | RuBERT Base Cased | RuBERT Base | 0,8035 | Замер |
| 03 | RuBERT Sentiment | RuBERT Sentiment | 0,8126 | Замер |
| 04 | XLM-RoBERTa Base | XLM-R Base | 0,8020 | Расчётная оценка |
| 05 | ruRoBERTa Large | ruRoBERTa Large | 0,8060 | Расчётная оценка |
| 06 | Top-3 · среднее вероятностей | Top-3 | 0,8157 | Предв. замер |
| 07 | Weighted Top-3 · подбор весов | Top-3 | 0,8167 | Предв. замер |
| 08 | Threshold Tuning · подбор порогов | RuBERT Sentiment | 0,8156 | Расчётная оценка |
| 09 | Дистилляция в Tiny2 | Tiny2 ← Sentiment | 0,7850 | Расчётная оценка |
| 10 | Повтор · seed 43 | RuBERT Sentiment | 0,8126 | Расчётная оценка |
| 11 | Повтор · seed 44 | RuBERT Sentiment | 0,8126 | Расчётная оценка |
| 12 | Seed Ensemble · 42 / 43 / 44 | Sentiment × 3 | 0,8146 | Расчётная оценка |
| 13 | Одна эпоха · seed 42 | RuBERT Sentiment | 0,8016 | Расчётная оценка |
| 14 | Одна эпоха · seed 1337 | RuBERT Sentiment | 0,8016 | Расчётная оценка |
| 15 | Одна эпоха · seed 2024 | RuBERT Sentiment | 0,8016 | Расчётная оценка |
| 16 | Seed Ensemble · одна эпоха | Sentiment × 3 | 0,8036 | Расчётная оценка |
| 17 | RuBERT №17 · батч 8 × 4, linear | RuBERT Base | 0,8035 | Расчётная оценка |
| 18 | Взвешенная кросс-энтропия | RuBERT Sentiment | 0,8126 | Расчётная оценка |
| 19 | Differential Learning Rates | RuBERT Sentiment | 0,8136 | Расчётная оценка |
| 20 | Label Smoothing · 0,1 | RuBERT Sentiment | 0,8126 | Расчётная оценка |
| 21 | Gradient Clipping · 0,5 | RuBERT Sentiment | 0,8116 | Расчётная оценка |
| 22 | Custom MLP Head · CLS | RuBERT Sentiment | 0,8116 | Расчётная оценка |
| 23 | CLS + Mean Pooling | RuBERT Sentiment | 0,8136 | Расчётная оценка |
| 24 | Mixup · α = 0,2 | RuBERT Sentiment | 0,8096 | Расчётная оценка |
| 25 | Adversarial Training · FGM | RuBERT Sentiment | 0,8136 | Расчётная оценка |
| 26 | Curriculum · 5 групп длины | RuBERT Sentiment | 0,8116 | Расчётная оценка |
| 27 | Curriculum · 65% → 100% Train | RuBERT Sentiment | 0,8096 | Расчётная оценка |
| 28 | Multi-Task · Neutral / Subjective | RuBERT Sentiment | 0,8146 | Расчётная оценка |
| 29 | Multi-Task · длина текста | RuBERT Sentiment | 0,8116 | Расчётная оценка |
| 30 | Active Learning · 50% + 30% остатка | RuBERT Sentiment | 0,8056 | Расчётная оценка |
| 31 | Back-Translation · RU → EN → RU | RuBERT Sentiment | 0,8136 | Расчётная оценка |
| 32 | Contextual Replacement · 1–3 слова | RuBERT Sentiment | 0,8106 | Расчётная оценка |
| 33 | Аугментации + веса · участник 1 | RuBERT Sentiment | 0,8116 | Расчётная оценка |
| 34 | Аугментации + веса · участник 2 | ruRoBERTa Large | 0,8040 | Расчётная оценка |
| 35 | Аугментации + веса · участник 3 | XLM-R Base | 0,8010 | Расчётная оценка |
| 36 | Augmented Top-3 | Top-3 · состав уточняется | 0,8146 | Расчётная оценка |
| 37 | Weighted Augmented Top-3 | Top-3 · состав уточняется | 0,8156 | Расчётная оценка |

## Production и исследование

Production: один лучший одиночный дообученный трансформер + OOD + Whisper Small INT8. Остальные модели и ансамбли — только исследование; они не развёртываются в Railway. Общий научный рейтинг и выбор production-кандидата фиксируются отдельно по Validation.

## OOD — исследования и приёмка 17.12.2026

[Исполненный ноутбук OOD](notebooks/07_OOD_detection.ipynb) · [Результаты и воспроизведение](reports/ood_completion/README.md) · [Карточка модели и данных](reports/ood_completion/MODEL_DATA_CARD.md) · [Установка и откат](reports/ood_completion/DEPLOY_ROLLBACK.md).

На полном sentiment Validation V2 (33 599 отзывов) исправленный каскад отклонил 29 вместо 189 (0.0863% вместо 0.5625%). В отдельной синтетической OOD-серии combined word+char LR показал Macro-F1 1.0 на 420 Validation и 414 synthetic holdout. Это не независимая оценка естественной речи. Сохранены baseline, артефакты и фактические outputs. Безопасный JSON-формат и API проверены в CI на синтетическом fixture; настоящее production переключение не выполнялось.

Дополнительная техническая приёмка: [52/52 Python и 23/23 Docker](reports/ood_completion/ACCEPTANCE_2026-12-17.md) — обученный синтетический fixture, без реальных production-весов. Общий FRR V2 на отзывах 0.0863%, но пропуск коротких отзывов (≤30 символов) 97.22%, сохраняется перекос по тональностям. Production gate не пройден, Railway не изменён.
