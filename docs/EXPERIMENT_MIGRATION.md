# Политика переноса исследований

Ни один исходный эксперимент не удаляется из-за низких метрик, дублирования идеи или реорганизации. Сохраняются код, порядок ячеек, гиперпараметры, seed, выводы, графики, метрики, ошибки запуска и ссылки на веса. Исходники неизменны; адаптированные версии отдельно. Не выдавать восстановленный код за оригинал. Не публиковать персональные данные, токены и материалы без прав публикации.

Источники: WebArchive ru_sentiment_pipeline_adapted_gzip_robust; Трансформеры; Обработка естественного языка. Тест TTS; Google Colab (архив страницы входа, содержимое недоступно). Оригинальные Colab: https://colab.research.google.com/drive/1E_1vjOMYKR2llJmLGfEf3htQW2YUfyBC ; https://colab.research.google.com/drive/1Q6nLxjPtX_qcTDywMlahooNajdFi56gc ; https://colab.research.google.com/drive/1Fj5aD7agSXCyigYYvlcPv_BX7aXdKxoH .

Предварительно подтверждены по отображённому содержимому архивов:
- EDA и предобработка, BoW, binary BoW, TF-IDF, word/char n-grams.
- MultinomialNB, ComplementNB, LogisticRegression, LinearSVC, CalibratedClassifierCV.
- TextCNN, BiLSTM, Navec, FastText, class weights, augmentation, focal loss, lemmatization, cross-entropy; все комбинации и пронумерованные эксперименты подлежат инвентаризации.
- cointegrated/rubert-tiny2, DeepPavlov/rubert-base-cased, blanchefort/rubert-base-cased-sentiment-rusentiment, FacebookAI/xlm-roberta-base, sberbank-ai/ruRoberta-large; augmentation, weighted loss, ensembles, CLS+mean pooling, cosine warmup, different seeds; все остальные варианты подлежат инвентаризации.
- Whisper base/small, TTS.

Для каждого эксперимента: ID, source notebook, cell/section, model, preprocessing, dataset/split, hyperparameters, training settings, metrics, outputs, artifact, status (original / recovered / reproduced / blocked). Отдельно хранить исторические validation-результаты и новые test-результаты. Не считать перенос завершённым до сверки всех ячеек с оригинальными ipynb. WebArchive не гарантирует наличие всех ячеек и выходов.


## Историческая карта переноса (16.12.2026)

Действующий вход трансформеров V2 — [Kaggle V5](https://www.kaggle.com/code/samderden/speechsense-transformers-v2-v4). Эта таблица фиксирует перенос исходных ячеек и не подтверждает, что перечисленные эксперименты полностью обучены. [Текущий протокол запуска](REPRODUCIBILITY.md).

Оригинальные шесть ipynb в корне не изменены. В 02/03/04 сохранены 35/99/112 ранее перенесённых ячеек в исторических приложениях. Raw-ячейки исключены из Run All намеренно; исполняемые разделы используют общий V1 и реальный runner. Полная поячеечная сверка ещё не принята.

| Источник (0-based) | Эксперимент | Активная реализация |
|---|---|---|
| Трансформеры 19,21,23,25,27 | 5 baseline | run_suite BASELINE, transformer_runner |
| Трансформеры 32 | TRF-01 Back-Translation | back_translation |
| Трансформеры 34 | TRF-02 Contextual Replacement | contextual |
| Трансформеры 35–42 | TRF-03 Top-3 | top3, top3_weighted, augmented_weighted, top3_augmented, top3_augmented_weighted |
| Трансформеры 60 | TRF-04 Custom Head | custom_head |
| Трансформеры 63 | TRF-05 CLS+Mean | mean_pool |
| Трансформеры 68 | TRF-06 Active | active: 50% initial, 30% pool |
| Трансформеры 71 | TRF-07 Curriculum | curriculum, curriculum_historical |
| Трансформеры 74 | TRF-08 Mixup | mixup |
| Трансформеры 78 | TRF-09 Threshold | thresholds, decision_policy.json |
| Трансформеры 81 | TRF-10 Seed | 42/1337/2024 и 42/43/44 |
| Трансформеры 85 | TRF-11 Distillation | teacher-only, distillation; исторически пропущен |
| Трансформеры 88 | TRF-12 Multi-task | multitask_length и multitask |
| Трансформеры 91 | TRF-13 FGM | fgm |
| Трансформеры 50,53,56 | Differential, smoothing, clipping | differential, smoothing, clipping |
| ru_sentiment_research_FINAL 128–150 | RuBERT №17 | отдельная конфигурация batch 8, accum 4, линейный schedule, checkpoint 500 |
| Трансформеры 13 | TF-IDF 15k, LogReg, SVC, NB | transformer_classic_* |
| Исходный pipeline 42–46 | Optuna, FastText supervised | classical_runner |
| Исходный pipeline 47–48 | CNN Kim v4 | neural_runner; усреднение top-5 checkpoint остаётся отдельной задачей |
| Исходный pipeline 49–53 | Методика межсемейных ансамблей | 05: код/исследовательские материалы, завершённый межсемейный ансамбль не заявлен |
| Исходный pipeline 54–59 | OOD, 10 источников, каскад | 07 |
| ru_sentiment_research_FINAL 34–127 | Нейросети и модификации | neural_runner EXPERIMENTS (18) |
| Оригинал ASR/TTS и Bot+Server | Whisper, gTTS, сервер, бот | 06, server, telegram_bot |

Восстановленные гиперпараметры применяются к V1, поэтому не являются точным повторением старого split. Оставшиеся расхождения, GPU и длинные циклы требуют отдельных проверок.
