# SpeechSense · воспроизведение и инвентаризация

## Активный вход для Transformers V2

- [Kaggle V5](https://www.kaggle.com/code/samderden/speechsense-transformers-v2-v4) — публичный рабочий ноутбук для просмотра. Исходные данные и чекпоинты не публикуются.
- [GitHub: ноутбук с 37 блоками](../notebooks/Kaggle_Transformers_V2.ipynb) сохраняет описание, запуск и отчёт по каждому блоку. Это структурная копия; её встроенный технический pin указывает на предыдущий `81c5aa2`, а проверенный запуск Kaggle V5 использует `03d2db7`. Не перепутайте ревизии для Gate A.
- [Python-адаптер](../notebooks/Kaggle_Transformers_V2.py) предназначен для воспроизведения запуска V5 без интерфейса ноутбука. Он вызывает код [точной ревизии `03d2db729314f5a54aa51b39a17a1b6fc828a64a`](https://github.com/SamDerden/SpeechSense/commit/03d2db729314f5a54aa51b39a17a1b6fc828a64a), а графики и пояснения остаются в ноутбуке. Ссылка не подтверждает наличие полного рейтинга.

## Проверка входов без обучения

Нужны отдельная рабочая папка, Python 3.11, приватный исходный архив `merged_sentiment_dataset.csv.gz` и [зафиксированный V2 split](DATA_PROTOCOL_V2.md). Требования устанавливаются **в изолированное окружение** из проверенного checkout, не из плавающей версии `main`.

```bash
git clone https://github.com/SamDerden/SpeechSense.git SpeechSense-run
git -C SpeechSense-run checkout --detach 03d2db729314f5a54aa51b39a17a1b6fc828a64a
python3.11 -m venv .speechsense-v2
.speechsense-v2/bin/python -m pip install -r SpeechSense-run/requirements-kaggle.txt
.speechsense-v2/bin/python -m pip check
.speechsense-v2/bin/python /PATH/TO/CURRENT/notebooks/Kaggle_Transformers_V2.py \
  --checkout SpeechSense-run --data /PRIVATE/merged_sentiment_dataset.csv.gz \
  --manifest /PRIVATE/split_manifest.csv --out /PRIVATE/speechsense-v2-preflight
```

В последней команде `/PATH/TO/CURRENT` — отдельная копия актуальной документации и Python-адаптера; `SpeechSense-run` содержит только закреплённый runner. `PREFLIGHT` проверяет ревизию, входы и протокол, ничего не обучает. Если Kaggle Input показывает распакованный CSV, используйте ноутбук V5 для восстановления архивных байтов или точный оригинальный `.csv.gz`; не подменяйте SHA другим сжатым файлом.

Для полного запуска добавьте `--stage FULL --authorize-full --gate-a /PRIVATE/gate-a.json --gate-a-sha256 TRUSTED_SHA256` и укажите отдельный каталог `--out` для полного прогона. Это требует отдельного действительного Gate A на указанную ревизию, CUDA и доступа к зависимостям/весам. Адаптер проверяет закреплённые SafeTensors ruRoBERTa-large, а runner проверяет допуск. Не передавайте никакой Gate A или данные в public CI. Адаптер не содержит режима Test.

Полный вывод остаётся приватным. Для сравнения проверяйте `manifest.json` (`Full`, V2, закреплённый commit и размеры), `suite_status.json`, `selection.json`, `experiment_matrix.json` и фактические `validation_metrics.json` на 33 599 строках. Ансамбль требует настоящих предсказаний участников на едином Validation, сохранённой политики и весов; пустые или незавершённые итоги не заменяются числами. Gate B относится к отдельному итоговому Test после заморозки выбора. Не публикуйте приватные предсказания, исходные тексты или checkpoint.

## Учёт файлов

Инвентаризация сделана по `main` в ревизии `05f733dc3d7dfbd976c59a3bedaa3cac079de069`. Ни один исходник на Drive не удалён. В этой ветке из активного дерева убран только подтверждённый архивный корневой ноутбук, указанный ниже; остальные исторические файлы сохранены.

| Файл/группа | Решение и зависимости |
|---|---|
| `notebooks/Kaggle_Transformers_V2.ipynb` и `notebooks/Kaggle_Transformers_V2.py` | Активные точки входа: структура экспериментов и закреплённый Python-запуск V5 соответственно. |
| `notebooks/00_Kaggle_runner.ipynb` и `notebooks/04_transformers.ipynb` | Прежний общий/original-reproduction маршрут. Не ссылаться как на основной запуск трансформеров V2. Сохранить V1, исторические ячейки и ссылки на воспроизводимость. |
| `Трансформеры.ipynb` | Исторический оригинал сохранён в подтверждённом закрытом архиве владельца; Git-источник доступен по [неизменяемой ревизии](https://github.com/SamDerden/SpeechSense/blob/05f733dc3d7dfbd976c59a3bedaa3cac079de069/%D0%A2%D1%80%D0%B0%D0%BD%D1%81%D1%84%D0%BE%D1%80%D0%BC%D0%B5%D1%80%D1%8B.ipynb). Старую корневую копию убрали из активного дерева, текущий запуск ведёт в Kaggle. |
| `ru_sentiment_research_FINAL.ipynb` | Сохранить: первичный источник исторических измерений и номеров ячеек в [таблице метрик](RESEARCH_RESULTS.md). |
| `"ru_sentiment_pipeline_adapted_gzip_robust_ipynb".ipynb` и его корневая копия | Сохранить исходник EDA/предобработки и историческую копию до подтверждённого защищённого архива с контрольной суммой и проверки ссылок. |
| `Обработка_естественного_языка_Тест_TTS.ipynb`, `Bot+Server.ipynb` | Сохранить оригиналы ASR/TTS и продукта. Не заменять на трансформерный Kaggle. |
| `notebooks/01_EDA`, `02_classical_models`, `03_neural_networks`, `06_ASR_TTS`, `07_OOD_detection`, `08_final_comparison`, `09_final_homework` | Сохранить соответствующие `.ipynb`: раздельные учебные материалы, методы и результаты. |
| `notebooks/05_model_optimization.ipynb` | Сохранить методику, код и технические прогоны. Не выдавать его за завершённый межсемейный ансамбль. |
| `notebooks/originals/07_OOD_detection_pre_2026-12-17.ipynb`, `reports/historical_metrics.csv`, `reports/TRANSFORMER_COLAB_PARITY_V2.md`, `reports/gate_a_status_2026-12-11.md` | Сохранить исходные доказательства и срезы по датам. Исторический статус не подменяет текущий. |
| `src/`, `reports/data_v2/`, Docker-конфигурации и тесты | Действующие зависимости воспроизводимости и сборки. Не удалять. |

Отдельные расчётные файлы в проверенном дереве не обнаружены и в эту ветку не добавлены. Перед любой будущей очисткой сначала проверить точный оригинал, доступ владельца к защищённому архиву, контрольную сумму и отсутствие входящих ссылок или зависимостей. Не переносить сюда приватные ссылки, данные или веса.
