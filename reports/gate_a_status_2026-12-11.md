# GATE A — промежуточная приёмка 11.12.2026
## Проверено локально на исходном датасете
SHA256: a89b314c4591530cc8566524a793c66284ffefff2d1e3f8d7d7d1e30da2806ae. 224264 строки, 15 столбцов.
Train 172808 d5878da0ca70255573a1eb272a3814e292c03f7777cad327c33b52a6c7faed09
Validation 30496 a2bd187bf6bdf1db2ea770d7f95d7c567bc8b504787a1f88ddc6c7929c06b849
Test 20888 84b16378a848d3cfd8d6a1d04869f03318607332f511334f00367dcf2b35e3cf
Пересечения нормализованных текстов и row_id: 0. Пересечения непустых product_id Train/Test и Validation/Test: 0. Близкие дубликаты не исследованы. Исторический validation не является новым независимым test.
CPU Python 3.13.5, torch 2.10.0+cpu, numpy 2.3.5, pandas 2.2.3, sklearn 1.8.0. DNS github.com/pypi.org/huggingface.co недоступен. HF, Navec и fastText не установлены.
## Команды
python src/classical_runner.py --data /mnt/data/merged_sentiment_dataset.csv.gz --out results --smoke
python src/neural_runner.py --data /mnt/data/merged_sentiment_dataset.csv.gz --out results/textcnn --smoke --stop-after 2
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python src/neural_runner.py --data /mnt/data/merged_sentiment_dataset.csv.gz --out results/textcnn --smoke --resume
python -m pytest -q tests/test_core.py
python src/transformer_ensemble.py --validation results/complement/validation_predictions.csv results/svc_word_char/validation_predictions.csv results/multinomial/validation_predictions.csv --out results/ensemble --thresholds --weighted
## Smoke (300/90, не научное сравнение)
multinomial 0.5738446566190588
bernoulli 0.510869248477431
complement 0.6064150943396226
logreg 0.48487886382623224
svc 0.5288817663817663
svc_word_char 0.5912877746623417
textcnn 0.22549019607843138
ensemble 0.6502329051934598 (argmax 0.6421551089129749)
Все семь моделей: validation row_id SHA256 c18aed8d58f33a2ac495216a7986655ac169d81fa73ce1a0640d8be5fc38e970.
6 joblib round-trip PASS; TextCNN остановка step 2, восстановление в новом процессе, 9 состояний AdamW, совпадение вероятностей, завершение step 10. У sklearn есть предупреждение об округлении float32 вероятностей, требуется устранение. Битовая идентичность непрерывному обучению не проверялась.
11 unit tests passed (0.90s).
Проверенные файлы интегрированы в main: 77b2509d33b10f6def51916c3cfedd706638175f и fa5676bb94b4fec6597b6148f30b5e18ecd8b478.
## Блокеры
BLOCKER-01: базовые размеры и SHA подтверждены; риск near duplicate остаётся.
BLOCKER-02/03/12/14: частично. Исторические ноутбуки, Optuna, FastText, Navec и все их варианты не прошли сквозной smoke.
BLOCKER-04: отсутствует сетевой доступ к пакетам/весам, нет GPU; совместимость Kaggle не доказана.
BLOCKER-05/06/07/08/09/10/11/13: изменения HF в отдельной ветке, НЕ VERIFIED. Алгоритмы ансамбля/порогов проверены на классических предсказаниях, не на HF. Требуется реальный HF smoke, продолжение checkpoint и reload всех моделей. 
BLOCKER-15/16: сервер и бот не реализованы в текущей итерации.
GATE A: NOT READY. GATE B/C: NOT READY. Полное обучение не запускалось.


## Обновление 16.12.2026

Предыдущий отчёт выше сохранён как исторический срез, а не текущий статус.

- CI 48871420021, SHA 7e225e8852c6f914dac0d8a093d065189ea62c21: 11/11 jobs PASS, 21 component tests. Все 5 baseline (300/90, 4 optimizer steps, reload). Исторические варианты multitask_length, active, curriculum_historical, differential; back_translation, contextual, augmented_weighted; distillation tiny→tiny. 14 нейросетевых вариантов с reload; 3 FastText supervised. OOD: 3064 уникальных synthetic, CV AP 0.9992784285401368, ROC AUC 0.9993089120520284; не оценка естественного OOD. 
- PR 6 merged 755c13716e22281cd14dfc1d3f1b66098797da3a; tree 02ce726b0c2e3723b19fd1ad21ee9c82bbebd457 идентичен проверенному SHA 7e225e8. PR 3 merged fd2364cee86086c03dc3f037c92b352fdf64ca74. Main/product changes не пересекались с research files. CI 49653037029 запущен после слияния PR 6; результат на момент записи не подтверждён.
- CI 48868146954: Docker builds, server, Prometheus, restart/stop PASS; живой Telegram polling и веса не проверены.
- Локально повторно подтверждены 116681042 bytes, 224264x15, SHA256 архива и CSV, все row_id SHA V1. NFKC, casefold, ё→е, удаление пунктуации: Train/Validation 29 ключей (30 validation rows, 9 несовпадающих множеств меток); Train/Test 19 (19 test rows, 5 несовпадающих множеств меток). 2653 общих source+product groups, 3754 validation rows. В 17174 ограниченных сравнениях токенных триграмм внутри общих групп — одна пара Jaccard ≥ .8, метки совпадают; нет пропущенных групп по cap 1000. Поиск между разными product_id не исчерпывающий. Не меняем V1; оценка влияния на F1 и V2 требует контролируемого исследования.
- В новой ветке подготовлена отдельная сквозная acceptance chain: все пять baseline, выбор Top-3 и teacher, weighted augmented members, два seed-набора, threshold policy, отдельный RuBERT №17 и preflight 10 notebooks. Это реализация, пока не доказательство прохождения. В CI временные checkpoints удаляются только после reload; реальные веса и аугментированные тексты не публикуются.
- GATE A NOT READY: full selection chain, все исторические варианты (в т.ч. три neural FastText embeddings, lemma, OOF stacking, Kim top-5 checkpoint average), GPU Kaggle, перенос сессий, guarded full implementation и проверка notebooks остаются открыты. GATE B/C BLOCKED. Полное обучение не запускалось.

Журналы: https://github.com/SamDerden/SpeechSense/actions/runs/48871420021 ; https://github.com/SamDerden/SpeechSense/actions/runs/48868146954 ; https://github.com/SamDerden/SpeechSense/actions/runs/49653037029 .
